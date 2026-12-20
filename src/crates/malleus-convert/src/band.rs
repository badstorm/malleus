//! Rewrites a hy4 model file with the routed experts of some layers in bands of MLS4, MLS3 and MLS2 (#344).
//!
//! A plan gives, per layer, the experts in their new order (most used first) and the bands: how many experts each
//! holds and at how many bits its gate|up and down are stored. The router rows and the selection bias are permuted
//! with the experts, so the model computes the same function; only the widths change. 4-bit bands copy the experts
//! of the source file; 3- and 2-bit bands take them from `scripts/calibrate.py --expert-low-widths`.

use anyhow::{Context, Result, bail, ensure};
use malleus_gguf::gguf::{Gguf, GgufWriter};
use malleus_gguf::safetensors::SafeTensors;
use malleus_gguf::{DType, TensorSource};
use std::collections::BTreeMap;
use std::path::Path;

/// One layer of the plan.
pub struct LayerPlan {
    /// `order[i]` is the source expert stored at position `i`.
    pub order: Vec<usize>,
    /// `(experts, gate_up bits, down bits)` per band, in order.
    pub bands: Vec<(usize, usize, usize)>,
}

/// Reads `{"layers": {"<layer>": {"order": [...], "bands": [[n, gu_bits, down_bits], ...]}}}`.
pub fn read_plan(path: &Path) -> Result<BTreeMap<usize, LayerPlan>> {
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    let layers = v["layers"].as_object().context("plan: no `layers` object")?;
    let mut out = BTreeMap::new();
    for (k, l) in layers {
        let li: usize = k.parse().with_context(|| format!("plan: layer `{k}`"))?;
        let order: Vec<usize> = l["order"]
            .as_array()
            .context("plan: no `order`")?
            .iter()
            .map(|x| x.as_u64().map(|x| x as usize).context("plan: order entry"))
            .collect::<Result<_>>()?;
        let bands = l["bands"]
            .as_array()
            .context("plan: no `bands`")?
            .iter()
            .map(|b| {
                let n = |i: usize| b[i].as_u64().map(|x| x as usize).context("plan: band entry");
                Ok((n(0)?, n(1)?, n(2)?))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut seen = vec![false; order.len()];
        for &e in &order {
            ensure!(
                e < order.len() && !seen[e],
                "plan: layer {li}: `order` is not a permutation"
            );
            seen[e] = true;
        }
        ensure!(
            bands.iter().map(|b| b.0).sum::<usize>() == order.len(),
            "plan: layer {li}: the bands hold {} experts, `order` {}",
            bands.iter().map(|b| b.0).sum::<usize>(),
            order.len()
        );
        for b in &bands {
            ensure!(
                [2, 3, 4].contains(&b.1) && [2, 3, 4].contains(&b.2),
                "plan: layer {li}: widths must be 2, 3 or 4 bits"
            );
        }
        out.insert(li, LayerPlan { order, bands });
    }
    Ok(out)
}

fn dtype_of(bits: usize) -> DType {
    match bits {
        4 => DType::Mls4,
        3 => DType::Mls3,
        _ => DType::Mls2,
    }
}

/// What one output tensor is made of.
enum Piece {
    /// Copied as it is.
    Copy(String),
    /// Rows (the first axis) of a source tensor, in the given order.
    Rows {
        src: String,
        calib: bool,
        rows: Vec<usize>,
        row_bytes: usize,
    },
}

/// Writes `out`: `model` with the experts of the planned layers in bands. Returns the bytes saved.
pub fn band(
    model: &Path,
    out: &Path,
    plan: &BTreeMap<usize, LayerPlan>,
    experts: Option<&Path>,
    log: &dyn Fn(&str),
) -> Result<i64> {
    let g = Gguf::open(model)?;
    ensure!(g.malleus_arch()? == "hy4", "`band` rewrites hy4 files only");
    let calib = experts.map(SafeTensors::open_dir).transpose()?;
    let layer_of = |name: &str| -> Option<usize> {
        let rest = name.strip_prefix("model.layers.")?;
        rest.split('.').next()?.parse().ok()
    };
    let mut w = GgufWriter::new();
    for (k, v) in &g.metadata {
        w.meta(k, v.clone());
    }
    let mut pieces: Vec<Piece> = Vec::new();
    let (mut before, mut after) = (0i64, 0i64);
    for t in g.tensors() {
        let name = t.name.as_str();
        let Some(lp) = layer_of(name).and_then(|li| plan.get(&li)) else {
            w.add_tensor(name, t.dtype, &t.shape);
            pieces.push(Piece::Copy(name.to_string()));
            continue;
        };
        let li = layer_of(name).unwrap();
        let ne = lp.order.len();
        let base = format!("model.layers.{li}.mlp");
        if name == format!("{base}.gate.weight") || name == format!("{base}.gate.e_score_correction_bias") {
            ensure!(
                t.shape[0] == ne,
                "{name}: {} rows, the plan orders {ne} experts",
                t.shape[0]
            );
            w.add_tensor(name, t.dtype, &t.shape);
            pieces.push(Piece::Rows {
                src: name.to_string(),
                calib: false,
                rows: lp.order.clone(),
                row_bytes: t.size / ne,
            });
            continue;
        }
        let stack = ["gate_up_proj", "down_proj"]
            .into_iter()
            .find(|s| name == format!("{base}.experts.{s}"));
        if name.starts_with(&format!("{base}.experts.")) && name.ends_with(".scales") {
            // Written with their stack below.
            before += t.size as i64;
            continue;
        }
        let Some(stack) = stack else {
            w.add_tensor(name, t.dtype, &t.shape);
            pieces.push(Piece::Copy(name.to_string()));
            continue;
        };
        ensure!(
            t.dtype == DType::Mls4 && t.shape[0] == ne,
            "{name}: expected MLS4 [{ne}, ..]"
        );
        before += t.size as i64;
        let (n, k) = (t.shape[1], t.shape[2]);
        let groups = k / malleus_gguf::quant::BLOCK;
        let mut lo = 0;
        for (bi, &(count, gu_bits, dn_bits)) in lp.bands.iter().enumerate() {
            let bits = if stack == "gate_up_proj" { gu_bits } else { dn_bits };
            let rows = lp.order[lo..lo + count].to_vec();
            let out_name = format!("{name}.band{bi}");
            let (src, src_scales, calib_src) = if bits == 4 {
                (name.to_string(), format!("{name}.scales"), false)
            } else {
                let c = calib.as_ref().context("a 3- or 2-bit band needs --experts-from")?;
                let s = format!("{name}.mls{bits}");
                let info = c
                    .info(&s)
                    .with_context(|| format!("{s}: not in the calibration directory"))?;
                ensure!(
                    info.shape[0] == ne && info.size == ne * n * k * bits / 8,
                    "{s}: shape {:?} is not [{ne}, {n}, {}] bytes",
                    info.shape,
                    k * bits / 8
                );
                (s.clone(), format!("{s}.scales"), true)
            };
            w.add_tensor(&out_name, dtype_of(bits), &[count, n, k]);
            pieces.push(Piece::Rows {
                src,
                calib: calib_src,
                rows: rows.clone(),
                row_bytes: n * k * bits / 8,
            });
            w.add_tensor(&format!("{out_name}.scales"), DType::F16, &[count, n, groups]);
            pieces.push(Piece::Rows {
                src: src_scales,
                calib: calib_src,
                rows,
                row_bytes: n * groups * 2,
            });
            after += (count * (n * k * bits / 8 + n * groups * 2)) as i64;
            lo += count;
        }
        log(&format!("{name}: {} bands", lp.bands.len()));
    }
    for li in plan.keys() {
        if !g.tensors().iter().any(|t| layer_of(&t.name) == Some(*li)) {
            bail!("plan: layer {li} is not in {}", model.display());
        }
    }
    let mut sink = w.begin(out)?;
    let mut buf = vec![0u8; 64 << 20];
    for p in &pieces {
        match p {
            Piece::Copy(n) => {
                let size = g.info(n).context("info")?.size;
                let mut off = 0;
                while off < size {
                    let len = buf.len().min(size - off);
                    g.read(n, off, &mut buf[..len])?;
                    sink.write(&buf[..len])?;
                    off += len;
                }
            }
            Piece::Rows {
                src,
                calib: from_calib,
                rows,
                row_bytes,
            } => {
                let s: &dyn TensorSource = if *from_calib {
                    calib.as_ref().context("calibration")?
                } else {
                    &g
                };
                let mut row = vec![0u8; *row_bytes];
                for &r in rows {
                    s.read(src, r * row_bytes, &mut row)?;
                    sink.write(&row)?;
                }
            }
        }
    }
    sink.finish()?;
    Ok(before - after)
}

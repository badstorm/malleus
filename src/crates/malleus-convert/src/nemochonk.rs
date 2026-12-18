//! NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano) to a `.malleus` file (#359).
//!
//! The release is a `consolidated-*.safetensors` + `params.json` directory, not a `config.json` one, and it stores
//! three formats; each keeps the precision it was trained for:
//!
//! - the routed experts are MXFP4 (e2m1 pairs, low nibble first, an e8m0 scale per 32 columns). They are copied
//!   byte for byte, fused into one tensor per layer and projection: requantizing them to MLS4 adds a full second
//!   4-bit noise (10.5 % relative error, measured on #359);
//! - the "FP8" linears are bf16 tensors with an f32 scale per row and 32 columns (`qscale_weight`): the weight the
//!   release deploys is `e4m3(W / s) * s`, which is what goes to MLS8 here (0.9 % error);
//! - the other linears are bf16 and go to MLS8; the router, the norms, the convolutions, the per-head projections
//!   narrower than a block and the embedding stay as they are.
//!
//! Names are the release's, except the fused experts: `<layer>.experts.w1` `[E, 4096, 384]` `F4E2M1` with
//! `<layer>.experts.w1.scales` `[E, 4096, 24]` `F8E8M0`, and the same for `w2`.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use malleus_gguf::gguf::{ARCH_PREFIX, GgufWriter, Value};
use malleus_gguf::safetensors::SafeTensors;
use malleus_gguf::{DType, TensorSource};

use crate::quantize_mls8;

/// The chat template: the prompt the release's own tokenizer (Tekken v15) builds for a chat request.
pub const CHAT_TEMPLATE: &str = include_str!("nemochonk_chat.jinja");

/// The architecture name the file carries.
pub const ARCH: &str = "nemochonk";

/// Whether a directory holds this release: `params.json` with a Gated DeltaProduct section and no `config.json`.
pub fn is_release(dir: &Path) -> bool {
    if dir.join("config.json").exists() {
        return false;
    }
    let Ok(text) = std::fs::read_to_string(dir.join("params.json")) else {
        return false;
    };
    serde_json::from_str::<serde_json::Value>(&text).is_ok_and(|p| p["gdp"].is_object() && p["moe"].is_object())
}

/// What one output tensor is made from.
#[derive(Debug, PartialEq)]
enum Out {
    /// Copied byte for byte.
    Raw {
        name: String,
        dtype: DType,
        shape: Vec<usize>,
    },
    /// A linear at MLS8, from bf16, FP8-rounded first when the release gives it a scale.
    Mls8 {
        name: String,
        n: usize,
        k: usize,
        scale: Option<String>,
    },
    /// The routed experts of one layer and projection, fused: `E` source tensors one after the other, then their
    /// scales the same way.
    Experts {
        prefix: String,
        proj: String,
        experts: usize,
        rows: usize,
        half: usize,
    },
}

/// The file order: the embedding and the head first, then the layers, then the MTP and the vision tower.
fn order(name: &str) -> (u8, usize, String) {
    let index = |rest: &str| rest.split('.').next().and_then(|s| s.parse().ok()).unwrap_or(0);
    if let Some(rest) = name.strip_prefix("layers.") {
        return (1, index(rest), name.to_string());
    }
    if name.starts_with("mtp") {
        return (2, 0, name.to_string());
    }
    if ["vision_", "patch_merger", "pre_mm_projector", "vision_language_adapter"]
        .iter()
        .any(|p| name.starts_with(p))
    {
        return (3, 0, name.to_string());
    }
    (0, 0, name.to_string())
}

/// The prefix and projection of a routed expert weight: `layers.5.experts.17.w1.weight` → (`layers.5.experts`,
/// 17, `w1`).
fn expert_parts(name: &str) -> Option<(String, usize, String)> {
    let (head, rest) = name.split_once(".experts.")?;
    let mut it = rest.split('.');
    let e: usize = it.next()?.parse().ok()?;
    let proj = it.next()?.to_string();
    (it.next()? == "weight" && it.next().is_none()).then(|| (format!("{head}.experts"), e, proj))
}

/// The plan of the whole file, from the release's tensor list.
fn plan(st: &SafeTensors) -> Result<Vec<Out>> {
    let mut names: Vec<String> = st.names().into_iter().map(String::from).collect();
    names.sort_by_key(|n| order(n));
    let mut out = Vec::new();
    let mut fused: std::collections::BTreeMap<(String, String), (usize, usize, usize)> = Default::default();
    for name in &names {
        // Companions are written with what they describe.
        if name.ends_with(".qscale_weight") || name.ends_with(".qscale_act") || name.ends_with(".weight_scale") {
            continue;
        }
        let info = st.info(name).with_context(|| format!("{name}: not in the release"))?;
        if let Some((prefix, e, proj)) = expert_parts(name) {
            ensure!(
                info.dtype == DType::U8 && info.shape.len() == 2,
                "{name}: expected packed U8 [rows, K/2]"
            );
            let entry = fused
                .entry((prefix.clone(), proj.clone()))
                .or_insert((0, info.shape[0], info.shape[1]));
            ensure!(
                (entry.1, entry.2) == (info.shape[0], info.shape[1]),
                "{name}: {:?} differs from the other experts of its layer",
                info.shape
            );
            entry.0 = entry.0.max(e + 1);
            if e == 0 {
                out.push(Out::Experts {
                    prefix,
                    proj,
                    experts: 0,
                    rows: info.shape[0],
                    half: info.shape[1],
                });
            }
            continue;
        }
        let scale = format!("{}.qscale_weight", name.trim_end_matches(".weight"));
        let scale = st.info(&scale).is_some().then_some(scale);
        let linear = name.ends_with(".weight")
            && info.shape.len() == 2
            && matches!(info.dtype, DType::BF16 | DType::F32)
            && info.shape[0] >= 128
            && info.shape[1].is_multiple_of(128)
            // Row lookups and the router keep their precision: the embedding is read by row, and the router's
            // top-10 of 512 is decided by small score differences.
            && name != "tok_embeddings.weight"
            && !name.ends_with(".gate.weight");
        if linear || scale.is_some() {
            ensure!(linear, "{name}: a scaled weight that is not a plain linear");
            out.push(Out::Mls8 {
                name: name.clone(),
                n: info.shape[0],
                k: info.shape[1],
                scale,
            });
        } else {
            out.push(Out::Raw {
                name: name.clone(),
                dtype: info.dtype,
                shape: info.shape.clone(),
            });
        }
    }
    // The expert count of each fused tensor, now that every expert has been seen.
    for o in &mut out {
        if let Out::Experts {
            prefix, proj, experts, ..
        } = o
        {
            *experts = fused[&(prefix.clone(), proj.clone())].0;
        }
    }
    for ((prefix, proj), (experts, _, _)) in &fused {
        for e in 0..*experts {
            for t in [
                format!("{prefix}.{e}.{proj}.weight"),
                format!("{prefix}.{e}.{proj}.weight_scale"),
            ] {
                ensure!(
                    st.info(&t).is_some(),
                    "{t}: missing, the experts of a layer must be complete"
                );
            }
        }
    }
    Ok(out)
}

/// Reads rows of a linear as f32, applying the release's FP8 rounding when it has a scale.
fn read_rows(st: &SafeTensors, name: &str, scale: Option<&str>, r0: usize, rows: usize, k: usize) -> Result<Vec<f32>> {
    let info = st.info(name).context(name.to_string())?;
    let mut w = match info.dtype {
        DType::BF16 => {
            let mut raw = vec![0u8; rows * k * 2];
            st.read(name, r0 * k * 2, &mut raw)?;
            crate::bf16_rows(&raw)
        }
        DType::F32 => {
            let mut raw = vec![0u8; rows * k * 4];
            st.read(name, r0 * k * 4, &mut raw)?;
            raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
        }
        d => bail!("{name}: {d:?} is not a linear the converter reads"),
    };
    if let Some(s) = scale {
        let si = st.info(s).context(s.to_string())?;
        ensure!(
            si.dtype == DType::F32 && si.shape.len() == 2 && si.shape[0] == info.shape[0],
            "{s}: {:?} {:?}, expected F32 [{}, K/32]",
            si.dtype,
            si.shape,
            info.shape[0]
        );
        let groups = si.shape[1];
        ensure!(k.is_multiple_of(groups), "{s}: {groups} groups for K {k}");
        let per = k / groups;
        let mut raw = vec![0u8; rows * groups * 4];
        st.read(s, r0 * groups * 4, &mut raw)?;
        let sc: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        for (r, row) in w.chunks_mut(k).enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                let s = sc[r * groups + c / per];
                *v = e4m3_round(*v / s) * s;
            }
        }
    }
    Ok(w)
}

/// The nearest e4m3 value (round to nearest even, saturating at ±448), as the release's FP8 cast does.
pub fn e4m3_round(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let a = x.abs().min(448.0);
    if a == 0.0 {
        return 0.0f32.copysign(x);
    }
    // The spacing of e4m3 at |x|: 2^(e - 3) for normals (e >= -6), 2^-9 for the subnormals.
    let e = a.log2().floor().max(-6.0);
    let step = (e - 3.0).exp2();
    let q = a / step;
    // Ties to even: `round` sends a half away from zero, which is odd half of the time.
    let r = if q.fract() == 0.5 && q.round() % 2.0 != 0.0 {
        q.round() - 1.0
    } else {
        q.round()
    };
    (r * step).min(448.0).copysign(x)
}

/// How the dense linears are written.
#[derive(Clone, Copy, PartialEq)]
enum Dense {
    /// MLS4, what decode reads (the default).
    Mls4,
    /// MLS4 plus an MLS8 copy that prefill reads (`--prefill-int8`).
    Mls4Mls8,
    /// MLS8 only (`MALLEUS_NC_DENSE=mls8`): the first layout, kept for comparisons.
    Mls8,
    /// bf16 (`MALLEUS_NC_BF16=1`): a diagnostic file whose GEMMs read the f32 input as is.
    Bf16,
}

/// The head keeps 8 bits in the MLS4 layouts, as every family's `lm_head` does: one copy, read by prefill and decode.
fn head_dense(name: &str, dense: Dense) -> Dense {
    match dense {
        Dense::Mls4 | Dense::Mls4Mls8 if name == "output.weight" => Dense::Mls8,
        d => d,
    }
}

/// `calib`: the GPTQ nibbles and scales of scripts/nemochonk_calibrate.py, used for the MLS4 linears they cover
/// instead of round-to-nearest.
pub fn convert(
    model_dir: &Path,
    out: &Path,
    prefill_int8: bool,
    calib: Option<&Path>,
    log: &dyn Fn(&str),
) -> Result<()> {
    let st = SafeTensors::open_dir(model_dir)?;
    let calib = calib.map(SafeTensors::open_dir).transpose()?;
    let read = |f: &str| std::fs::read_to_string(model_dir.join(f)).with_context(|| f.to_string());
    let params = read("params.json")?;
    let tekken = read("tekken.json")?;
    let plan = plan(&st)?;

    let mut w = GgufWriter::new();
    w.meta("general.architecture", Value::Str(format!("{ARCH_PREFIX}{ARCH}")));
    w.meta(
        "general.name",
        Value::Str(model_dir.file_name().and_then(|s| s.to_str()).unwrap_or(ARCH).into()),
    );
    w.meta(
        "malleus.layout_version",
        Value::U32(malleus_gguf::quant::LAYOUT_VERSION),
    );
    w.meta("malleus.hadamard_seed", Value::U64(malleus_gguf::quant::HADAMARD_SEED));
    // The engine reads a config with a `model_type`: the release's `params.json`, tagged.
    let mut cfg: serde_json::Value = serde_json::from_str(&params).context("params.json")?;
    cfg["model_type"] = serde_json::json!(ARCH);
    w.meta("malleus.hf_config", Value::Str(serde_json::to_string(&cfg)?));
    w.meta(
        "tokenizer.huggingface.json",
        Value::Str(crate::tekken::tokenizer_json(&tekken)?),
    );
    w.meta("tokenizer.chat_template", Value::Str(CHAT_TEMPLATE.to_string()));
    w.meta("tokenizer.tekken.json", Value::Str(tekken));

    let dense = if std::env::var("MALLEUS_NC_BF16").is_ok_and(|v| v == "1") {
        Dense::Bf16
    } else if std::env::var("MALLEUS_NC_DENSE").is_ok_and(|v| v == "mls8") {
        Dense::Mls8
    } else if prefill_int8 {
        Dense::Mls4Mls8
    } else {
        Dense::Mls4
    };
    // every calibrated tensor checked before writing: a shape found wrong after 60 GB is no use
    let mut calibrated = 0usize;
    if let Some(c) = &calib {
        for o in &plan {
            if let Out::Mls8 { name, n, k, .. } = o
                && matches!(head_dense(name, dense), Dense::Mls4 | Dense::Mls4Mls8)
                && let Some(q) = c.info(name)
            {
                let sc = c
                    .info(&format!("{name}.scales"))
                    .with_context(|| format!("{name}: calibrated, no scales"))?;
                ensure!(
                    q.shape == [*n, k / 2] && sc.shape == [*n, k / 128] && sc.dtype == DType::F16,
                    "{name}: calibrated tensors of the wrong shape"
                );
                calibrated += 1;
            }
        }
        log(&format!(
            "{calibrated} dense linears from the GPTQ calibration, the rest round-to-nearest"
        ));
    }
    let mut bytes = 0usize;
    let (mut mls8, mut raw, mut experts) = (0usize, 0usize, 0usize);
    for o in &plan {
        match o {
            Out::Raw { name, dtype, shape } => {
                w.add_tensor(name, *dtype, shape);
                bytes += dtype.size_of_elems(shape.iter().product());
                raw += 1;
            }
            Out::Mls8 { name, n, k, .. } => {
                let dense = head_dense(name, dense);
                if dense == Dense::Bf16 {
                    w.add_tensor(name, DType::BF16, &[*n, *k]);
                    bytes += n * k * 2;
                }
                if matches!(dense, Dense::Mls4 | Dense::Mls4Mls8) {
                    w.add_tensor(name, DType::Mls4, &[*n, *k]);
                    w.add_tensor(&format!("{name}.scales"), DType::F16, &[*n, k / 128]);
                    bytes += n * k / 2 + n * k / 64;
                }
                let copy = match dense {
                    Dense::Mls8 => Some(name.clone()),
                    Dense::Mls4Mls8 => Some(format!("{name}.prefill")),
                    _ => None,
                };
                if let Some(c) = copy {
                    w.add_tensor(&c, DType::Mls8, &[*n, *k]);
                    w.add_tensor(&format!("{c}.scales"), DType::F32, &[*n]);
                    bytes += n * k + n * 4;
                }
                mls8 += 1;
            }
            Out::Experts {
                prefix,
                proj,
                experts: e,
                rows,
                half,
            } => {
                let name = format!("{prefix}.{proj}");
                w.add_tensor(&name, DType::F4E2M1, &[*e, *rows, *half]);
                w.add_tensor(&format!("{name}.scales"), DType::F8E8M0, &[*e, *rows, half * 2 / 32]);
                bytes += e * rows * half + e * rows * half * 2 / 32;
                experts += 1;
            }
        }
    }
    log(&format!(
        "{} output tensors ({mls8} dense linears, {experts} fused MXFP4 expert tensors, {raw} as stored), {:.2} GB",
        plan.len(),
        bytes as f64 / 1e9
    ));

    let mut sink = w.begin(out)?;
    let t0 = std::time::Instant::now();
    let mut buf = vec![0u8; 64 << 20];
    for (done, o) in plan.iter().enumerate() {
        match o {
            Out::Raw { name, dtype, shape } => {
                let size = dtype.size_of_elems(shape.iter().product());
                let mut off = 0;
                while off < size {
                    let n = buf.len().min(size - off);
                    st.read(name, off, &mut buf[..n])?;
                    sink.write(&buf[..n])?;
                    off += n;
                }
            }
            Out::Mls8 { name, n, k, scale } => {
                // the whole weight at once (150 MB of f32 at most), each form in its header order
                let dense = head_dense(name, dense);
                let w32 = read_rows(&st, name, scale.as_deref(), 0, *n, *k)?;
                if dense == Dense::Bf16 {
                    let b: Vec<u8> = w32
                        .iter()
                        .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
                        .collect();
                    sink.write(&b)?;
                }
                if matches!(dense, Dense::Mls4 | Dense::Mls4Mls8) {
                    match calib.as_ref().filter(|c| c.info(name).is_some()) {
                        Some(c) => {
                            for (t, len) in [(name.clone(), n * k / 2), (format!("{name}.scales"), n * k / 64)] {
                                let mut b = vec![0u8; len];
                                c.read(&t, 0, &mut b)?;
                                sink.write(&b)?;
                            }
                        }
                        None => {
                            let (q, s) = crate::quantize_mls4(&w32, *n, *k);
                            sink.write(&q)?;
                            sink.write(&s)?;
                        }
                    }
                }
                if matches!(dense, Dense::Mls8 | Dense::Mls4Mls8) {
                    let (q, s) = quantize_mls8(&w32, *n, *k);
                    sink.write(&q)?;
                    sink.write(&s)?;
                }
            }
            Out::Experts {
                prefix,
                proj,
                experts: e,
                rows,
                half,
            } => {
                for (suffix, len) in [("weight", rows * half), ("weight_scale", rows * half * 2 / 32)] {
                    let mut one = vec![0u8; len];
                    for x in 0..*e {
                        st.read(&format!("{prefix}.{x}.{proj}.{suffix}"), 0, &mut one)?;
                        sink.write(&one)?;
                    }
                }
            }
        }
        if (done + 1).is_multiple_of(50) || done + 1 == plan.len() {
            log(&format!(
                "[{}/{}] {:.0}s",
                done + 1,
                plan.len(),
                t0.elapsed().as_secs_f64()
            ));
        }
    }
    sink.finish()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_expert_name_splits_into_layer_expert_and_projection() {
        assert_eq!(
            expert_parts("layers.5.experts.17.w1.weight"),
            Some(("layers.5.experts".into(), 17, "w1".into()))
        );
        assert_eq!(
            expert_parts("mtp_layers.0.experts.511.w2.weight"),
            Some(("mtp_layers.0.experts".into(), 511, "w2".into()))
        );
        assert_eq!(expert_parts("layers.5.experts.17.w1.weight_scale"), None);
        assert_eq!(expert_parts("layers.12.shared_experts.w1.weight"), None);
    }

    #[test]
    fn the_file_reads_layer_by_layer() {
        let mut v = vec![
            "vision_encoder.ln_pre.weight",
            "layers.10.x",
            "mtp_norm.weight",
            "layers.2.x",
            "norm.weight",
        ];
        v.sort_by_key(|n| order(n));
        assert_eq!(
            v,
            [
                "norm.weight",
                "layers.2.x",
                "layers.10.x",
                "mtp_norm.weight",
                "vision_encoder.ln_pre.weight"
            ]
        );
    }

    #[test]
    fn e4m3_rounding_matches_the_format() {
        for (x, want) in [
            (1.0, 1.0),
            (1.0625, 1.0),   // the tie between 1.0 and 1.125 goes to the even mantissa
            (1.1875, 1.25),  // the tie between 1.125 and 1.25 goes to the even one too
            (300.0, 288.0),  // spacing 32 above 256
            (1000.0, 448.0), // saturates
            (-3.3, -3.25),
            (0.001, 0.001953125), // the smallest subnormal, 2^-9
            (0.0009, 0.0),        // below half of it
        ] {
            assert_eq!(e4m3_round(x), want, "{x}");
        }
    }
}

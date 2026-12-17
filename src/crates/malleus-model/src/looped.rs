//! Looped overlays on a frozen base (#220): a core range of layers runs T times, with a small entry and cross-pass
//! mixers between the passes. Scheme `gated_workspace` without LoRA (Qwen4-35B-A3B's public overlays): the base
//! weights are untouched, so T = 1 is the base model and runs the unchanged path.
//!
//! Every extra pass keeps its own state for the core's layers (KV, DeltaNet conv and recurrent state, indexer), as
//! the overlay was trained: a pass attends over its own earlier keys, never another pass's.

use anyhow::{Context, Result, ensure};
use malleus_device::{DeviceBuffer, Stream};
use malleus_gguf::{DType, TensorSource};
use serde_json::Value;

use crate::config::MixerKind;
use crate::engine::Model;
use crate::session::{IdxStates, LayerStates, Scratch, Session, f32s};

/// The reference normalises with this epsilon inside the root.
const EPS: f32 = 1e-6;

/// A rank-r product `B (A x)`: A [rank, k] and B [n, rank], bf16 as the overlay ships them.
pub(crate) struct LowRank {
    a: DeviceBuffer,
    b: DeviceBuffer,
    rank: usize,
    k: usize,
    n: usize,
}

/// The entry of one extra pass: the anchor blended with the previous core exit, plus a low-rank delta.
pub(crate) struct Entry {
    norm_s: DeviceBuffer,
    norm_a: DeviceBuffer,
    low: LowRank,
    gs: DeviceBuffer,
    gm: DeviceBuffer,
}

/// A cross-pass mixer applied to the streams before core layer `layer`, fed by the previous core exit.
pub(crate) struct Mix {
    layer: usize,
    norm: DeviceBuffer,
    low: LowRank,
    g: DeviceBuffer,
    dk: DeviceBuffer,
}

pub struct Overlay {
    /// Core layers `[start, end)`.
    pub(crate) core: (usize, usize),
    /// Passes over the core, T.
    pub passes: usize,
    /// One entry, and the mixers, per extra pass (pass p uses index p - 1): their gains depend on p and on T.
    entries: Vec<Entry>,
    mixers: Vec<Vec<Mix>>,
    /// The core's attention and DeltaNet layers: how many come before it in the stack, and how many it holds.
    a0: usize,
    na: usize,
    d0: usize,
    nd: usize,
    /// The attention and DeltaNet states before the coda.
    a_end: usize,
    d_end: usize,
}

/// The core states of one extra pass.
pub(crate) struct PassState {
    kv: Vec<(DeviceBuffer, DeviceBuffer)>,
    conv: Vec<DeviceBuffer>,
    rec: Vec<DeviceBuffer>,
    idx_kb: Vec<DeviceBuffer>,
    idx_tk: Vec<DeviceBuffer>,
    idx_tp: Vec<DeviceBuffer>,
    idx_sel_cache: Vec<DeviceBuffer>,
}

fn is_attn(k: MixerKind) -> bool {
    matches!(k, MixerKind::Attn | MixerKind::Mla)
}

fn f32_of(src: &dyn TensorSource, name: &str, n: usize) -> Result<Vec<f32>> {
    let info = src.info(name).with_context(|| format!("overlay: {name} missing"))?;
    ensure!(
        info.dtype == DType::F32,
        "overlay: {name} is {:?}, expected f32",
        info.dtype
    );
    let b = src.read_all(name)?;
    ensure!(
        b.len() == n * 4,
        "overlay: {name} has {} values, expected {n}",
        b.len() / 4
    );
    Ok(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

fn bf16_of(src: &dyn TensorSource, name: &str, shape: [usize; 2]) -> Result<DeviceBuffer> {
    let info = src.info(name).with_context(|| format!("overlay: {name} missing"))?;
    ensure!(
        info.dtype == DType::BF16,
        "overlay: {name} is {:?}, expected bf16",
        info.dtype
    );
    ensure!(
        info.shape == shape,
        "overlay: {name} is {:?}, expected {shape:?}",
        info.shape
    );
    Ok(DeviceBuffer::from_slice(&src.read_all(name)?)?)
}

/// `base + pass[p] + rem[r]` through `tanh`, the slots clamped to the ones the overlay was trained with.
#[allow(clippy::too_many_arguments)]
fn gain(
    src: &dyn TensorSource,
    pre: &str,
    base: &str,
    pass: &str,
    rem: &str,
    p: usize,
    r: usize,
    n: usize,
) -> Result<DeviceBuffer> {
    let b = f32_of(src, &format!("{pre}{base}"), n)?;
    let slots = src.info(&format!("{pre}{pass}")).map_or(0, |i| i.shape[0]);
    let mut g = b;
    if slots > 0 {
        let pv = f32_of(src, &format!("{pre}{pass}"), slots * n)?;
        let rv = f32_of(src, &format!("{pre}{rem}"), slots * n)?;
        let (p, r) = (p.min(slots - 1), r.min(slots - 1));
        for (i, v) in g.iter_mut().enumerate() {
            *v += pv[p * n + i] + rv[r * n + i];
        }
    }
    Ok(DeviceBuffer::from_slice(
        &g.iter().map(|v| v.tanh()).collect::<Vec<f32>>(),
    )?)
}

fn one_plus(src: &dyn TensorSource, name: &str, n: usize) -> Result<DeviceBuffer> {
    Ok(DeviceBuffer::from_slice(
        &f32_of(src, name, n)?.iter().map(|v| 1.0 + v).collect::<Vec<f32>>(),
    )?)
}

impl Overlay {
    /// The overlay named by `MALLEUS_LOOP_OVERLAY` (a directory with `loop_sidecar.safetensors` and its `.json`),
    /// run with `MALLEUS_LOOP_PASSES` passes (default: the overlay's own). None when the variable is unset.
    pub(crate) fn from_env(m: &Model) -> Result<Option<Overlay>> {
        let Some(dir) = std::env::var_os("MALLEUS_LOOP_OVERLAY").filter(|v| !v.is_empty()) else {
            return Ok(None);
        };
        ensure!(
            malleus_device::active() != malleus_device::Kind::Cpu,
            "MALLEUS_LOOP_OVERLAY: the looped kernels run on the GPU only"
        );
        let dir = std::path::PathBuf::from(dir);
        let meta: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("loop_sidecar.json")).context("overlay: loop_sidecar.json")?,
        )?;
        let lc = &meta["loop_config"];
        let s = |k: &str| lc[k].as_str().unwrap_or_default();
        let u = |k: &str| {
            lc[k]
                .as_u64()
                .map(|v| v as usize)
                .with_context(|| format!("overlay: loop_config.{k}"))
        };
        // Only the scheme this module implements: anything else would load and compute something else.
        ensure!(
            s("mode") == "gated_workspace",
            "overlay: mode {:?} is not supported",
            s("mode")
        );
        ensure!(
            s("mixer_source") == "core_exit",
            "overlay: mixer_source {:?} is not supported",
            s("mixer_source")
        );
        ensure!(
            s("s_hat_mode") == "rms_match",
            "overlay: s_hat_mode {:?} is not supported",
            s("s_hat_mode")
        );
        ensure!(
            lc["delta_rms_match"].as_bool() == Some(true),
            "overlay: only delta_rms_match is supported"
        );
        ensure!(
            u("lora_rank")? == 0 && u("coda_lora_rank")? == 0,
            "overlay: LoRA overlays are not supported yet"
        );
        ensure!(
            lc["loop_cd_omega"].as_f64().unwrap_or(0.0) == 0.0,
            "overlay: LoopCD is not supported"
        );
        let c = &m.cfg;
        let hc =
            c.hc.as_ref()
                .context("overlay: the base has no hyper-connection streams")?;
        ensure!(
            u("hc_count")? == hc.count && u("hidden_size")? == c.hidden,
            "overlay: built for {} streams of {}, the base has {} of {}",
            u("hc_count")?,
            u("hidden_size")?,
            hc.count,
            c.hidden
        );
        let core = (u("core_start")?, u("core_end")?);
        ensure!(
            core.0 > 0 && core.0 < core.1 && core.1 < c.n_layers,
            "overlay: core {core:?} out of the stack"
        );
        if let Some(p) = &c.ple {
            ensure!(p.layer < core.0, "overlay: the PLE layer is inside the core");
        }
        let t_max = u("max_passes").or_else(|_| u("num_passes"))?;
        let passes = match std::env::var("MALLEUS_LOOP_PASSES").ok().filter(|v| !v.is_empty()) {
            Some(v) => v.parse::<usize>().context("MALLEUS_LOOP_PASSES")?,
            None => u("num_passes")?,
        };
        ensure!(
            (1..=t_max).contains(&passes),
            "overlay: {passes} passes, the overlay allows 1..={t_max}"
        );
        let mixer_layers: Vec<usize> = lc["mixer_layers"]
            .as_array()
            .context("overlay: mixer_layers")?
            .iter()
            .map(|v| v.as_u64().map(|x| x as usize).context("overlay: mixer_layers"))
            .collect::<Result<_>>()?;
        ensure!(
            mixer_layers.iter().all(|l| (core.0..core.1).contains(l)),
            "overlay: a mixer layer is outside the core"
        );
        let src = malleus_gguf::safetensors::SafeTensors::open_dir(&dir)?;
        let sd = c.stream_dim();
        let (er, mr) = (u("entry_rank")?, u("mixer_rank")?);
        let low = |pre: &str, a: &str, b: &str, rank: usize, k: usize| -> Result<LowRank> {
            Ok(LowRank {
                a: bf16_of(&src, &format!("{pre}{a}"), [rank, k])?,
                b: bf16_of(&src, &format!("{pre}{b}"), [sd, rank])?,
                rank,
                k,
                n: sd,
            })
        };
        let (mut entries, mut mixers) = (Vec::new(), Vec::new());
        for p in 1..passes {
            let (pi, ri) = (p - 1, passes - 1 - p);
            let e = "workspace_entry.";
            entries.push(Entry {
                norm_s: one_plus(&src, &format!("{e}norm_s.weight"), sd)?,
                norm_a: one_plus(&src, &format!("{e}norm_a.weight"), sd)?,
                low: low(e, "entry_a", "entry_b", er, 2 * sd)?,
                gs: gain(&src, e, "g_state_base", "g_state_pass", "g_state_rem", pi, ri, sd)?,
                gm: gain(&src, e, "g_mix_base", "g_mix_pass", "g_mix_rem", pi, ri, sd)?,
            });
            let mut ms = Vec::new();
            for &l in &mixer_layers {
                let pre = format!("cross_pass_mixers.{l}.");
                ms.push(Mix {
                    layer: l,
                    norm: one_plus(&src, &format!("{pre}norm.weight"), sd)?,
                    low: low(&pre, "mix_a", "mix_b", mr, sd)?,
                    g: gain(&src, &pre, "gamma", "gamma_pass", "gamma_rem", pi, ri, sd)?,
                    dk: gain(&src, &pre, "delta_kappa", "dkappa_pass", "dkappa_rem", pi, ri, sd)?,
                });
            }
            mixers.push(ms);
        }
        let count = |r: std::ops::Range<usize>, attn: bool| c.kind[r].iter().filter(|k| is_attn(**k) == attn).count();
        let lo = Overlay {
            core,
            passes,
            entries,
            mixers,
            a0: count(0..core.0, true),
            na: count(core.0..core.1, true),
            d0: count(0..core.0, false),
            nd: count(core.0..core.1, false),
            a_end: count(0..core.1, true),
            d_end: count(0..core.1, false),
        };
        eprintln!(
            "looped overlay {}: core {}..{}, {} passes ({} attention and {} DeltaNet layers a pass)",
            dir.display(),
            core.0,
            core.1,
            passes,
            lo.na,
            lo.nd
        );
        Ok(Some(lo))
    }

    /// The core states of the extra passes, shaped like the session's own.
    pub(crate) fn new_states(&self, s: &Session) -> Result<Vec<PassState>> {
        let z = |b: &DeviceBuffer| -> Result<DeviceBuffer> { Ok(DeviceBuffer::zeroed(b.len())?) };
        let zs = |v: &[DeviceBuffer]| -> Result<Vec<DeviceBuffer>> { v.iter().map(z).collect() };
        let (ar, dr) = (self.a0..self.a0 + self.na, self.d0..self.d0 + self.nd);
        let idx = |v: &[DeviceBuffer]| -> Result<Vec<DeviceBuffer>> {
            if v.is_empty() { Ok(vec![]) } else { zs(&v[ar.clone()]) }
        };
        (1..self.passes)
            .map(|_| {
                Ok(PassState {
                    kv: s.kv[ar.clone()]
                        .iter()
                        .map(|(k, v)| Ok((z(k)?, z(v)?)))
                        .collect::<Result<_>>()?,
                    conv: zs(&s.conv[dr.clone()])?,
                    rec: zs(&s.rec[dr.clone()])?,
                    idx_kb: idx(&s.idx_kb)?,
                    idx_tk: idx(&s.idx_tk)?,
                    idx_tp: idx(&s.idx_tp)?,
                    idx_sel_cache: idx(&s.idx_sel_cache)?,
                })
            })
            .collect()
    }

    /// Clears the recurrent states of the extra passes, as `reset_session` does for the base.
    pub(crate) fn reset(states: &[PassState], st: &Stream) -> Result<()> {
        for p in states {
            for b in p.conv.iter().chain(&p.rec) {
                b.memset(0, st)?;
            }
        }
        Ok(())
    }
}

impl Model {
    /// `B (A x)` for t rows of x [t, k] into out [t, n], through a [t, rank] buffer.
    fn lowrank(
        &self,
        st: &Stream,
        l: &LowRank,
        x: &DeviceBuffer,
        mid: &DeviceBuffer,
        out: &DeviceBuffer,
        t: usize,
    ) -> Result<()> {
        let g = self.k.get("gemm_bf16");
        g.launch(
            (l.rank.div_ceil(8) as u32, t.div_ceil(8) as u32, 1),
            (256, 1, 1),
            0,
            st,
            &[
                mid.into(),
                x.into(),
                (&l.a).into(),
                t.into(),
                l.rank.into(),
                l.k.into(),
                0i32.into(),
            ],
        )?;
        g.launch(
            (l.n.div_ceil(8) as u32, t.div_ceil(8) as u32, 1),
            (256, 1, 1),
            0,
            st,
            &[
                out.into(),
                mid.into(),
                (&l.b).into(),
                t.into(),
                l.n.into(),
                l.rank.into(),
                0i32.into(),
            ],
        )?;
        Ok(())
    }

    /// Runs the stack from layer `start` (whose first states are `first`) to the end with the overlay's passes over
    /// the core: prelude, core pass 1, then for every extra pass the entry and the core with the mixers on the
    /// pass's own states, and the coda on the exit of the last pass.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_looped(
        &self,
        lo: &Overlay,
        passes: &[PassState],
        ls: &LayerStates,
        sc: &Scratch,
        t: usize,
        st: &Stream,
        start: usize,
        first: (usize, usize),
    ) -> Result<()> {
        let c = &self.cfg;
        let hs = sc.hc.as_ref().context("looped: no hyper-connection scratch")?;
        let (cs, ce) = lo.core;
        ensure!(start <= cs, "looped: the stack starts inside the core");
        ensure!(
            passes.len() + 1 == lo.passes,
            "looped: {} pass states for {} passes",
            passes.len(),
            lo.passes
        );
        ensure!(
            ls.conv_snaps.is_none(),
            "looped: a speculative verify has no per-pass rollback yet"
        );
        let sd = c.stream_dim();
        let hcount = c.hc.as_ref().map_or(1, |h| h.count);
        let rows = (t * hcount) as u32;
        // Prelude, then the anchor: the streams that enter the core.
        self.run_layers_from(&self.layers[start..cs], ls, None, sc, t, st, start, first, false)?;
        let mut anchor = DeviceBuffer::alloc(t * sd * 2)?;
        anchor.copy_from(0, &hs.hc, 0, t * sd * 2, st)?;
        self.run_layers_from(&self.layers[cs..ce], ls, None, sc, t, st, cs, (lo.a0, lo.d0), false)?;
        let mut s_prev = DeviceBuffer::alloc(t * sd * 2)?;
        let cat = f32s(t * 2 * sd)?;
        let rank = lo
            .entries
            .iter()
            .map(|e| e.low.rank)
            .chain(lo.mixers.iter().flatten().map(|m| m.low.rank))
            .max();
        let mid = f32s(t * rank.unwrap_or(1).max(1))?;
        let delta = f32s(t * sd)?;
        let mdeltas: Vec<DeviceBuffer> = (0..lo.mixers.first().map_or(0, |m| m.len()))
            .map(|_| f32s(t * sd))
            .collect::<Result<_>>()?;
        let gnorm = self.k.get("loop_gnorm");
        // Debug: `MALLEUS_DUMP_DIR` gets the streams around the entry and every mixer as raw bf16 [t, C * H], which
        // `scripts/looped_check.py` recomputes from the sidecar in fp32.
        let dump = std::env::var_os("MALLEUS_DUMP_DIR");
        let dump_bf = |tag: &str, b: &DeviceBuffer| -> Result<()> {
            if let Some(dir) = &dump {
                st.synchronize()?;
                let v: Vec<u16> = b.download(t * sd)?;
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(std::path::Path::new(dir).join(format!("loop_{tag}_t{t}.bf16")), bytes)?;
            }
            Ok(())
        };
        dump_bf("anchor", &anchor)?;
        for (p, ps) in passes.iter().enumerate() {
            s_prev.copy_from(0, &hs.hc, 0, t * sd * 2, st)?;
            dump_bf(&format!("p{}_sprev", p + 1), &s_prev)?;
            let e = &lo.entries[p];
            // Entry: [norm_s(s) | norm_a(a)] through the low-rank pair, then the blend into the streams.
            for (x, w, off) in [(&s_prev, &e.norm_s, 0usize), (&anchor, &e.norm_a, sd)] {
                gnorm.launch(
                    (rows, 1, 1),
                    (256, 1, 1),
                    0,
                    st,
                    &[
                        (&cat).into(),
                        x.into(),
                        w.into(),
                        hcount.into(),
                        c.hidden.into(),
                        (2 * sd).into(),
                        off.into(),
                        EPS.into(),
                    ],
                )?;
            }
            self.lowrank(st, &e.low, &cat, &mid, &delta, t)?;
            self.k.get("loop_entry").launch(
                (rows, 1, 1),
                (256, 1, 1),
                0,
                st,
                &[
                    (&hs.hc).into(),
                    (&anchor).into(),
                    (&cat).into(),
                    (2 * sd).into(),
                    (&delta).into(),
                    (&e.gs).into(),
                    (&e.gm).into(),
                    hcount.into(),
                    c.hidden.into(),
                    EPS.into(),
                ],
            )?;
            dump_bf(&format!("p{}_entry", p + 1), &hs.hc)?;
            // The mixers all read the previous core exit, so their deltas are ready before the pass runs.
            for (m, d) in lo.mixers[p].iter().zip(&mdeltas) {
                gnorm.launch(
                    (rows, 1, 1),
                    (256, 1, 1),
                    0,
                    st,
                    &[
                        (&cat).into(),
                        (&s_prev).into(),
                        (&m.norm).into(),
                        hcount.into(),
                        c.hidden.into(),
                        sd.into(),
                        0usize.into(),
                        EPS.into(),
                    ],
                )?;
                self.lowrank(st, &m.low, &cat, &mid, d, t)?;
            }
            let pls = LayerStates {
                kv: &ps.kv,
                conv: &ps.conv,
                rec: &ps.rec,
                len: ls.len,
                max_ctx: ls.max_ctx,
                rope: ls.rope,
                mscale: ls.mscale,
                attn_part: ls.attn_part,
                mla_part: ls.mla_part,
                conv_snaps: None,
                dn: None,
                ple_state: None,
                ple_snap: None,
                idx: ls.idx.as_ref().map(|is| IdxStates {
                    kb: &ps.idx_kb,
                    tk: &ps.idx_tk,
                    tp: &ps.idx_tp,
                    sel: is.sel,
                    list: is.list,
                    part: is.part,
                    rope: is.rope,
                    cache: Some(&ps.idx_sel_cache),
                    reuse: is.reuse,
                }),
            };
            // The core in segments that end before each mixer layer: a segment leaves the streams materialised.
            let (mut l0, mut ai, mut di) = (cs, 0usize, 0usize);
            for (m, d) in lo.mixers[p].iter().zip(&mdeltas) {
                if m.layer > l0 {
                    self.run_layers_from(&self.layers[l0..m.layer], &pls, None, sc, t, st, l0, (ai, di), false)?;
                    ai += c.kind[l0..m.layer].iter().filter(|k| is_attn(**k)).count();
                    di += c.kind[l0..m.layer].iter().filter(|k| !is_attn(**k)).count();
                    l0 = m.layer;
                }
                dump_bf(&format!("p{}_mix{}_in", p + 1, m.layer), &hs.hc)?;
                self.k.get("loop_mix").launch(
                    (rows, 1, 1),
                    (256, 1, 1),
                    0,
                    st,
                    &[
                        (&hs.hc).into(),
                        d.into(),
                        (&m.g).into(),
                        (&m.dk).into(),
                        hcount.into(),
                        c.hidden.into(),
                        EPS.into(),
                    ],
                )?;
                dump_bf(&format!("p{}_mix{}_out", p + 1, m.layer), &hs.hc)?;
            }
            self.run_layers_from(&self.layers[l0..ce], &pls, None, sc, t, st, l0, (ai, di), false)?;
        }
        self.run_layers_from(&self.layers[ce..], ls, None, sc, t, st, ce, (lo.a_end, lo.d_end), true)?;
        Ok(())
    }
}

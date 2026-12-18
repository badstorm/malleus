//! NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano), text graph on the GPU (#359).
//!
//! The graph, as `scripts/nemochonk_ref.py` writes it out: three residual streams read and written by every
//! sublayer; blocks of one mixer (Gated DeltaProduct or sparse MQA) and at most one FFN (dense or latent MoE). This
//! first version is written for the golden: simple kernels (`nemochonk.hip`), the routing on the host, a dense MQA up
//! to the indexer's top-k. The speed work comes once it matches the reference.

use anyhow::{Context, Result, bail, ensure};
use malleus_device::{Arg, DeviceBuffer};
use malleus_gguf::{DType, TensorSource};
use serde_json::Value;

use crate::config::{Config, Family, MixerKind};
use crate::engine::{Act, Model};
use crate::session::{Session, f32s};
use crate::upload::Uploader;
use crate::weights::Linear;

/// The geometry `params.json` gives.
#[derive(Clone, Debug)]
pub struct Geometry {
    pub hidden: usize,
    pub vocab: usize,
    pub eps: f32,
    pub max_forget: f32,
    /// Per block: the mixer's sublayer index and whether it is a GDP (else sparse MQA); the FFN's sublayer and kind.
    pub blocks: Vec<BlockSpec>,
    pub gdp_heads: usize,
    pub gdp_dk: usize,
    pub gdp_dv: usize,
    pub householder: usize,
    pub mqa_heads: usize,
    pub mqa_dim: usize,
    pub index_topk: usize,
    pub index_heads: usize,
    pub index_dim: usize,
    pub index_eps: f32,
    pub experts: usize,
    pub top_k: usize,
    pub routed_scale: f32,
    pub latent: usize,
    pub expert_hidden: usize,
    pub dense_hidden: usize,
    pub clamp: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnKind {
    None,
    Dense(usize),
    Moe,
}

#[derive(Clone, Copy, Debug)]
pub struct BlockSpec {
    pub mixer: usize,
    pub gdp: bool,
    pub ffn: FfnKind,
}

impl Geometry {
    pub fn parse(p: &Value) -> Result<Self> {
        let u = |v: &Value, k: &str| -> Result<usize> {
            v[k].as_u64()
                .map(|x| x as usize)
                .with_context(|| format!("params: {k}"))
        };
        let pattern = p["hybrid_layer_pattern"]
            .as_str()
            .context("params: hybrid_layer_pattern")?;
        let mut blocks: Vec<BlockSpec> = Vec::new();
        for (i, c) in pattern.chars().enumerate() {
            match c {
                'M' | '*' => blocks.push(BlockSpec {
                    mixer: i,
                    gdp: c == 'M',
                    ffn: FfnKind::None,
                }),
                '-' | 'E' => {
                    let b = blocks.last_mut().context("params: the pattern starts with an FFN")?;
                    ensure!(
                        b.ffn == FfnKind::None,
                        "params: two FFNs after the mixer at {}",
                        b.mixer
                    );
                    b.ffn = if c == 'E' { FfnKind::Moe } else { FfnKind::Dense(i) };
                }
                other => bail!("params: unknown sublayer {other:?} at {i}"),
            }
        }
        let (g, d, m) = (&p["gdp"], &p["dsa"], &p["moe"]);
        let wide = &p["residual"]["wide_residual"];
        ensure!(
            u(wide, "num_residuals")? == 3,
            "params: the kernels read three residual streams"
        );
        ensure!(
            u(g, "n_qk_heads")? == u(g, "n_v_heads")?,
            "params: GDP heads must match"
        );
        ensure!(
            p["n_kv_heads"].as_u64() == Some(1),
            "params: the sparse attention is MQA"
        );
        Ok(Self {
            hidden: u(p, "dim")?,
            vocab: u(p, "vocab_size")?,
            eps: p["norm_eps"].as_f64().context("params: norm_eps")? as f32,
            max_forget: wide["retention"]["max_forget"].as_f64().context("params: max_forget")? as f32,
            blocks,
            gdp_heads: u(g, "n_qk_heads")?,
            gdp_dk: u(g, "qk_head_dim")?,
            gdp_dv: u(g, "v_head_dim")?,
            householder: u(g, "num_householder")?,
            mqa_heads: u(p, "n_heads")?,
            mqa_dim: u(p, "head_dim")?,
            index_topk: u(d, "topk")?,
            index_heads: u(d, "n_heads")?,
            index_dim: u(d, "head_dim")?,
            index_eps: d["norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            experts: u(m, "num_experts")?,
            top_k: u(m, "num_experts_per_tok")?,
            routed_scale: m["routed_scale"].as_f64().context("params: routed_scale")? as f32,
            latent: u(m, "expert_latent_dim")?,
            expert_hidden: u(m, "expert_hidden_dim")?,
            dense_hidden: u(p, "hidden_dim")?,
            clamp: p["squared_relu_tanh_clamp_scale"].as_f64().context("params: clamp")? as f32,
        })
    }

    fn qkv_width(&self) -> usize {
        let (h, nh) = (self.gdp_heads, self.householder);
        h * self.gdp_dk + h * nh * self.gdp_dk + h * nh * self.gdp_dv
    }
}

/// The engine's `Config` for the file: the generic fields the scheduler and the API read, the rest in `Geometry`.
pub(crate) fn config(cfg: &Value) -> Result<Config> {
    let g = Geometry::parse(cfg)?;
    let n = g.blocks.len();
    let kind: Vec<MixerKind> = g
        .blocks
        .iter()
        .map(|b| if b.gdp { MixerKind::Delta } else { MixerKind::Attn })
        .collect();
    Ok(Config {
        hidden: g.hidden,
        n_layers: n,
        inter: g.dense_hidden,
        vocab: g.vocab,
        n_heads: g.mqa_heads,
        n_kv: 1,
        head_dim: g.mqa_dim,
        lin_nk: g.gdp_heads,
        lin_nv: g.gdp_heads,
        lin_dk: g.gdp_dk,
        lin_dv: g.gdp_dv,
        conv_k: 4,
        eps: g.eps,
        rope_theta: 0.0,
        rot_dim: 0,
        max_positions: cfg["max_position_embeddings"].as_u64().unwrap_or(1 << 20) as usize,
        mrope_section: [0; 3],
        full_attn: kind.iter().map(|k| *k == MixerKind::Attn).collect(),
        // `</s>`: the end of an assistant turn.
        eos: vec![2],
        moe: None,
        hc: None,
        ple: None,
        indexer: None,
        gate_sigmoid: false,
        family: Family::Nemochonk,
        kind,
        mla: None,
        kda_lower_bound: 0.0,
        norm_one_plus_w: false,
        mrope: false,
        dense_ffn: 0,
        swiglu: None,
        hy4: None,
        inkling2: None,
        deepseek: None,
        nemochonk: Some(g),
    })
}

/// A residual connection: three read logits, and for a sublayer that writes, three write and retention logits.
struct Conn {
    read: DeviceBuffer,
    write: Option<(DeviceBuffer, DeviceBuffer)>,
}

// One per block, built once at load: the size of the larger variant costs nothing.
#[allow(clippy::large_enum_variant)]
enum Mixer {
    Gdp {
        wq: Linear,
        wk: Linear,
        wv: Linear,
        gate: Linear,
        decay: Linear,
        beta: Linear,
        wo: Linear,
        conv: [DeviceBuffer; 3],
        a_log: DeviceBuffer,
        dt_bias: DeviceBuffer,
        o_norm: DeviceBuffer,
    },
    Mqa {
        wq: Linear,
        wk: Linear,
        wv: Linear,
        wo: Linear,
    },
}

// One per block, built once at load: the size of the larger variant costs nothing.
#[allow(clippy::large_enum_variant)]
enum Ffn {
    None,
    Dense {
        conn: Conn,
        norm: DeviceBuffer,
        w1: Linear,
        w2: Linear,
    },
    Moe(Box<Moe>),
}

struct Moe {
    conn: Conn,
    norm: DeviceBuffer,
    shortcut: Conn,
    shortcut_norm: DeviceBuffer,
    gate: Linear,
    bias: Vec<f32>,
    down: Linear,
    up: Linear,
    latent_norm: DeviceBuffer,
    shared_w1: Linear,
    shared_w2: Linear,
    /// The fused experts: `[E, rows, K/2]` e2m1 pairs and `[E, rows, K/32]` e8m0 scales.
    w1: (DeviceBuffer, DeviceBuffer),
    w2: (DeviceBuffer, DeviceBuffer),
}

struct Block {
    spec: BlockSpec,
    conn: Conn,
    norm: DeviceBuffer,
    mixer: Mixer,
    ffn: Ffn,
}

pub(crate) struct Weights {
    pub g: Geometry,
    blocks: Vec<Block>,
    readout: DeviceBuffer,
    norm: DeviceBuffer,
}

fn conn(src: &dyn TensorSource, up: &mut Uploader, prefix: &str, writes: bool) -> Result<Conn> {
    let read = if src.info(&format!("{prefix}.reader.read_logit")).is_some() {
        up.tensor(src, &format!("{prefix}.reader.read_logit"), &[3])?
    } else {
        up.tensor(src, &format!("{prefix}.read_logit"), &[3])?
    };
    let write = if writes {
        Some((
            up.tensor(src, &format!("{prefix}.writer.write_logit"), &[3])?,
            up.tensor(src, &format!("{prefix}.writer.discount.retention_logit"), &[3])?,
        ))
    } else {
        None
    };
    Ok(Conn { read, write })
}

fn f32_vec(src: &dyn TensorSource, name: &str, n: usize) -> Result<Vec<f32>> {
    let info = src.info(name).with_context(|| format!("missing tensor {name}"))?;
    let raw = src.read_all(name)?;
    Ok(match info.dtype {
        DType::F32 => raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
        DType::BF16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::bf16::from_le_bytes(*b).to_f32())
            .collect(),
        d => bail!("{name}: {d:?} is not a vector"),
    })
    .and_then(|v: Vec<f32>| {
        ensure!(v.len() == n, "{name}: {} values, expected {n}", v.len());
        Ok(v)
    })
}

impl Weights {
    pub(crate) fn load(
        src: &dyn TensorSource,
        g: Geometry,
        up: &mut Uploader,
        progress: &dyn Fn(usize, usize),
    ) -> Result<Self> {
        let hd = g.hidden;
        let mut blocks = Vec::with_capacity(g.blocks.len());
        for (bi, spec) in g.blocks.iter().enumerate() {
            let p = format!("layers.{}", spec.mixer);
            let a = format!("{p}.attention");
            let mixer = if spec.gdp {
                let (h, nh, dk, dv) = (g.gdp_heads, g.householder, g.gdp_dk, g.gdp_dv);
                Mixer::Gdp {
                    wq: up.linear(src, &format!("{a}.wq"), h * dk, hd)?,
                    wk: up.linear(src, &format!("{a}.wk"), h * nh * dk, hd)?,
                    wv: up.linear(src, &format!("{a}.wv"), h * nh * dv, hd)?,
                    gate: up.linear(src, &format!("{a}.wo_gate"), h * dv, hd)?,
                    decay: up.linear(src, &format!("{a}.w_decay"), h, hd)?,
                    beta: up.linear(src, &format!("{a}.w_beta"), h * nh, hd)?,
                    wo: up.linear(src, &format!("{a}.wo"), hd, h * dv)?,
                    conv: [
                        up.tensor(src, &format!("{a}.q_conv1d.weight"), &[h * dk, 4])?,
                        up.tensor(src, &format!("{a}.k_conv1d.weight"), &[h * nh * dk, 4])?,
                        up.tensor(src, &format!("{a}.v_conv1d.weight"), &[h * nh * dv, 4])?,
                    ],
                    a_log: up.tensor(src, &format!("{a}.decay.A_log"), &[h])?,
                    dt_bias: up.tensor(src, &format!("{a}.decay.dt_bias"), &[h])?,
                    o_norm: up.tensor(src, &format!("{a}.o_norm.weight"), &[h * dv])?,
                }
            } else {
                let (nq, d) = (g.mqa_heads, g.mqa_dim);
                Mixer::Mqa {
                    wq: up.linear(src, &format!("{a}.wq"), nq * d, hd)?,
                    wk: up.linear(src, &format!("{a}.wk"), d, hd)?,
                    wv: up.linear(src, &format!("{a}.wv"), d, hd)?,
                    wo: up.linear(src, &format!("{a}.wo"), hd, nq * d)?,
                }
            };
            let ffn = match spec.ffn {
                FfnKind::None => Ffn::None,
                FfnKind::Dense(i) => {
                    let f = format!("layers.{i}");
                    Ffn::Dense {
                        conn: conn(src, up, &format!("{f}.ffn_connection"), true)?,
                        norm: up.tensor(src, &format!("{f}.ffn_norm.weight"), &[hd])?,
                        w1: up.linear(src, &format!("{f}.ffn.ffn.w1"), g.dense_hidden, hd)?,
                        w2: up.linear(src, &format!("{f}.ffn.ffn.w2"), hd, g.dense_hidden)?,
                    }
                }
                FfnKind::Moe => {
                    let (e, l, eh) = (g.experts, g.latent, g.expert_hidden);
                    let ex = |name: &str,
                              rows: usize,
                              k: usize,
                              up: &mut Uploader|
                     -> Result<(DeviceBuffer, DeviceBuffer)> {
                        Ok((
                            up.typed(src, &format!("{p}.experts.{name}"), DType::F4E2M1, &[e, rows, k / 2])?,
                            up.typed(
                                src,
                                &format!("{p}.experts.{name}.scales"),
                                DType::F8E8M0,
                                &[e, rows, k / 32],
                            )?,
                        ))
                    };
                    Ffn::Moe(Box::new(Moe {
                        conn: conn(src, up, &format!("{p}.ffn_connection"), true)?,
                        norm: up.tensor(src, &format!("{p}.ffn_norm.weight"), &[hd])?,
                        shortcut: conn(src, up, &format!("{p}.shortcut_moe_reader"), false)?,
                        shortcut_norm: up.tensor(src, &format!("{p}.shortcut_moe_pre_norm.weight"), &[hd])?,
                        gate: up.linear(src, &format!("{p}.gate"), e, hd)?,
                        bias: f32_vec(src, &format!("{p}.router_biases"), e)?,
                        down: up.linear(src, &format!("{p}.routed_expert_down_proj"), l, hd)?,
                        up: up.linear(src, &format!("{p}.routed_expert_up_proj"), hd, l)?,
                        latent_norm: up.tensor(src, &format!("{p}.routed_expert_norm.weight"), &[l])?,
                        shared_w1: up.linear(src, &format!("{p}.shared_experts.w1"), eh, hd)?,
                        shared_w2: up.linear(src, &format!("{p}.shared_experts.w2"), hd, eh)?,
                        w1: ex("w1", eh, l, up)?,
                        w2: ex("w2", l, eh, up)?,
                    }))
                }
            };
            blocks.push(Block {
                spec: *spec,
                conn: conn(src, up, &format!("{p}.attention_connection"), true)?,
                norm: up.tensor(src, &format!("{p}.attention_norm.weight"), &[hd])?,
                mixer,
                ffn,
            });
            progress(bi + 1, g.blocks.len());
        }
        Ok(Self {
            readout: up.tensor(src, "wide_residual_readout.read_logit", &[3])?,
            norm: up.tensor(src, "norm.weight", &[hd])?,
            g,
            blocks,
        })
    }
}

/// The session: per sparse-attention block its K and V `[max_ctx, 256]` f32, per GDP block its convolution history
/// `[qkv_width, 3]` and its recurrent state `[heads, dv, dk]`.
pub(crate) fn new_session(model: &Model, max_ctx: usize) -> Result<Session> {
    let w = model.nemochonk.as_ref().context("no nemochonk weights")?;
    let g = &w.g;
    let mut s = Session {
        max_ctx,
        rope: None,
        rope_factor: 1.0,
        mscale: 1.0,
        len: 0,
        next_pos: 0,
        kv: Vec::new(),
        conv: Vec::new(),
        rec: Vec::new(),
        attn_part: f32s(1)?,
        mla_part: None,
        conv_snap: Vec::new(),
        dn_rec: Vec::new(),
        dn_np: 0,
        dn_par: 0,
        snap_t: 0,
        mtp_kv: Vec::new(),
        mtp_len: 0,
        mtp_h: None,
        mtp_pos: Vec::new(),
        mtp_out: None,
        mtp_out_pos: [0; 3],
        mtp_chain: 0,
        ple_state: None,
        ngram_ctx: Vec::new(),
        idx_kb: Vec::new(),
        idx_tk: Vec::new(),
        idx_tp: Vec::new(),
        idx_scores: None,
        idx_sel: None,
        idx_sel_part: None,
        idx_sel_cache: Vec::new(),
        idx_cache_len: 0,
        mtp_idx: None,
        idx_list: None,
        ple_snap: None,
        ngram_prev: Vec::new(),
        inkling2: None,
        hy4_spec: None,
        hy4_draft: Default::default(),
        ix_tk: Vec::new(),
        ix_gk: Vec::new(),
        ix_pooled: Vec::new(),
        ix_pos: None,
    };
    for b in &w.blocks {
        if b.spec.gdp {
            s.conv.push(DeviceBuffer::zeroed(g.qkv_width() * 3 * 4)?);
            s.rec.push(DeviceBuffer::zeroed(g.gdp_heads * g.gdp_dv * g.gdp_dk * 4)?);
        } else {
            s.kv.push((f32s(max_ctx * g.mqa_dim)?, f32s(max_ctx * g.mqa_dim)?));
        }
    }
    Ok(s)
}

/// Bytes of one session of `ctx` positions.
pub(crate) fn session_bytes(cfg: &Config, ctx: usize) -> u64 {
    let mqa = cfg.kind.iter().filter(|k| **k == MixerKind::Attn).count() as u64;
    let gdp = cfg.kind.len() as u64 - mqa;
    let per_gdp = (cfg.lin_nk * cfg.lin_dk * 4 + cfg.lin_nv * cfg.lin_dv * 3) as u64 * 3 * 4
        + (cfg.lin_nv * cfg.lin_dv * cfg.lin_dk * 4) as u64;
    mqa * 2 * (ctx * cfg.head_dim * 4) as u64 + gdp * per_gdp
}

/// The buffers of one forward of `t` rows.
struct Step {
    s: DeviceBuffer,
    x: DeviceBuffer,
    sc: DeviceBuffer,
    f: DeviceBuffer,
    a: DeviceBuffer,
    b: DeviceBuffer,
    c: DeviceBuffer,
    d: DeviceBuffer,
    e: DeviceBuffer,
    u: DeviceBuffer,
    u2: DeviceBuffer,
    xr: DeviceBuffer,
    xh: DeviceBuffer,
    xsc: DeviceBuffer,
}

impl Step {
    fn new(g: &Geometry, t: usize) -> Result<Self> {
        let widest = g
            .dense_hidden
            .max(g.qkv_width())
            .max(g.mqa_heads * g.mqa_dim)
            .max(g.experts);
        let kmax = g.dense_hidden.max(g.mqa_heads * g.mqa_dim);
        Ok(Self {
            s: f32s(t * 3 * g.hidden)?,
            x: f32s(t * g.hidden)?,
            sc: f32s(t * g.hidden)?,
            f: f32s(t * g.hidden)?,
            a: f32s(t * widest)?,
            b: f32s(t * widest)?,
            c: f32s(t * widest)?,
            d: f32s(t * widest)?,
            e: f32s(t * widest)?,
            u: f32s(t * g.hidden)?,
            u2: f32s(t * g.hidden)?,
            xr: f32s(t * kmax)?,
            xh: DeviceBuffer::alloc(t * kmax * 2)?,
            xsc: f32s(t * kmax.div_ceil(128))?,
        })
    }
}

fn ptr(b: &DeviceBuffer, byte_off: usize) -> Arg {
    Arg::Ptr(b.addr() + byte_off as u64)
}

pub(crate) fn forward(model: &Model, sess: &mut Session, tokens: &[u32], n_logits: usize) -> Result<Vec<f32>> {
    let w = model.nemochonk.as_ref().context("no nemochonk weights")?;
    let g = &w.g;
    let t = tokens.len();
    ensure!(t > 0 && n_logits >= 1 && n_logits <= t, "bad nemochonk step");
    ensure!(
        sess.len + t <= sess.max_ctx,
        "context full ({} + {t} > {})",
        sess.len,
        sess.max_ctx
    );
    let st = &model.stream;
    let k = &model.k;
    let hd = g.hidden;
    let pos0 = sess.len;
    let sp = Step::new(g, t)?;
    let ids: Vec<i32> = tokens.iter().map(|&v| v as i32).collect();
    let ids = DeviceBuffer::from_slice(&ids)?;
    k.get("embed_bf16").launch(
        (t as u32, 1, 1),
        (256, 1, 1),
        0,
        st,
        &[(&sp.x).into(), (&model.embed).into(), (&ids).into(), hd.into()],
    )?;
    model.ew(
        st,
        "nc_streams_init",
        t * hd,
        &[(&sp.s).into(), (&sp.x).into(), t.into(), hd.into()],
    )?;
    let gemm = |out: &DeviceBuffer, x: &DeviceBuffer, l: &Linear| -> Result<()> {
        model.gemm(st, &sp.xr, &sp.xh, &sp.xsc, out, Act::X(x), l, t, false)
    };
    let read = |out: &DeviceBuffer, c: &Conn, norm: &DeviceBuffer| -> Result<()> {
        k.get("nc_wide_read").launch(
            (t as u32, 1, 1),
            (256, 1, 1),
            0,
            st,
            &[
                out.into(),
                (&sp.s).into(),
                (&c.read).into(),
                norm.into(),
                hd.into(),
                g.eps.into(),
            ],
        )?;
        Ok(())
    };
    let write = |c: &Conn, u: &DeviceBuffer, u2: Option<&DeviceBuffer>| -> Result<()> {
        let (wl, rl) = c.write.as_ref().context("a read-only connection cannot write")?;
        let u2 = u2.map_or(Arg::Ptr(0), |b| b.into());
        model.ew(
            st,
            "nc_wide_write",
            t * hd,
            &[
                (&sp.s).into(),
                u.into(),
                u2,
                wl.into(),
                rl.into(),
                g.max_forget.into(),
                t.into(),
                hd.into(),
            ],
        )
    };
    let relu2 = |x: &DeviceBuffer, n: usize| -> Result<()> {
        model.ew(st, "nc_relu2", n, &[x.into(), g.clamp.into(), n.into()])
    };
    // `MALLEUS_NC_DUMP=<dir>`: the streams after every block, for a bisection against the reference's `--dump`.
    let dump = std::env::var("MALLEUS_NC_DUMP").ok();
    let (mut gi, mut mi) = (0usize, 0usize);
    for (bi, b) in w.blocks.iter().enumerate() {
        read(&sp.x, &b.conn, &b.norm)?;
        if let Ffn::Moe(m) = &b.ffn {
            read(&sp.sc, &m.shortcut, &m.shortcut_norm)?;
        }
        match &b.mixer {
            Mixer::Gdp {
                wq,
                wk,
                wv,
                gate,
                decay,
                beta,
                wo,
                conv,
                a_log,
                dt_bias,
                o_norm,
            } => {
                let (h, nh, dk, dv) = (g.gdp_heads, g.householder, g.gdp_dk, g.gdp_dv);
                let qw = g.qkv_width();
                let widths = [h * dk, h * nh * dk, h * nh * dv];
                let conv_state = &sess.conv[gi];
                // q, k and v one after the other into `b`, convolved into one row of `qw` in `a`.
                let mut off = 0;
                for (lin, (cw, wd)) in [wq, wk, wv].into_iter().zip(conv.iter().zip(widths)) {
                    gemm(&sp.b, &sp.x, lin)?;
                    k.get("nc_conv_silu").launch(
                        (wd.div_ceil(256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        st,
                        &[
                            ptr(&sp.a, off * 4),
                            (&sp.b).into(),
                            ptr(conv_state, off * 3 * 4),
                            cw.into(),
                            t.into(),
                            wd.into(),
                            wd.into(),
                            qw.into(),
                        ],
                    )?;
                    off += wd;
                }
                gemm(&sp.c, &sp.x, gate)?;
                gemm(&sp.d, &sp.x, decay)?;
                gemm(&sp.e, &sp.x, beta)?;
                k.get("nc_gdp").launch(
                    (h as u32, 1, 1),
                    (dv as u32, 1, 1),
                    0,
                    st,
                    &[
                        (&sp.b).into(),
                        (&sess.rec[gi]).into(),
                        (&sp.a).into(),
                        qw.into(),
                        (&sp.d).into(),
                        (&sp.e).into(),
                        a_log.into(),
                        dt_bias.into(),
                        t.into(),
                        h.into(),
                        nh.into(),
                    ],
                )?;
                k.get("nc_gated_norm").launch(
                    ((t * h) as u32, 1, 1),
                    (dv as u32, 1, 1),
                    0,
                    st,
                    &[
                        (&sp.a).into(),
                        (&sp.b).into(),
                        (&sp.c).into(),
                        (h * dv).into(),
                        o_norm.into(),
                        h.into(),
                        dv.into(),
                        g.eps.into(),
                    ],
                )?;
                gemm(&sp.u, &sp.a, wo)?;
                gi += 1;
            }
            Mixer::Mqa { wq, wk, wv, wo } => {
                let (nq, d) = (g.mqa_heads, g.mqa_dim);
                ensure!(
                    pos0 + t <= g.index_topk,
                    "nemochonk: past {} positions the sparse attention needs its indexer, not written yet",
                    g.index_topk
                );
                let (kc, vc) = &sess.kv[mi];
                gemm(&sp.a, &sp.x, wq)?;
                gemm(&sp.b, &sp.x, wk)?;
                gemm(&sp.c, &sp.x, wv)?;
                model.ew(
                    st,
                    "nc_kv_append",
                    t * d,
                    &[
                        kc.into(),
                        vc.into(),
                        (&sp.b).into(),
                        (&sp.c).into(),
                        t.into(),
                        d.into(),
                        pos0.into(),
                    ],
                )?;
                k.get("nc_mqa").launch(
                    (t as u32, nq as u32, 1),
                    (256, 1, 1),
                    0,
                    st,
                    &[
                        (&sp.d).into(),
                        (&sp.a).into(),
                        kc.into(),
                        vc.into(),
                        nq.into(),
                        pos0.into(),
                        (d as f32).powf(-0.5).into(),
                        Arg::Ptr(0),
                        0i32.into(),
                    ],
                )?;
                gemm(&sp.u, &sp.d, wo)?;
                mi += 1;
            }
        }
        write(&b.conn, &sp.u, None)?;
        match &b.ffn {
            Ffn::None => {}
            Ffn::Dense { conn, norm, w1, w2 } => {
                read(&sp.f, conn, norm)?;
                gemm(&sp.a, &sp.f, w1)?;
                relu2(&sp.a, t * g.dense_hidden)?;
                gemm(&sp.u, &sp.a, w2)?;
                write(conn, &sp.u, None)?;
            }
            Ffn::Moe(m) => {
                read(&sp.f, &m.conn, &m.norm)?;
                gemm(&sp.a, &sp.f, &m.shared_w1)?;
                relu2(&sp.a, t * g.expert_hidden)?;
                gemm(&sp.u, &sp.a, &m.shared_w2)?;
                routed(model, &sp, g, m, t)?;
                write(&m.conn, &sp.u, Some(&sp.u2))?;
            }
        }
        if let Some(dir) = &dump {
            st.synchronize()?;
            let v: Vec<f32> = sp.s.download(t * 3 * hd)?;
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(format!("{dir}/{bi:02}.f32"), bytes)?;
        }
    }
    // The head reads the last `n_logits` rows.
    k.get("nc_wide_read").launch(
        (t as u32, 1, 1),
        (256, 1, 1),
        0,
        st,
        &[
            (&sp.x).into(),
            (&sp.s).into(),
            (&w.readout).into(),
            (&w.norm).into(),
            hd.into(),
            g.eps.into(),
        ],
    )?;
    let mut rows = f32s(n_logits * hd)?;
    rows.copy_from(0, &sp.x, (t - n_logits) * hd * 4, n_logits * hd * 4, st)?;
    let logits = f32s(n_logits * g.vocab)?;
    let (xr, xh, xsc) = (
        f32s(n_logits * hd)?,
        DeviceBuffer::alloc(n_logits * hd * 2)?,
        f32s(n_logits * hd / 128)?,
    );
    model.gemm(
        st,
        &xr,
        &xh,
        &xsc,
        &logits,
        Act::X(&rows),
        &model.lm_head,
        n_logits,
        false,
    )?;
    st.synchronize()?;
    sess.len += t;
    sess.next_pos += t as i64;
    Ok(logits.download(n_logits * g.vocab)?)
}

/// The routed half of a MoE block into `sp.u2`: the router on the host, then each chosen expert over its rows.
fn routed(model: &Model, sp: &Step, g: &Geometry, m: &Moe, t: usize) -> Result<()> {
    let st = &model.stream;
    let (e, l, eh, topk) = (g.experts, g.latent, g.expert_hidden, g.top_k);
    model.gemm(st, &sp.xr, &sp.xh, &sp.xsc, &sp.b, Act::X(&sp.sc), &m.gate, t, false)?;
    model.gemm(st, &sp.xr, &sp.xh, &sp.xsc, &sp.c, Act::X(&sp.sc), &m.down, t, false)?;
    st.synchronize()?;
    let logits: Vec<f32> = sp.b.download(t * e)?;
    // Per expert, its token rows and their weights.
    let mut by: Vec<Vec<(i32, f32)>> = vec![Vec::new(); e];
    for r in 0..t {
        let row = &logits[r * e..(r + 1) * e];
        let score: Vec<f32> = row.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect();
        let mut idx: Vec<usize> = (0..e).collect();
        idx.sort_by(|&a, &b| (score[b] + m.bias[b]).total_cmp(&(score[a] + m.bias[a])));
        let top = &idx[..topk];
        let sum: f32 = top.iter().map(|&i| score[i]).sum();
        for &i in top {
            by[i].push((r as i32, score[i] / sum * g.routed_scale));
        }
    }
    let mut rows = Vec::with_capacity(t * topk);
    let mut wts = Vec::with_capacity(t * topk);
    let mut runs = Vec::new();
    for (x, list) in by.iter().enumerate() {
        if list.is_empty() {
            continue;
        }
        runs.push((x, rows.len(), list.len()));
        for &(r, wt) in list {
            rows.push(r);
            wts.push(wt);
        }
    }
    let rows_d = DeviceBuffer::from_slice(&rows)?;
    let wts_d = DeviceBuffer::from_slice(&wts)?;
    let acc = f32s(t * l)?;
    let zero = vec![0f32; t * l];
    let mut acc = acc;
    acc.upload(&zero)?;
    for &(x, off, n) in &runs {
        let (q1, s1) = &m.w1;
        let (q2, s2) = &m.w2;
        model.k.get("nc_mxfp4_gemv").launch(
            ((eh / 8) as u32, n as u32, 1),
            (256, 1, 1),
            0,
            st,
            &[
                (&sp.d).into(),
                (&sp.c).into(),
                ptr(&rows_d, off * 4),
                Arg::Ptr(0),
                Arg::Ptr(0),
                ptr(q1, x * eh * l / 2),
                ptr(s1, x * eh * l / 32),
                n.into(),
                eh.into(),
                l.into(),
                1i32.into(),
                g.clamp.into(),
            ],
        )?;
        model.k.get("nc_mxfp4_gemv").launch(
            ((l / 8) as u32, n as u32, 1),
            (256, 1, 1),
            0,
            st,
            &[
                (&acc).into(),
                (&sp.d).into(),
                Arg::Ptr(0),
                ptr(&rows_d, off * 4),
                ptr(&wts_d, off * 4),
                ptr(q2, x * l * eh / 2),
                ptr(s2, x * l * eh / 32),
                n.into(),
                l.into(),
                eh.into(),
                2i32.into(),
                g.clamp.into(),
            ],
        )?;
    }
    model.k.get("nc_rmsnorm").launch(
        (t as u32, 1, 1),
        (256, 1, 1),
        0,
        st,
        &[
            (&sp.e).into(),
            (&acc).into(),
            (&m.latent_norm).into(),
            l.into(),
            g.eps.into(),
        ],
    )?;
    model.gemm(st, &sp.xr, &sp.xh, &sp.xsc, &sp.u2, Act::X(&sp.e), &m.up, t, false)?;
    st.synchronize()?;
    Ok(())
}

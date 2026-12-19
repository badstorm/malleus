//! NemoChonk-Nano's vision tower (#359): a Pixtral-style encoder (patch convolution, RMS-normed pre-layer, 2D
//! rotary attention, SiLU-gated FFN), then the projector into the text width: RMSNorm, the 2x2 patch merge, and a
//! two-layer adapter with a tanh-approximated GELU. An image enters the prompt as one row of merged-patch embeddings
//! per grid row, each followed by the embedding of `[IMG_BREAK]`, the last by `[IMG_END]`.

use anyhow::{Context, Result, ensure};
use malleus_device::DeviceBuffer;
use malleus_gguf::TensorSource;
use serde_json::Value;

use crate::engine::{Act, Model};
use crate::image_pre::Preprocessed;
use crate::session::f32s;
use crate::upload::Uploader;
use crate::weights::Linear;

/// Mistral's image statistics (the CLIP ones), RGB.
pub const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
pub const STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

#[derive(Clone, Debug)]
pub struct VisionGeometry {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub inter: usize,
    pub patch: usize,
    pub merge: usize,
    pub max_side: usize,
    pub theta: f32,
    pub image_token: u32,
    pub break_token: u32,
    pub end_token: u32,
}

impl VisionGeometry {
    pub fn parse(v: &Value) -> Result<Option<Self>> {
        if v.is_null() {
            return Ok(None);
        }
        let u = |k: &str| -> Result<usize> {
            v[k].as_u64()
                .map(|x| x as usize)
                .with_context(|| format!("params: vision_encoder.{k}"))
        };
        let g = VisionGeometry {
            hidden: u("hidden_size")?,
            layers: u("num_hidden_layers")?,
            heads: u("num_attention_heads")?,
            inter: u("intermediate_size")?,
            patch: u("patch_size")?,
            merge: u("spatial_merge_size")?,
            max_side: u("max_image_size")?,
            theta: v["rope_theta"].as_f64().unwrap_or(10000.0) as f32,
            image_token: u("image_token_id")? as u32,
            break_token: u("image_break_token_id")? as u32,
            end_token: u("image_end_token_id")? as u32,
        };
        ensure!(
            g.hidden / g.heads == 128 && g.merge == 2 && u("num_channels")? == 3,
            "params: the vision kernels take 128-wide heads, a 2x2 merge and RGB"
        );
        Ok(Some(g))
    }

    pub fn patch_dim(&self) -> usize {
        3 * self.patch * self.patch
    }
}

struct Layer {
    attn_norm: DeviceBuffer,
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wo: Linear,
    ffn_norm: DeviceBuffer,
    w1: Linear,
    w2: Linear,
    w3: Linear,
}

pub struct Vision {
    pub g: VisionGeometry,
    text_hidden: usize,
    patch: DeviceBuffer,
    ln_pre: DeviceBuffer,
    layers: Vec<Layer>,
    pre_norm: DeviceBuffer,
    merge: Linear,
    w_in: Linear,
    w_out: Linear,
}

const EPS: f32 = 1e-5;

impl Vision {
    /// The linears go up as their 8-bit copy only: the tower always runs on many rows, where the GEMM reads that copy,
    /// so the 4-bit one would only take room.
    pub(crate) fn load(
        src: &dyn TensorSource,
        g: VisionGeometry,
        text_hidden: usize,
        up: &mut Uploader,
    ) -> Result<Self> {
        let (h, i) = (g.hidden, g.inter);
        let saved = (up.decode_int8, up.use_prefill);
        (up.decode_int8, up.use_prefill) = (true, false);
        let lin = |up: &mut Uploader, name: &str, n: usize, k: usize| up.linear(src, name, n, k);
        let p = "vision_encoder";
        let mut layers = Vec::with_capacity(g.layers);
        for l in 0..g.layers {
            let b = format!("{p}.transformer.layers.{l}");
            layers.push(Layer {
                attn_norm: up.tensor(src, &format!("{b}.attention_norm.weight"), &[h])?,
                wq: lin(up, &format!("{b}.attention.wq"), h, h)?,
                wk: lin(up, &format!("{b}.attention.wk"), h, h)?,
                wv: lin(up, &format!("{b}.attention.wv"), h, h)?,
                wo: lin(up, &format!("{b}.attention.wo"), h, h)?,
                ffn_norm: up.tensor(src, &format!("{b}.ffn_norm.weight"), &[h])?,
                w1: lin(up, &format!("{b}.feed_forward.w1"), i, h)?,
                w2: lin(up, &format!("{b}.feed_forward.w2"), h, i)?,
                w3: lin(up, &format!("{b}.feed_forward.w3"), i, h)?,
            });
        }
        let m = g.merge * g.merge;
        let v = Vision {
            patch: up.tensor(src, &format!("{p}.patch_conv.weight"), &[h, 3, g.patch, g.patch])?,
            ln_pre: up.tensor(src, &format!("{p}.ln_pre.weight"), &[h])?,
            layers,
            pre_norm: up.tensor(src, "pre_mm_projector_norm.weight", &[h])?,
            merge: lin(up, "patch_merger.merging_layer", h, h * m)?,
            w_in: lin(up, "vision_language_adapter.w_in", text_hidden, h)?,
            w_out: lin(up, "vision_language_adapter.w_out", text_hidden, text_hidden)?,
            text_hidden,
            g,
        };
        (up.decode_int8, up.use_prefill) = saved;
        Ok(v)
    }

    /// The prompt rows of one preprocessed image: `[(gh / 2) * (gw / 2 + 1), text_hidden]` f32, the merged patches of
    /// each grid row then the break (the end, on the last row). Returns the buffer and its row count.
    pub fn encode(&self, model: &Model, pre: &Preprocessed) -> Result<(DeviceBuffer, usize)> {
        let g = &self.g;
        let (h, nh, i, th) = (g.hidden, g.heads, g.inter, self.text_hidden);
        let (gh, gw) = (pre.grid_h, pre.grid_w);
        let p = gh * gw;
        ensure!(pre.grid_t == 1 && gh % 2 == 0 && gw % 2 == 0, "image grid {gh}x{gw}");
        ensure!(pre.pixels.len() == p * g.patch_dim(), "pixel buffer size");
        let (st, k) = (&model.stream, &model.k);
        let kmax = (h * 4).max(i);
        let (xr, xh, xsc) = (
            f32s(p * kmax)?,
            DeviceBuffer::alloc(p * kmax * 2)?,
            f32s(p * kmax.div_ceil(128))?,
        );
        let gemm = |out: &DeviceBuffer, x: &DeviceBuffer, l: &Linear, t: usize| -> Result<()> {
            model.gemm(st, &xr, &xh, &xsc, out, Act::X(x), l, t, false)
        };
        let norm = |out: &DeviceBuffer, x: &DeviceBuffer, w: &DeviceBuffer, rows: usize| -> Result<()> {
            k.get("nc_rmsnorm").launch(
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                st,
                &[out.into(), x.into(), w.into(), h.into(), EPS.into()],
            )?;
            Ok(())
        };
        let add =
            |y: &DeviceBuffer, a: &DeviceBuffer| model.ew(st, "nc_add", p * h, &[y.into(), a.into(), (p * h).into()]);

        // the patch convolution as one GEMM over the [c][y][x] patches
        let px = DeviceBuffer::from_slice(&pre.pixels)?;
        let x = f32s(p * h)?;
        let kd = g.patch_dim();
        if model.matrix_cores() && k.has("gemm_bf16_wmma_h") {
            k.get("gemm_bf16_wmma_h").launch(
                (h.div_ceil(64) as u32, p.div_ceil(64) as u32, 1),
                (256, 1, 1),
                0,
                st,
                &[
                    (&x).into(),
                    (&px).into(),
                    (&self.patch).into(),
                    p.into(),
                    h.into(),
                    kd.into(),
                    kd.into(),
                    h.into(),
                    0i32.into(),
                    0i32.into(),
                ],
            )?;
        } else {
            k.get("gemm_bf16").launch(
                (h.div_ceil(8) as u32, p.div_ceil(8) as u32, 1),
                (256, 1, 1),
                0,
                st,
                &[
                    (&x).into(),
                    (&px).into(),
                    (&self.patch).into(),
                    p.into(),
                    h.into(),
                    kd.into(),
                    0i32.into(),
                ],
            )?;
        }
        let hn = f32s(p * h)?;
        norm(&hn, &x, &self.ln_pre, p)?;
        std::mem::drop(px);
        let x = hn;
        let (hn, q, kk, v, att) = (f32s(p * h)?, f32s(p * h)?, f32s(p * h)?, f32s(p * h)?, f32s(p * h)?);
        let (gate, upb) = (f32s(p * i)?, f32s(p * i)?);
        let scale = 1.0 / ((h / nh) as f32).sqrt();
        let wmma = model.matrix_cores()
            && k.has("nc_vis_attn_wmma")
            && std::env::var("NC_VIS_ATTN").map_or(true, |v| v != "f32");
        for l in &self.layers {
            norm(&hn, &x, &l.attn_norm, p)?;
            gemm(&q, &hn, &l.wq, p)?;
            gemm(&kk, &hn, &l.wk, p)?;
            gemm(&v, &hn, &l.wv, p)?;
            for b in [&q, &kk] {
                k.get("nc_vis_rope").launch(
                    (p as u32, nh as u32, 1),
                    (64, 1, 1),
                    0,
                    st,
                    &[b.into(), nh.into(), (h / nh).into(), gw.into(), g.theta.into()],
                )?;
            }
            let args = [
                (&att).into(),
                (&q).into(),
                (&kk).into(),
                (&v).into(),
                p.into(),
                nh.into(),
                scale.into(),
            ];
            // f16 operands on the matrix cores, the scalar f32 kernel elsewhere (or with NC_VIS_ATTN=f32)
            if wmma {
                k.get("nc_vis_attn_wmma")
                    .launch((p.div_ceil(64) as u32, nh as u32, 1), (128, 1, 1), 0, st, &args)?;
            } else {
                k.get("nc_vis_attn")
                    .launch((p as u32, nh as u32, 1), (256, 1, 1), 0, st, &args)?;
            }
            gemm(&hn, &att, &l.wo, p)?;
            add(&x, &hn)?;
            norm(&hn, &x, &l.ffn_norm, p)?;
            gemm(&gate, &hn, &l.w1, p)?;
            gemm(&upb, &hn, &l.w3, p)?;
            model.ew(
                st,
                "silu_mul",
                p * i,
                &[(&gate).into(), (&gate).into(), (&upb).into(), (p * i).into()],
            )?;
            gemm(&hn, &gate, &l.w2, p)?;
            add(&x, &hn)?;
        }
        drop((q, kk, v, att, gate, upb));

        // the projector: norm, 2x2 merge, adapter
        let pm = p / 4;
        norm(&hn, &x, &self.pre_norm, p)?;
        let merged = f32s(pm * h * 4)?;
        k.get("nc_vis_merge").launch(
            (pm as u32, 1, 1),
            (256, 1, 1),
            0,
            st,
            &[(&merged).into(), (&hn).into(), gw.into(), h.into()],
        )?;
        let m = f32s(pm * h)?;
        gemm(&m, &merged, &self.merge, pm)?;
        let a = f32s(pm * th)?;
        gemm(&a, &m, &self.w_in, pm)?;
        model.ew(st, "nc_gelu_tanh", pm * th, &[(&a).into(), (pm * th).into()])?;
        let b = f32s(pm * th)?;
        gemm(&b, &a, &self.w_out, pm)?;

        let (rows, cols) = (gh / 2, gw / 2);
        let n = rows * (cols + 1);
        let out = f32s(n * th)?;
        k.get("nc_vis_layout").launch(
            (n as u32, 1, 1),
            (256, 1, 1),
            0,
            st,
            &[
                (&out).into(),
                (&b).into(),
                (&model.embed).into(),
                cols.into(),
                rows.into(),
                th.into(),
                (g.break_token as i32).into(),
                (g.end_token as i32).into(),
            ],
        )?;
        st.synchronize()?;
        Ok((out, n))
    }
}

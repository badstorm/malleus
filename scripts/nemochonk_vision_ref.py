#!/usr/bin/env python3
"""NemoChonk-Nano's vision tower in torch, from the release's bf16 weights (#359): the reference the engine's
`bench-vision --save` output is compared with.

    nemochonk_vision_ref.py --model RELEASE_DIR --pixels ROWS.pixels --grid GH GW --out ref.f32 [--engine rows.f32]

The input is the engine's own preprocessed pixels ([GH * GW, 3 * 14 * 14] f32, raster order, [c][y][x] per patch),
so the comparison measures the tower and not the resize. The output is what the engine puts in the prompt: per
merged row, its patches then the `[IMG_BREAK]` embedding, `[IMG_END]` on the last row; f32, computed in f32 from
the bf16 weights.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


DT = torch.float32


def load(model_dir: Path, names):
    index = json.loads((model_dir / "consolidated.safetensors.index.json").read_text())["weight_map"]
    out, by_file = {}, {}
    for n in names:
        by_file.setdefault(index[n], []).append(n)
    for f, ns in by_file.items():
        with safe_open(model_dir / f, "pt") as st:
            for n in ns:
                out[n] = st.get_tensor(n).to(DT)
    return out


def rms(x, w, eps=1e-5):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w


def rope_2d(x, gh, gw, theta):
    # x [P, H, D]: pairs (2i, 2i + 1) rotated as complex numbers, rows on the even, columns on the odd frequencies
    d = x.shape[-1]
    freqs = 1.0 / theta ** (torch.arange(0, d, 2).float() / d)
    h = torch.arange(gh).float()
    w = torch.arange(gw).float()
    fh = torch.outer(h, freqs[::2])
    fw = torch.outer(w, freqs[1::2])
    ang = torch.cat([fh[:, None, :].expand(gh, gw, -1), fw[None, :, :].expand(gh, gw, -1)], -1).reshape(gh * gw, -1)
    cis = torch.polar(torch.ones_like(ang), ang)[:, None, :]
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(xc * cis).reshape(x.shape).to(x.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--pixels", required=True, type=Path)
    ap.add_argument("--grid", required=True, type=int, nargs=2)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--engine", type=Path, help="the engine's rows, to compare")
    ap.add_argument("--bf16", action="store_true", help="compute in bf16, as the release is served, instead of f32")
    a = ap.parse_args()
    global DT
    DT = torch.bfloat16 if a.bf16 else torch.float32
    params = json.loads((a.model / "params.json").read_text())
    v = params["vision_encoder"]
    gh, gw = a.grid
    P, C, nh = gh * gw, v["hidden_size"], v["num_attention_heads"]
    hd = C // nh
    torch.set_num_threads(max(1, torch.get_num_threads()))
    pix = torch.from_numpy(np.fromfile(a.pixels, dtype=np.float32)).reshape(P, -1).to(DT)

    names = ["vision_encoder.patch_conv.weight", "vision_encoder.ln_pre.weight", "pre_mm_projector_norm.weight",
             "patch_merger.merging_layer.weight", "vision_language_adapter.w_in.weight",
             "vision_language_adapter.w_out.weight", "tok_embeddings.weight"]
    W = load(a.model, names)
    x = pix @ W["vision_encoder.patch_conv.weight"].reshape(C, -1).T
    x = rms(x, W["vision_encoder.ln_pre.weight"])
    for l in range(v["num_hidden_layers"]):
        p = f"vision_encoder.transformer.layers.{l}"
        L = load(a.model, [f"{p}.{n}.weight" for n in ("attention_norm", "attention.wq", "attention.wk",
                                                        "attention.wv", "attention.wo", "ffn_norm",
                                                        "feed_forward.w1", "feed_forward.w2", "feed_forward.w3")])
        g = lambda n: L[f"{p}.{n}.weight"]
        h = rms(x, g("attention_norm"))
        q = rope_2d((h @ g("attention.wq").T).reshape(P, nh, hd), gh, gw, v["rope_theta"])
        k = rope_2d((h @ g("attention.wk").T).reshape(P, nh, hd), gh, gw, v["rope_theta"])
        vv = (h @ g("attention.wv").T).reshape(P, nh, hd)
        att = torch.softmax(torch.einsum("phd,qhd->hpq", q, k).float() / math.sqrt(hd), -1).to(DT)
        o = torch.einsum("hpq,qhd->phd", att, vv).reshape(P, C)
        x = x + o @ g("attention.wo").T
        h = rms(x, g("ffn_norm"))
        x = x + (torch.nn.functional.silu(h @ g("feed_forward.w1").T) * (h @ g("feed_forward.w3").T)) @ g("feed_forward.w2").T
        print(f"layer {l}: |x| {x.norm():.4e}", flush=True)
    x = rms(x, W["pre_mm_projector_norm.weight"])
    grid = x.reshape(gh, gw, C).permute(2, 0, 1)[None]
    merged = torch.nn.functional.unfold(grid, kernel_size=2, stride=2)[0].T  # [gh/2 * gw/2, C * 4]
    m = merged @ W["patch_merger.merging_layer.weight"].T
    m = torch.nn.functional.gelu(m @ W["vision_language_adapter.w_in.weight"].T, approximate="tanh")
    m = m @ W["vision_language_adapter.w_out.weight"].T
    rows, cols = gh // 2, gw // 2
    emb = W["tok_embeddings.weight"]
    out = []
    for r in range(rows):
        out.append(m[r * cols:(r + 1) * cols])
        out.append(emb[v["image_end_token_id"] if r == rows - 1 else v["image_break_token_id"]][None])
    out = torch.cat(out).float().numpy().astype(np.float32)
    out.tofile(a.out)
    print(f"{out.shape[0]} rows written to {a.out}")
    if a.engine:
        e = np.fromfile(a.engine, dtype=np.float32).reshape(out.shape)
        print(f"compared with {a.engine}")
        rel = np.linalg.norm(e - out) / np.linalg.norm(out)
        img = [i for i in range(out.shape[0]) if (i + 1) % (cols + 1)]
        cos = (e[img] * out[img]).sum(1) / (np.linalg.norm(e[img], axis=1) * np.linalg.norm(out[img], axis=1))
        print(f"engine vs reference: rel {rel:.3e}, image rows cosine min {cos.min():.5f} mean {cos.mean():.5f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Recomputes the entry and the cross-pass mixers of a looped overlay (#220) from the sidecar and the streams the
engine dumped (`MALLEUS_DUMP_DIR`), in fp32, and prints the relative error of every engine output.

    looped_check.py SIDECAR_DIR DUMP_DIR --passes T --tokens N

The engine writes `loop_anchor_tN.bf16`, then per extra pass p `loop_p{p}_sprev`, `loop_p{p}_entry` and
`loop_p{p}_mix{L}_in` / `_out`, all raw bf16 [N, C * H]. The core layers between them are the base model's own and
are not recomputed here: this checks the arithmetic the overlay adds.
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

EPS = 1e-6


def load_safetensors(path):
    b = Path(path).read_bytes()
    n = struct.unpack("<Q", b[:8])[0]
    head = json.loads(b[8:8 + n])
    out = {}
    for k, v in head.items():
        if k == "__metadata__":
            continue
        s, e = v["data_offsets"]
        raw = b[8 + n + s:8 + n + e]
        if v["dtype"] == "F32":
            a = np.frombuffer(raw, dtype=np.float32)
        elif v["dtype"] == "BF16":
            a = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            raise SystemExit(f"{k}: dtype {v['dtype']}")
        out[k] = a.reshape(v["shape"]).astype(np.float32)
    return out


def bf16(path, n, c, h):
    a = np.fromfile(path, dtype=np.uint16).astype(np.uint32) << 16
    return a.view(np.float32).reshape(n, c, h)


def gnorm(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * (1.0 + w)


def rms(x):
    return np.sqrt((x * x).mean(-1, keepdims=True) + EPS)


def gain(t, pre, base, pas, rem, p, r):
    g = t[pre + base].copy()
    if pre + pas in t:
        slots = t[pre + pas].shape[0]
        g = g + t[pre + pas][min(p, slots - 1)] + t[pre + rem][min(r, slots - 1)]
    return np.tanh(g)


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sidecar")
    ap.add_argument("dump")
    ap.add_argument("--passes", type=int, required=True)
    ap.add_argument("--tokens", type=int, required=True)
    args = ap.parse_args()
    meta = json.loads((Path(args.sidecar) / "loop_sidecar.json").read_text())["loop_config"]
    t = load_safetensors(Path(args.sidecar) / "loop_sidecar.safetensors")
    c, h, n = meta["hc_count"], meta["hidden_size"], args.tokens
    d = Path(args.dump)
    f = lambda tag: bf16(d / f"loop_{tag}_t{n}.bf16", n, c, h)  # noqa: E731
    anchor = f("anchor")
    worst = 0.0
    for p in range(1, args.passes):
        pi, ri = p - 1, args.passes - 1 - p
        s = f(f"p{p}_sprev")
        e = "workspace_entry."
        ns, na = gnorm(s, t[e + "norm_s.weight"]), gnorm(anchor, t[e + "norm_a.weight"])
        cat = np.concatenate([ns.reshape(n, -1), na.reshape(n, -1)], -1)
        delta = ((cat @ t[e + "entry_a"].T) @ t[e + "entry_b"].T).reshape(n, c, h)
        gs = gain(t, e, "g_state_base", "g_state_pass", "g_state_rem", pi, ri)
        gm = gain(t, e, "g_mix_base", "g_mix_pass", "g_mix_rem", pi, ri)
        want = anchor + gs * (ns * rms(anchor) / rms(ns) - anchor) + gm * delta * rms(anchor) / rms(delta)
        err = rel(f(f"p{p}_entry"), want)
        worst = max(worst, err)
        print(f"pass {p} entry: rel err {err:.2e}")
        for layer in meta["mixer_layers"]:
            pre = f"cross_pass_mixers.{layer}."
            x = f(f"p{p}_mix{layer}_in")
            u = gnorm(s, t[pre + "norm.weight"]).reshape(n, -1)
            dm = ((u @ t[pre + "mix_a"].T) @ t[pre + "mix_b"].T).reshape(n, c, h)
            g = gain(t, pre, "gamma", "gamma_pass", "gamma_rem", pi, ri)
            dk = gain(t, pre, "delta_kappa", "dkappa_pass", "dkappa_rem", pi, ri)
            want = x + dk * x + g * dm * rms(x) / rms(dm)
            err = rel(f(f"p{p}_mix{layer}_out"), want)
            worst = max(worst, err)
            print(f"pass {p} mixer {layer}: rel err {err:.2e}")
    # The engine stores the streams in bf16 (8 bits of mantissa): ~2e-3 is its rounding, not a disagreement.
    print(f"worst {worst:.2e} -> {'OK' if worst < 1e-2 else 'MISMATCH'}")


if __name__ == "__main__":
    main()

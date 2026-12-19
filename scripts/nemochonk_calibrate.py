#!/usr/bin/env python3
"""GPTQ calibration of NemoChonk-Nano's dense linears at MLS4, on the f32 reference (offline tool, never shipped).

Runs scripts/nemochonk_ref.py block by block over a calibration corpus (the books and sources of
scripts/calibrate.py, as raw text and as chat turns), accumulates H = sum x~ x~^T of the rotated input of every dense
linear the converter writes at MLS4, solves GPTQ on the MLS4 grid, and runs the block again with the dequantized
weights so that the next block calibrates on what the file will compute. Writes `layer_XX.safetensors` per block,
which `malleus convert --mls4-from` reads instead of round-to-nearest (#359). The routed experts stay MXFP4 and the
head stays MLS8: neither is calibrated here.

  HSA_OVERRIDE_GFX_VERSION=11.0.0 python3 -I scripts/nemochonk_calibrate.py --model ~/models/nemochonk-src \\
      --corpus ~/calib/texts --repo ~/malleus-nc --out ~/calib/nemochonk-nano
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate import (  # noqa: E402
    BLOCK,
    CHAT_PROMPTS,
    gptq,
    inverse_factor,
    load_sources,
    pack,
    proxy_loss,
    rotate,
    rotation_matrix,
    rtn,
    unrotate,
)
from nemochonk_ref import Checkpoint, Model  # noqa: E402


def dense(ck: Checkpoint, name: str) -> bool:
    """The linears the converter writes at MLS4: the same rule as malleus-convert/src/nemochonk.rs."""
    if not name.endswith(".weight") or name in ("tok_embeddings.weight", "output.weight") or name.endswith(".gate.weight"):
        return False
    if ".experts." in name:
        return False
    t = ck.raw(name)
    return t.dim() == 2 and t.shape[0] >= 128 and t.shape[1] % BLOCK == 0


def samples(tok, src: dict, n: int, length: int, seed: int) -> list[list[int]]:
    """Half raw slices of the corpus, half a user turn with the start of a slice and the assistant continuing it."""
    from mistral_common.protocol.instruct.messages import AssistantMessage, UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest

    raw = tok.instruct_tokenizer.tokenizer
    rng = random.Random(seed)
    mix = ["it"] * 3 + ["en"] * 3 + ["code"] * 4
    ids_by = {k: raw.encode("\n\n".join(v), bos=False, eos=False) for k, v in src.items()}
    out = []
    for i in range(n):
        kind = mix[i % len(mix)]
        ids = ids_by[kind]
        off = rng.randrange(0, len(ids) - length)
        if i % 2 == 0:
            out.append([1] + ids[off:off + length - 1])
            continue
        text = raw.decode(ids[off:off + length])
        cut = len(text) // 3
        req = ChatCompletionRequest(messages=[
            UserMessage(content=rng.choice(CHAT_PROMPTS[kind]) + "\n\n" + text[:cut]),
            AssistantMessage(content=text[cut:], prefix=True)])
        out.append(tok.encode_chat_completion(req).tokens[:length])
    return out


def unpack(packed, scales):
    """The dequantized rotated weights of a `pack`ed tensor: signed 4-bit codes times their group's scale."""
    lo, hi = (packed & 0xF).to(torch.int8), (packed >> 4).to(torch.int8)
    q = torch.stack([lo, hi], -1).flatten(-2)
    q = ((q ^ 8) - 8).float()
    return q * scales.float().repeat_interleave(BLOCK, 1)


class Calibrating(Model):
    """The reference with two hooks on its linears: H of the inputs being collected, and the dequantized weights of
    the linears already calibrated."""

    def __init__(self, ck, params, rot):
        super().__init__(ck, params, act_quant=False)
        self.rot, self.collect, self.h, self.deq = rot, set(), {}, {}

    def lin(self, x, name):
        if name in self.collect:
            xr = rotate(x.float(), self.rot)
            h = self.h.get(name)
            self.h[name] = xr.T @ xr if h is None else h.addmm_(xr.T, xr)
        w = self.deq.get(name)
        return x @ (self.ck.w(name) if w is None else w).T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--corpus", required=True, type=Path, help="the Gutenberg texts of scripts/calibrate.py")
    ap.add_argument("--repo", required=True, type=Path, help="a Malleus checkout, the code part of the corpus")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--length", type=int, default=1024)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", type=int, default=0,
                    help="first block to calibrate: the earlier ones are read back from --out and only propagated")
    args = ap.parse_args()

    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    torch.set_grad_enabled(False)
    tok = MistralTokenizer.from_file(str(args.model / "tekken.json"))
    params = json.loads((args.model / "params.json").read_text())
    ck = Checkpoint(args.model, args.device)
    rot = rotation_matrix(args.device)
    model = Calibrating(ck, params, rot)
    data = samples(tok, load_sources(args.corpus, args.repo), args.samples, args.length, args.seed)
    print(f"{len(data)} samples, {sum(map(len, data))} tokens", flush=True)
    emb = ck.raw("tok_embeddings.weight")
    states = [emb[torch.tensor(ids)].to(args.device, torch.float32)[:, None, :].repeat(1, model.streams, 1)
              for ids in data]
    # the text layers only: the vision tower and the MTP are calibrated with their own graphs, not here
    names = [n for n in ck.index if n.startswith("layers.") and dense(ck, n)]
    args.out.mkdir(parents=True, exist_ok=True)
    report = []
    t0 = time.time()
    if args.resume:
        report = json.loads((args.out / "report.json").read_text()) if (args.out / "report.json").exists() else []
    for b in range(len(model.mixers)):
        layers = {model.mixers[b][0]} | ({model.ffns[b][0]} if model.ffns[b] else set())
        mine = [n for n in names if int(n.split(".")[1]) in layers]
        if b < args.resume:
            from safetensors.torch import load_file
            saved = load_file(str(args.out / f"layer_{b:02d}.safetensors"), device=args.device)
            for name in mine:
                model.deq[name] = unrotate(unpack(saved[name], saved[name + ".scales"]), rot)
            states = model.block(b, states, None)
            print(f"block {b:2} read back: {time.time() - t0:.0f}s", flush=True)
            continue
        # collect H with this block's weights as released, then quantize, then run it again on what the file holds
        model.collect, model.h = set(mine), {}
        model.block(b, states, None)
        model.collect = set()
        tensors = {}
        for name in mine:
            w = rotate(ck.w(name), rot)
            h = model.h.pop(name)
            hinv, dead = inverse_factor(h.clone(), args.damp)
            q, s = gptq(w, hinv, dead)
            deq = q * s.repeat_interleave(BLOCK, 1)
            qr, sr = rtn(w)
            base = max(proxy_loss(w, h), 1e-30)
            l_rtn = proxy_loss(w - qr * sr.repeat_interleave(BLOCK, 1), h) / base
            l_gptq = proxy_loss(w - deq, h) / base
            model.deq[name] = unrotate(deq, rot)
            tensors[name], tensors[name + ".scales"] = pack(q, s)
            report.append({"tensor": name, "rtn": l_rtn, "gptq": l_gptq})
            print(f"  {name:48s} rtn {l_rtn:.3e} gptq {l_gptq:.3e} ({l_rtn / max(l_gptq, 1e-30):.2f}x)", flush=True)
            del h, hinv, q, s, deq, qr, sr
        states = model.block(b, states, None)
        from safetensors.torch import save_file
        save_file(tensors, str(args.out / f"layer_{b:02d}.safetensors"), metadata={"format": "mls4-gptq"})
        torch.cuda.empty_cache()
        print(f"block {b:2} ({len(mine)} linears): {time.time() - t0:.0f}s", flush=True)
        (args.out / "report.json").write_text(json.dumps(report, indent=1))
    (args.out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

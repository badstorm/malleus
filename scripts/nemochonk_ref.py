#!/usr/bin/env python3
"""The f32 reference of NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano), block by block, from the release (#359).

The release has no reference that runs on these machines, so this is the graph written out in plain torch from the
checkpoint's `params.json`, one decoder block at a time so that it fits a 96 GB host:

- the residual is three streams: a sublayer reads `sum_s sigmoid(read_s) * stream_s`, RMS-normed, and writes
  `stream_s * (1 - max_forget * sigmoid(-retention_s)) + 2 * sigmoid(write_s) * update`;
- a block is one mixer, Gated DeltaProduct (`M`) or sparse MQA (`*`), and at most one FFN, dense (`-`) or latent MoE
  (`E`); a MoE block keeps all its weights under the mixer's sublayer index, a dense one under its own;
- Gated DeltaProduct: every token decays the state once, then applies three delta-rule updates (one per Householder
  step, each with its own k, v and beta), then reads it with q; q and k are L2-normalised;
- sparse MQA: 16 query heads and one key/value head of 256, no positions; an indexer keeps the top 2048 keys;
- latent MoE: the router and a 768-wide down projection read the block's input ("shortcut"), the shared expert reads
  the FFN input; the routed experts work in the latent space, which is RMS-normed and projected back up;
- the FP8 weights are bf16 tensors with an f32 scale per 32 columns: the deployed weight is `e4m3(W / s) * s`; the
  routed experts are MXFP4 (e2m1 pairs, low nibble first, an e8m0 scale per 32 columns).

It writes the golden of `malleus golden`: `golden/<name>/golden.json` (ids, all-position argmax, last-token top 10)
and `<blob-dir>/text/<id>/logits_last.f32`; with `--dump` also every block's streams, for a layer-by-layer bisection.

    HSA_OVERRIDE_GFX_VERSION=11.0.0 python3 scripts/nemochonk_ref.py --model /models/nemochonk-src \\
        --out golden/nemochonk-nano --blob-dir /golden/nemochonk-nano
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
from golden import RAW_TEXT, TEXT_PROMPTS  # noqa: E402

E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)


class Checkpoint:
    """The release's tensors, opened lazily shard by shard."""

    def __init__(self, root: Path, device: str):
        self.root, self.device = root, device
        self.index = json.loads((root / "consolidated.safetensors.index.json").read_text())["weight_map"]
        self.files = {}

    def has(self, name: str) -> bool:
        return name in self.index

    def raw(self, name: str) -> torch.Tensor:
        f = self.index[name]
        if f not in self.files:
            self.files[f] = safe_open(str(self.root / f), framework="pt", device="cpu")
        return self.files[f].get_tensor(name)

    def w(self, name: str) -> torch.Tensor:
        """A linear's deployed weight in f32: FP8-rounded when the release gives it a scale."""
        t = self.raw(name).to(self.device, torch.float32)
        sname = name.removesuffix(".weight") + ".qscale_weight"
        if self.has(sname):
            s = self.raw(sname).to(self.device, torch.float32)
            n, k = t.shape
            s = s.repeat_interleave(k // s.shape[1], dim=1)
            t = (t / s).clamp(-448, 448).to(torch.float8_e4m3fn).to(torch.float32) * s
        return t

    def v(self, name: str) -> torch.Tensor:
        return self.raw(name).to(self.device, torch.float32)

    def mxfp4(self, name: str) -> torch.Tensor:
        q = self.raw(name).to(self.device)
        s = self.raw(name + "_scale").to(self.device)
        n = q.shape[0]
        lut = E2M1.to(self.device)
        vals = torch.stack([lut[(q & 15).long()], lut[(q >> 4).long()]], dim=-1).reshape(n, -1)
        scale = torch.pow(2.0, s.to(torch.float32) - 127.0).repeat_interleave(32, dim=1)
        return vals * scale


def fq_act(x: torch.Tensor) -> torch.Tensor:
    """MXFP8 dynamic activation rounding: per 32 values, a power-of-two scale rounded up from amax / 448."""
    shape = x.shape
    g = x.reshape(-1, 32)
    amax = g.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
    scale = torch.pow(2.0, torch.ceil(torch.log2(amax / 448.0)))
    return ((g / scale).clamp(-448, 448).to(torch.float8_e4m3fn).to(torch.float32) * scale).reshape(shape)


def rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def relu2(x: torch.Tensor, clamp: float) -> torch.Tensor:
    return torch.relu(clamp * torch.tanh(x / clamp)).square()


def l2n(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)


class Model:
    def __init__(self, ck: Checkpoint, p: dict, act_quant: bool):
        self.ck, self.p, self.aq = ck, p, act_quant
        self.eps = p["norm_eps"]
        self.mixers, self.ffns, self.block_of = [], [], []
        for i, sym in enumerate(p["hybrid_layer_pattern"]):
            if sym in "M*":
                self.mixers.append((i, "gdp" if sym == "M" else "dsa"))
                self.ffns.append(None)
            else:
                self.ffns[-1] = (i, "dense" if sym == "-" else "moe")
        res = p["residual"]["wide_residual"]
        self.streams = res["num_residuals"]
        self.max_forget = res["retention"]["max_forget"]

    def lin(self, x: torch.Tensor, name: str) -> torch.Tensor:
        w = self.ck.w(name)
        quant = self.aq and self.ck.has(name.removesuffix(".weight") + ".qscale_weight")
        return (fq_act(x) if quant else x) @ w.T

    def read(self, S: torch.Tensor, logit: str, norm: str) -> torch.Tensor:
        f = torch.sigmoid(self.ck.v(logit))
        return rms(torch.einsum("s,tsh->th", f, S), self.ck.v(norm), self.eps)

    def write(self, S: torch.Tensor, prefix: str, update: torch.Tensor) -> torch.Tensor:
        w = 2 * torch.sigmoid(self.ck.v(f"{prefix}.writer.write_logit"))
        keep = 1 - self.max_forget * torch.sigmoid(-self.ck.v(f"{prefix}.writer.discount.retention_logit"))
        return S * keep[None, :, None] + update[:, None, :] * w[None, :, None]

    # ---- mixers ----

    def gdp(self, x: torch.Tensor, pre: str) -> torch.Tensor:
        g = self.p["gdp"]
        H, Dk, Dv, nh = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"]
        T = x.shape[0]
        a = f"{pre}.attention"

        def conv(y, name):
            w = self.ck.v(name)  # [C, K]
            K = w.shape[1]
            yp = F.pad(y.T, (K - 1, 0))  # [C, T + K - 1]
            return F.silu(F.conv1d(yp[None], w[:, None, :], groups=w.shape[0])[0].T)

        q = conv(self.lin(x, f"{a}.wq.weight"), f"{a}.q_conv1d.weight").view(T, H, Dk)
        k = conv(self.lin(x, f"{a}.wk.weight"), f"{a}.k_conv1d.weight").view(T, H, nh, Dk)
        v = conv(self.lin(x, f"{a}.wv.weight"), f"{a}.v_conv1d.weight").view(T, H, nh, Dv)
        gate = self.lin(x, f"{a}.wo_gate.weight").view(T, H, Dv)
        decay = self.lin(x, f"{a}.w_decay.weight")
        beta = torch.sigmoid(self.lin(x, f"{a}.w_beta.weight")).view(T, H, nh)
        logd = -torch.exp(self.ck.v(f"{a}.decay.A_log")) * F.softplus(decay + self.ck.v(f"{a}.decay.dt_bias"))
        q, k = l2n(q) * Dk**-0.5, l2n(k)
        state = x.new_zeros(H, Dv, Dk)
        out = x.new_empty(T, H, Dv)
        for t in range(T):
            state = state * torch.exp(logd[t])[:, None, None]
            for j in range(nh):
                kj, vj = k[t, :, j], v[t, :, j]
                err = vj - torch.einsum("hvk,hk->hv", state, kj)
                state = state + beta[t, :, j, None, None] * err[:, :, None] * kj[:, None, :]
            out[t] = torch.einsum("hvk,hk->hv", state, q[t])
        y = rms(out * F.silu(gate), self.ck.v(f"{a}.o_norm.weight").view(H, Dv), self.eps)
        return self.lin(y.reshape(T, H * Dv), f"{a}.wo.weight")

    def dsa(self, x: torch.Tensor, pre: str) -> tuple[torch.Tensor, torch.Tensor]:
        p, d = self.p, self.p["dsa"]
        T, nq, hd = x.shape[0], p["n_heads"], p["head_dim"]
        a = f"{pre}.attention"
        q = self.lin(x, f"{a}.wq.weight").view(T, nq, hd)
        k = self.lin(x, f"{a}.wk.weight")  # one key/value head
        v = self.lin(x, f"{a}.wv.weight")
        # The indexer: a ReLU score per head, weighted per token, over every earlier key.
        ix = f"{a}.indexer"
        qi = F.layer_norm(x, (x.shape[1],), self.ck.v(f"{ix}.q_input_norm.weight"), self.ck.v(f"{ix}.q_input_norm.bias"),
                          d["norm_eps"])
        qi = self.lin(qi, f"{ix}.wq_b.weight").view(T, d["n_heads"], d["head_dim"])
        ki = self.lin(x, f"{ix}.wk.weight")
        ki = F.layer_norm(ki, (ki.shape[1],), self.ck.v(f"{ix}.k_norm.weight"), self.ck.v(f"{ix}.k_norm.bias"),
                          d["norm_eps"])
        wi = self.lin(x, f"{ix}.weights_proj.weight") * (d["head_dim"] ** -0.5 * d["n_heads"] ** -0.5)
        score = torch.einsum("th,ths->ts", wi, torch.relu(torch.einsum("thd,sd->ths", qi, ki)))
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        score = score.masked_fill(~causal, float("-inf"))
        keep = causal.clone()
        if T > d["topk"]:
            top = score.topk(d["topk"], dim=-1).indices
            keep = torch.zeros_like(causal).scatter_(1, top, True) & causal
        att = torch.einsum("thd,sd->hts", q, k) * hd**-0.5
        att = att.masked_fill(~keep[None], float("-inf")).softmax(-1)
        o = torch.einsum("hts,sd->thd", att, v).reshape(T, nq * hd)
        return self.lin(o, f"{a}.wo.weight"), keep.sum(-1)

    # ---- feed-forwards ----

    def dense(self, f: torch.Tensor, pre: str) -> torch.Tensor:
        c = self.p["squared_relu_tanh_clamp_scale"]
        return self.lin(relu2(self.lin(f, f"{pre}.ffn.ffn.w1.weight"), c), f"{pre}.ffn.ffn.w2.weight")

    def moe(self, f: torch.Tensor, shortcut: torch.Tensor, pre: str) -> torch.Tensor:
        m, c = self.p["moe"], self.p["squared_relu_tanh_clamp_scale"]
        shared = self.lin(relu2(self.lin(f, f"{pre}.shared_experts.w1.weight"), c), f"{pre}.shared_experts.w2.weight")
        logits = shortcut @ self.ck.v(f"{pre}.gate.weight").T
        scores = torch.sigmoid(logits)
        top = (scores + self.ck.v(f"{pre}.router_biases")).topk(m["num_experts_per_tok"], dim=-1).indices
        wts = scores.gather(1, top)
        wts = wts / wts.sum(-1, keepdim=True) * m["routed_scale"]
        lat = self.lin(shortcut, f"{pre}.routed_expert_down_proj.weight")
        routed = torch.zeros_like(lat)
        for e in top.unique().tolist():
            rows, slot = (top == e).nonzero(as_tuple=True)
            w1 = self.ck.mxfp4(f"{pre}.experts.{e}.w1.weight")
            w2 = self.ck.mxfp4(f"{pre}.experts.{e}.w2.weight")
            y = relu2(lat[rows] @ w1.T, c) @ w2.T
            routed.index_add_(0, rows, y * wts[rows, slot, None])
        routed = rms(routed, self.ck.v(f"{pre}.routed_expert_norm.weight"), self.eps)
        return shared + self.lin(routed, f"{pre}.routed_expert_up_proj.weight")

    # ---- one block over every prompt ----

    def block(self, b: int, states: list[torch.Tensor], dump) -> list[torch.Tensor]:
        mi, kind = self.mixers[b]
        ffn = self.ffns[b]
        pre = f"layers.{mi}"
        out = []
        for n, S in enumerate(states):
            x = self.read(S, f"{pre}.attention_connection.reader.read_logit", f"{pre}.attention_norm.weight")
            shortcut = None
            if ffn and ffn[1] == "moe":
                shortcut = self.read(S, f"{pre}.shortcut_moe_reader.read_logit", f"{pre}.shortcut_moe_pre_norm.weight")
            upd = self.gdp(x, pre) if kind == "gdp" else self.dsa(x, pre)[0]
            S = self.write(S, f"{pre}.attention_connection", upd)
            if ffn:
                fpre = pre if ffn[1] == "moe" else f"layers.{ffn[0]}"
                f = self.read(S, f"{fpre}.ffn_connection.reader.read_logit", f"{fpre}.ffn_norm.weight")
                upd = self.moe(f, shortcut, pre) if ffn[1] == "moe" else self.dense(f, fpre)
                S = self.write(S, f"{fpre}.ffn_connection", upd)
            if dump is not None:
                dump(n, b, S)
            out.append(S)
        return out

    def head(self, S: torch.Tensor, out_w: torch.Tensor) -> torch.Tensor:
        h = self.read(S, "wide_residual_readout.read_logit", "norm.weight")
        # bf16 weight, f32 accumulation, a slice of rows at a time: the f32 head alone is 3.2 GB.
        return torch.cat([h @ out_w[i : i + 32768].float().T for i in range(0, out_w.shape[0], 32768)], dim=-1)


def long_prompt(tok, effort: str, n: int) -> list[int]:
    """About `n` tokens of distinct records and a question on an early one: past the indexer's top-k, every query has
    to choose which earlier keys it reads."""
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest

    names = ["Alba", "Bruno", "Chiara", "Dario", "Elena", "Fabio", "Giulia", "Hugo", "Irene", "Jonas", "Karim", "Livia"]
    cities = ["Lisbon", "Oslo", "Turin", "Quito", "Hanoi", "Perth", "Tunis", "Lyon", "Osaka", "Lima", "Graz", "Cork"]
    jobs = ["baker", "pilot", "nurse", "welder", "teacher", "chemist", "farmer", "tailor", "judge", "potter"]
    rng = random.Random(359)
    lines, i = [], 0
    while True:
        i += 1
        lines.append(f"Entry {i}: {rng.choice(names)} lives in {rng.choice(cities)}, works as a {rng.choice(jobs)}, "
                     f"and keeps locker code {rng.randrange(1000, 9999)}.")
        text = "Here is a register.\n" + "\n".join(lines) + "\nWhat is the locker code in entry 3? Answer briefly."
        req = ChatCompletionRequest(messages=[UserMessage(content=text)], reasoning_effort=effort)
        ids = tok.encode_chat_completion(req).tokens
        if len(ids) >= n:
            return ids


def prompts(tok, effort: str) -> list[tuple[str, list[int]]]:
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest

    out = []
    for pid, text in TEXT_PROMPTS:
        if text is None:
            ids = tok.instruct_tokenizer.tokenizer.encode(RAW_TEXT, bos=True, eos=False)
        else:
            req = ChatCompletionRequest(messages=[UserMessage(content=text)], reasoning_effort=effort)
            ids = tok.encode_chat_completion(req).tokens
        out.append((pid, ids))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path, help="the release directory (params.json, consolidated-*)")
    ap.add_argument("--out", required=True, type=Path, help="golden/<name>: golden.json")
    ap.add_argument("--blob-dir", required=True, type=Path, help="where logits_last.f32 and the dumps go")
    ap.add_argument("--effort", default="high", choices=["low", "high", "max"], help="reasoning_effort of the prompts")
    ap.add_argument("--only", nargs="*", help="prompt ids to run (default: all)")
    ap.add_argument("--blocks", type=int, help="stop after this many blocks (a bisection, no golden)")
    ap.add_argument("--dump", action="store_true", help="also write every block's streams")
    ap.add_argument("--from-final", action="store_true", help="read the saved final streams and run only the head")
    ap.add_argument("--no-act-quant", action="store_true", help="keep the FP8 linears' inputs unrounded")
    ap.add_argument("--cut", type=int, help="keep only the first N tokens of every prompt (a causality check)")
    ap.add_argument("--long", type=int, help="also a prompt of about this many tokens, past the indexer's top-k")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tok = MistralTokenizer.from_file(str(args.model / "tekken.json"))
    params = json.loads((args.model / "params.json").read_text())
    ck = Checkpoint(args.model, args.device)
    model = Model(ck, params, act_quant=not args.no_act_quant)
    todo = [(pid, ids) for pid, ids in prompts(tok, args.effort) if not args.only or pid in args.only]
    if args.long:
        todo.append((f"long-{args.long}", long_prompt(tok, args.effort, args.long)))
    if args.cut:
        todo = [(pid, ids[: args.cut]) for pid, ids in todo]
    args.out.mkdir(parents=True, exist_ok=True)
    args.blob_dir.mkdir(parents=True, exist_ok=True)

    torch.set_grad_enabled(False)
    emb = ck.raw("tok_embeddings.weight")
    states = [emb[torch.tensor(ids)].to(args.device, torch.float32)[:, None, :].repeat(1, model.streams, 1)
              for _, ids in todo]

    def dump(n, b, S):
        d = args.blob_dir / "text" / todo[n][0] / "blocks"
        d.mkdir(parents=True, exist_ok=True)
        S.float().cpu().numpy().tofile(d / f"{b:02}.f32")

    nblocks = len(model.mixers) if args.blocks is None else args.blocks
    final = [args.blob_dir / "text" / pid / "final_streams.f32" for pid, _ in todo]
    if args.from_final:
        nblocks = 0
        states = [torch.from_file(str(f), size=S.numel(), dtype=torch.float32).view(S.shape).to(args.device)
                  for f, S in zip(final, states)]
    t0 = time.time()
    for b in range(nblocks):
        states = model.block(b, states, dump if args.dump else None)
        mi, kind = model.mixers[b]
        print(f"block {b:2} ({kind}, sublayer {mi}, ffn {model.ffns[b]}): {time.time() - t0:.0f}s "
              f"|S| {max(float(S.abs().max()) for S in states):.1f}", flush=True)
    if args.blocks is not None:
        return
    for f, S in zip(final, states):
        f.parent.mkdir(parents=True, exist_ok=True)
        S.cpu().numpy().tofile(f)
    out_w = ck.raw("output.weight").to(args.device)

    meta = {"model": "mistralai/NemoChonk-Nano-95B-A7B-Preview", "reference": "scripts/nemochonk_ref.py (f32)",
            "reasoning_effort": args.effort, "act_quant": not args.no_act_quant, "text": []}
    for (pid, ids), S in zip(todo, states):
        logits = model.head(S, out_w)
        d = args.blob_dir / "text" / pid
        d.mkdir(parents=True, exist_ok=True)
        logits[-1].float().cpu().numpy().tofile(d / "logits_last.f32")
        top = torch.log_softmax(logits[-1], -1).topk(10)
        meta["text"].append({"id": pid, "input_ids": ids, "argmax": logits.argmax(-1).tolist(),
                             "top10_last": {"ids": top.indices.tolist(), "logprobs": top.values.tolist()}})
        nxt = tok.instruct_tokenizer.tokenizer.decode([int(logits[-1].argmax())])
        print(f"{pid:14} {len(ids):5} -> {nxt!r} (p {math.exp(float(top.values[0])):.3f})", flush=True)
    (args.out / "golden.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()

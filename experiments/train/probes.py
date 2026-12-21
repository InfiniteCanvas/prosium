#!/usr/bin/env python3
"""Unified probes & diagnostics CLI + library functions (`name_split`, `recall_probe`, `measure_pass_norms`, `build_buffer`)."""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import types
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))

from common import LN2, ROOT, amp_ctx, build_cfg, load_ckpt_model  # noqa: E402
from hnet_v5 import HNetV5ByteLM, chunk_fast, dechunk  # noqa: E402

UNIFORM_FLOOR = math.log(256)
CAP9 = re.compile(rb"\b[A-Z][a-z]{8}\b")
INVENTED = [b"Vaelthorn", b"Kaelorrow", b"Sorrelane", b"Maravelle", b"Thornwick", b"Duskhaven", b"Emberlyne", b"Ashbourne"]
FACTS = [b"Vaelthorn", b"Mirielle", b"Kaelendor", b"Zhaaqel"]
NAMES_3CAT = {
    "familiar": [b"Elizabeth", b"Jonathan", b"Charlotte"],
    "invented": [b"Vaelthorn", b"Mirielle", b"Kaelen"],
    "nonsense": [b"Kvrnnthq", b"Zhaaqel", b"Pxbmvtr"],
}
MENTION_TPL = b"The stranger called himself %s. %s had come from the north, and %s was afraid. Nobody had heard of %s before, yet %s spoke as though we knew him. "
REEMIT_TPL = b"%s said that %s would arrive before dawn, and %s waited all night for %s to come."
MOD = 1000
COT_RULES = {
    "x+7": lambda v: (v + 7) % MOD, "x+13": lambda v: (v + 13) % MOD, "x+37": lambda v: (v + 37) % MOD,
    "x-11": lambda v: (v - 11) % MOD, "x*2": lambda v: (v * 2) % MOD, "x*3": lambda v: (v * 3) % MOD,
    "x*2+1": lambda v: (v * 2 + 1) % MOD, "x*3-2": lambda v: (v * 3 - 2) % MOD,
    "x*2+3": lambda v: (v * 2 + 3) % MOD, "x*4+1": lambda v: (v * 4 + 1) % MOD,
}
OPS = {"direct": b" \xe2\x87\x9b ", "chain": b" \xe2\x87\x9d "}


# ---- Library Functions (used by train_v5, bench, pointer_tasks) --------------

@torch.no_grad()
def name_split(model, docs, device, n_windows: int = 12, window: int = 1024, max_subs: int = 4, seed: int = 0):
    rng = random.Random(seed)
    wins = [d[off:off + window] for d in docs for off in range(0, max(0, len(d) - window) + 1, window) if len(CAP9.findall(d[off:off + window])) >= 2]
    rng.shuffle(wins)
    acc = {k: 0 for k in ("word0", "word1", "name0", "name1", "n")}
    for w in wins[:n_windows]:
        pos = [m.start() for m in CAP9.finditer(w)]
        chosen = rng.sample(pos, min(max_subs, len(pos)))
        names = [rng.choice(INVENTED) for _ in chosen]
        texts = [w] + [w[:p] + nm + w[p + 9:] for p, nm in zip(chosen, names)]
        b0, b1 = model.chunk_boundaries(torch.tensor([list(t) for t in texts], dtype=torch.long, device=device))
        for i, p in enumerate(chosen):
            if w[p:p + 9] in INVENTED:
                continue
            acc["word0"] += int(b0[0, p + 1:p + 9].sum() > 0)
            acc["word1"] += int(b1[0, p + 1:p + 9].sum() > 0)
            acc["name0"] += int(b0[i + 1, p + 1:p + 9].sum() > 0)
            acc["name1"] += int(b1[i + 1, p + 1:p + 9].sum() > 0)
            acc["n"] += 1
    n = max(acc["n"], 1)
    return {"n": acc["n"], "word_stage0": acc["word0"] / n, "name_stage0": acc["name0"] / n,
            "word_stage1": acc["word1"] / n, "name_stage1": acc["name1"] / n, "ratio_stage1": acc["name1"] / max(acc["word1"], 1)}


@torch.no_grad()
def _fact_surprise(model, text: bytes, fact: bytes, device) -> float:
    logits, _ = model(torch.tensor([list(text)], dtype=torch.long, device=device))
    lp = F.log_softmax(logits[0].float(), -1)
    pos = text.rfind(fact)
    return float("nan") if pos < 0 else float(np.mean([-lp[pos + j - 1, text[pos + j]].item() for j in range(1, len(fact))]))


@torch.no_grad()
def recall_probe(model, prose: bytes, device, facts=None, distances=(200, 500, 1000)):
    facts, out = facts or FACTS, {}
    for d in distances:
        if len(prose) < d + 64:
            continue
        filler = prose[:d]
        seen_s = [_fact_surprise(model, b"Remember this name: " + f + b".\n\n" + filler + b"\n\nThe name was " + f, f, device) for f in facts]
        ctrl_s = [_fact_surprise(model, filler + b"\n\nThe name was " + f, f, device) for f in facts]
        seen, ctrl = float(np.mean(seen_s)), float(np.mean(ctrl_s))
        out[str(d)] = {"seen": seen, "control": ctrl, "margin": ctrl - seen, "margin_over_control": (ctrl - seen) / max(ctrl, 1e-9), "n": len(seen_s)}
    return out


def build_buffer(run_args: dict, args) -> tuple[np.ndarray, str]:
    if getattr(args, "eval_npy", None):
        return np.load(args.eval_npy), f"--eval-npy {args.eval_npy}"
    from data_v5 import MixedCorpus, cache_path, data_path
    for key, fname in (("fineweb_bytes", "fineweb"), ("gutenberg_bytes", "gutenberg")):
        q = int(run_args.get(key, 0))
        if q > 0:
            name = f"{fname}_{q // 1_000_000}mb.eval.npy"
            try:
                cand = cache_path(name)
            except FileNotFoundError:
                cand = ROOT / "data/processed/v5cache" / name
            if cand.exists():
                return np.load(cand), f"held-out {fname} eval buffer {cand.name}"
            if fname == "fineweb" and getattr(args, "build_run_corpus", False):
                c = MixedCorpus(data_path("fineweb_edu.jsonl"), data_path("gutenberg_norm.jsonl"), data_path("splits/gutenberg_split.json"),
                                fineweb_bytes=q, gutenberg_bytes=int(run_args.get("gutenberg_bytes", 0)), cache_dir=None)
                return np.asarray(c.eval_bufs["fineweb"], dtype=np.uint8), f"rebuilt {fname} eval buffer"
            raise SystemExit(f"no cached eval buffer at {cand}; pass --eval-npy" + (" or --build-run-corpus" if fname == "fineweb" else ""))
    if run_args.get("prog_task"):
        from synth_tasks import DEFAULT_MODULI, ProgSource
        src = ProgSource(form=run_args.get("prog_form", "direct"), moduli=DEFAULT_MODULI, max_depth=run_args.get("prog_max_depth", 8), seed=args.seed)
        return np.asarray(src.sample_bytes(args.bytes), dtype=np.uint8), f"fresh program draws, seed {args.seed}"
    if run_args.get("curriculum_stage", -1) >= 0:
        from synth_tasks import CurriculumGen, GATE_PARTITION, STAGES
        gen = CurriculumGen(STAGES[run_args["curriculum_stage"]], GATE_PARTITION, seed=args.seed)
        return np.asarray(gen.sample_bytes(args.bytes), dtype=np.uint8), f"GATE stage {run_args['curriculum_stage']} seed {args.seed}"
    raise SystemExit("cannot infer a held-out buffer; use --eval-npy")


_rms = lambda t: float(t.float().pow(2).mean().sqrt())  # noqa: E731


@torch.no_grad()
def measure_pass_norms(model: HNetV5ByteLM, x_bytes: torch.Tensor, dev: str) -> dict:
    inner, captured = model.inner, {}
    hook = inner.register_forward_pre_hook(lambda _m, inp: captured.setdefault("z", inp[0].detach()) and None)
    amp = amp_ctx(dev)
    try:
        with amp:
            model(x_bytes)
    finally:
        hook.remove()
    z = captured["z"]
    with amp:
        x = inner.in_norm(inner.proj_in(z)) if inner.use_proj else inner.pad(z)
        for blk in inner.pre_blocks:
            x = blk(x)
        m = torch.zeros_like(x) if inner.latent_init == "zero" else (F.rms_norm(x.float(), (inner.d,)).to(x.dtype) if inner.state_norm else x)
        x_read = inner.input_proj(x) if inner.input_proj is not None else None
        sharing, local_w, cap, n_passes = inner.kv_sharing and any(inner.is_attn), inner.local_window, None, int(inner.gate.shape[0])
        init_rms = round(_rms(m), 5)
        hc = getattr(inner, "hc", None)
        H = hc.expand(m) if hc is not None else None
        passes = []
        for r in range(n_passes):
            m_prev = m
            if H is not None:
                H_pre, H_post, H_res = hc.routing(H, r)
                m_in = hc.read(H, H_pre)
            elif inner.input_mix and r > 0:
                alpha = torch.sigmoid(inner.input_mix_logit).to(m.dtype)
                m_in = (1.0 - alpha) * m + alpha * x
            else:
                m_in = m
            h_in = inner.loop_norm(m_in) + inner.loop_pos[r] + (x_read if x_read is not None else 0)
            out = h_in
            for i, blk in enumerate(inner.blocks):
                is_a = inner.is_attn[i]
                if r == 0 and sharing and is_a:
                    blk.attn._capture = {}
                out = blk(out, shared=(cap[i] if (r > 0 and cap is not None and is_a) else None),
                          window_override=(None if (r == 0 or not sharing or not is_a) else local_w), pass_idx=r)
            if r == 0 and sharing:
                cap = []
                for i, blk in enumerate(inner.blocks):
                    if inner.is_attn[i]:
                        c = blk.attn._capture
                        cap.append((c["k"], c["v"], c["pos"]))
                        blk.attn._capture = None
                    else:
                        cap.append(None)
            delta = out - h_in
            if inner.orthogonal_write:
                hh = h_in / h_in.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                delta = delta - (delta * hh).sum(-1, keepdim=True) * hh
            if inner.write_norm:
                delta = F.rms_norm(delta, (delta.shape[-1],))
            step_raw = inner.gate[r].to(m.dtype).unsqueeze(0).unsqueeze(0) * delta
            if H is not None:
                H = hc.write(H, step_raw, H_post, H_res, (inner.gate[r].detach().abs().amax() > 0).to(H.dtype))
                m = hc.collapse(H)
                step_vec = m - m_prev
                Hf = F.normalize(H.float(), dim=-1)
                sim = torch.einsum("bmcd,bmed->bmce", Hf, Hf)
                stream_cos = float(sim[:, :, ~torch.eye(H.shape[2], dtype=torch.bool, device=H.device)].mean())
            else:
                step_vec, m, stream_cos = step_raw, m + step_raw, None
                if inner.state_norm:
                    m = F.rms_norm(m.float(), (inner.d,)).to(m.dtype)
            prev_rms, step_rms = max(_rms(m_prev), 1e-8), _rms(step_vec)
            entry = {
                "pass": r + 1, "step_rms": round(step_rms, 5), "m_rms": round(_rms(m), 5),
                "cos_prev": round(float(F.cosine_similarity(m.float(), m_prev.float(), dim=-1).mean()), 5),
                "cos_step": round(float(F.cosine_similarity(step_vec.float(), m_prev.float(), dim=-1).mean()), 5),
                "rel_move": round(step_rms / prev_rms, 5),
            }
            if stream_cos is not None:
                entry["stream_cos_mean"] = round(stream_cos, 5)
            passes.append(entry)
    rep = {"init_rms": init_rms, "passes": passes}
    if hc is not None:
        rep["exit_weights"] = [round(float(v), 5) for v in F.softmax(hc.exit_logits.float(), dim=0)]
    if getattr(inner, "input_mix_logit", None) is not None:
        rep["input_mix_alpha"] = round(float(torch.sigmoid(inner.input_mix_logit)), 5)
    return rep


# ---- Subcommands -------------------------------------------------------------

def cmd_abl(args) -> int:
    if args.batch < 2:
        raise SystemExit("--batch must be >= 2")
    dev = args.device if torch.cuda.is_available() else "cpu"
    run_args = json.loads((Path(args.ckpt).parent / "config.json").read_text())["args"]
    ev, buf_desc = build_buffer(run_args, args)
    model, _, ck = load_ckpt_model(args.ckpt, dev, strict=False)
    inner, n_gates = model.inner, int(model.inner.gate.shape[0])
    n_win = (min(int(args.bytes), len(ev)) // args.block // args.batch) * args.batch
    buf = np.asarray(ev[: n_win * args.block], dtype=np.int64)
    batches = [torch.from_numpy(buf[w * args.block : (w + args.batch) * args.block].reshape(args.batch, args.block)).to(dev) for w in range(0, n_win, args.batch)]

    def per_window() -> np.ndarray:
        out = []
        with torch.no_grad(), amp_ctx(dev):
            for x in batches:
                ce = F.cross_entropy(model(x)[0][:, :-1].float().transpose(1, 2), x[:, 1:], reduction="none").mean(dim=1)
                out.extend(ce.float().cpu().tolist())
        return np.asarray(out)

    full = per_window()
    class _Zero(torch.nn.Module):
        def forward(self, t): return torch.zeros_like(t)
    orig = inner.out_norm
    inner.out_norm = _Zero()
    try: abl = per_window()
    finally: inner.out_norm = orig

    saved = inner.gate.detach().clone()
    with torch.no_grad(): inner.gate.zero_()
    try: gz = per_window()
    finally:
        with torch.no_grad(): inner.gate.copy_(saved)

    h = inner.register_forward_hook(lambda _m, inp, _o: inp[0])
    try: comp = per_window()
    finally: h.remove()

    bs = args.batch
    h = inner.register_forward_hook(lambda _m, _i, o: o.roll(shifts=1, dims=0) if o.shape[0] == bs else o)
    try: res = per_window()
    finally: h.remove()

    def stats(vec):
        d = full - vec
        sd = float(np.std(d, ddof=1))
        return {"loss": float(vec.mean()), "past_uniform_floor": bool(vec.mean() > UNIFORM_FLOOR),
                "delta_mean": float(d.mean()), "delta_std": sd, "delta_sem": sd / math.sqrt(len(d))}

    results = {"abl": stats(abl), "gate_zero": stats(gz), "compute": stats(comp), "resample": stats(res)}
    passes = None
    if n_gates > 1:
        curve = []
        for n in range(1, n_gates + 1):
            with torch.no_grad():
                inner.gate.zero_()
                inner.gate[:n].copy_(saved[:n])
            curve.append(per_window())
        with torch.no_grad(): inner.gate.copy_(saved)
        passes = {"loss_by_n": {f"n{n + 1}": float(c.mean()) for n, c in enumerate(curve)},
                  "delta_vs_n1": {f"n{n + 1}-n1": {"mean": float((curve[n] - curve[0]).mean()),
                                                    "sem": float(np.std(curve[n] - curve[0], ddof=1)) / math.sqrt(len(curve[n]))}
                                  for n in range(1, n_gates)}}
    print(f"full={full.mean():.4f} nats ({full.mean()/LN2:.4f} bpb) | " + " ".join(f"{k}={v['delta_mean']:+.4f}" for k, v in results.items()))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            "ckpt": str(args.ckpt), "step": ck.get("step"), "buffer": buf_desc, "buffer_bytes": n_win * args.block,
            "n_windows": n_win, "units": "nats", "sign": "negative = the path helps", "seed": args.seed,
            "full_loss": float(full.mean()), "full_bpb": float(full.mean() / LN2), "uniform_floor": UNIFORM_FLOOR,
            "results": results, "pass_curve": passes,
        }, indent=1) + "\n")
    return 0


def cmd_boundary_timing(args) -> int:
    from synth_tasks import RULE_NAMES, STAGES, CurriculumSource, gate_gen, gen_mod
    dev = args.device if torch.cuda.is_available() else "cpu"
    model, _, _ = load_ckpt_model(args.ckpt, dev, strict=False)
    stage = STAGES[args.stage]
    summarise = lambda since, h0, h1, n: {  # noqa: E731
        "n": n, "stage0_boundary_in_window": h0, "stage0_frac": h0 / max(n, 1),
        "stage1_boundary_in_window": h1, "stage1_frac": h1 / max(n, 1),
        "since_last_stage1_boundary": {"median": float(np.median(ok := [s for s in since if s >= 0])) if ok else None,
                                       "mean": float(np.mean(ok)) if ok else None, "p90": float(np.percentile(ok, 90)) if ok else None,
                                       "max": int(max(ok)) if ok else None, "none_at_all": since.count(-1)},
    }
    summary = {"ckpt": str(args.ckpt), "stage": stage.idx, "seed": args.seed, "mode": "packed" if args.packed else "isolated"}
    rng = random.Random(args.seed)
    if not args.packed:
        h0 = h1 = 0
        since, n_c1, op = [], [], OPS[stage.form]
        for _ in range(args.n):
            k, name, x = rng.choice(stage.gate_depths()), rng.choice(RULE_NAMES), gate_gen._seed(rng)
            x0 = x
            for _ in range(k):
                x = gen_mod._apply(name, x, gen_mod.mod)
            prompt = f"series {name} seed {x0:03d} n {k:02d}".encode() + op
            b0, b1 = model.chunk_boundaries(torch.tensor([list(prompt)], dtype=torch.long, device=dev))
            b0, b1 = b0.float().cpu().numpy()[0], b1.float().cpu().numpy()[0]
            h0 += int(b0[len(prompt) - len(op) : len(prompt)].any())
            h1 += int(b1[len(prompt) - len(op) : len(prompt)].any())
            prev = np.nonzero(b1)[0][np.nonzero(b1)[0] <= len(prompt) - 1]
            since.append(int(len(prompt) - 1 - prev[-1]) if len(prev) else -1)
            n_c1.append(int(b1.sum()))
        summary.update(summarise(since, h0, h1, args.n))
        summary["stage1_boundaries_per_prompt_median"] = float(np.median(n_c1))
    else:
        x, _ = CurriculumSource(stage.idx, rehearsal=0.15, seed=args.seed).get_batch(args.n_windows, args.block, rng, dev)
        keep0, keep1, bpc1, per_op, offsets = [], [], [], {k: {"since": [], "h0": 0, "h1": 0, "n": 0} for k in OPS}, Counter()
        for w in range(x.shape[0]):
            xw = x[w:w + 1]
            b0, b1 = model.chunk_boundaries(xw)
            b0, b1 = b0.float().cpu().numpy()[0], b1.float().cpu().numpy()[0]
            keep0.append(float(b0.mean()))
            keep1.append(float(b1.sum()) / max(int(b0.sum()), 1))
            bpc1.append(x.shape[1] / max(float(b1.sum()), 1.0))
            raw, nz1 = bytes(xw[0].cpu().numpy().astype(np.uint8).tolist()), np.nonzero(b1)[0]
            for kind, op in OPS.items():
                i = raw.find(op)
                while i != -1:
                    pp = i + len(op) - 1
                    if i >= 1 and pp < x.shape[1]:
                        d = per_op[kind]
                        d["n"] += 1
                        d["h0"] += int(b0[i:pp + 1].any())
                        d["h1"] += int(b1[i:pp + 1].any())
                        prev = nz1[nz1 <= pp]
                        s_ = int(pp - prev[-1]) if len(prev) else -1
                        d["since"].append(s_)
                        if s_ >= 0: offsets[s_] += 1
                    i = raw.find(op, i + 1)
        summary.update({"n_windows": args.n_windows, "block": args.block, "keep0": float(np.mean(keep0)), "keep1": float(np.mean(keep1)),
                        "bytes_per_stage1_chunk": float(np.mean(bpc1)),
                        "per_operator": {k: summarise(d["since"], d["h0"], d["h1"], d["n"]) for k, d in per_op.items() if d["n"] > 0}})
    print(json.dumps({k: v for k, v in summary.items() if k != "offset_exact_0_40"}, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=1) + "\n")
    return 0


def cmd_cot_pair(args) -> int:
    dev = args.device if torch.cuda.is_available() else "cpu"
    model, _, ck = load_ckpt_model(args.ckpt, dev, strict=False)
    rng = random.Random(args.seed)
    def _gen(prompt: bytes, n_new: int) -> str:
        ids, out = torch.tensor([list(prompt)], dtype=torch.long, device=dev), []
        for _ in range(n_new):
            tok = int(model(ids)[0][0, -1].argmax())
            out.append(tok)
            ids = torch.cat([ids, torch.tensor([[tok]], dtype=torch.long, device=dev)], dim=1)
            if chr(tok) == "\n": break
        return bytes(out).decode("utf-8", "ignore")
    td = tc = 0
    depths = [int(x) for x in args.depths.split(",")]
    for k in depths:
        ok_d = ok_c = 0
        for _ in range(args.n):
            rule, seed = rng.choice(list(COT_RULES)), rng.randrange(MOD)
            v = seed
            for _ in range(k): v = COT_RULES[rule](v)
            pref = f"series {rule} seed {seed:03d} n {k:02d}"
            m = re.search(r"\d{1,4}", _gen((pref + " ⇛ ").encode(), 6))
            if m and int(m.group()) == v: ok_d += 1
            nums = re.findall(r"\d{1,4}", _gen((pref + " ⇝ ").encode(), (k + 1) * 6 + 8))
            if nums and int(nums[-1]) == v: ok_c += 1
        td += ok_d
        tc += ok_c
        print(f"{k:>6} {100*ok_d/args.n:>7.0f}% {100*ok_c/args.n:>7.0f}%")
    n = args.n * len(depths)
    print(f"overall: direct {100*td/n:.1f}%  chain {100*tc/n:.1f}%")
    return 0


def legacy_router_forward(self, x):
    B, T, _ = x.shape
    if T < 2:
        p = torch.ones(B, T, device=x.device, dtype=x.dtype)
        return p, p
    with torch.autocast("cuda", enabled=False):
        cos = F.cosine_similarity(self.q(x[:, :-1].float()), self.k(x[:, 1:].float()), dim=-1)
    p = ((1 - cos) / 2).clamp(0.0, 1.0)
    p = F.pad(p.to(x.dtype), (1, 0), value=1.0)
    return p, (p >= 0.5).to(x.dtype)


def cmd_hierarchy(args) -> int:
    from synth_tasks import STAGES, gate
    dev = args.device if torch.cuda.is_available() else "cpu"
    model, _, _ = load_ckpt_model(args.ckpt, dev, strict=False)
    if args.legacy_router:
        assert not model.stage0.router.tie
        model.stage0.router.forward = types.MethodType(legacy_router_forward, model.stage0.router)
    stage = STAGES[args.stage]
    full = gate(model, stage, n=args.n, device=dev)
    h = model.stage0.child.child.register_forward_hook(lambda _m, _i, o: torch.zeros_like(o))
    try: ablated = gate(model, stage, n=args.n, device=dev)
    finally: h.remove()
    drop = full["accuracy"] - ablated["accuracy"]
    print(f"full={full['accuracy']:.3f} stage0_only={ablated['accuracy']:.3f} drop={drop:+.3f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"ckpt": str(args.ckpt), "stage": args.stage, "legacy_router": bool(args.legacy_router), "n": args.n,
                                              "full": {k: full[k] for k in ("correct", "n", "accuracy", "wilson_lo", "wilson_hi")},
                                              "stage0_only": {k: ablated[k] for k in ("correct", "n", "accuracy", "wilson_lo", "wilson_hi")},
                                              "accuracy_drop": drop}, indent=1) + "\n")
    return 0


def cmd_next_head(args) -> int:
    from data_v5 import MixedCorpus, cache_path, data_path
    dev = args.device if torch.cuda.is_available() else "cpu"
    model, cfg, ck = load_ckpt_model(args.ckpt, dev, strict=False)
    assert cfg.next_chunk_head
    run_args = json.loads((Path(args.ckpt).parent / "config.json").read_text())["args"]
    fw = int(run_args.get("fineweb_bytes", 0))
    cache = ROOT / "data/processed/v5cache"
    def find_c(name):
        return (cache / name) if (cache / name).exists() else cache_path(name)
    cand = cache / f"fineweb_{fw // 1_000_000}mb.eval.npy"
    skip, tr = 0, None
    if args.eval_npy or cand.exists():
        ev = np.load(args.eval_npy or cand)
        tr_name = f"fineweb_{fw // 1_000_000}mb.train.npy" if (cache / f"fineweb_{fw // 1_000_000}mb.train.npy").exists() and fw >= 11_500_000_000 else "fineweb_11500mb.train.npy"
        tr_path = args.train_npy or find_c(tr_name)
    else:
        c = MixedCorpus(data_path("fineweb_edu.jsonl"), data_path("gutenberg_norm.jsonl"), data_path("splits/gutenberg_split.json"), fineweb_bytes=fw, gutenberg_bytes=0, cache_dir=None)
        ev = np.asarray(c.eval_bufs["fineweb"], dtype=np.uint8)
        tr_path = args.train_npy or find_c("fineweb_11500mb.train.npy")
        skip = max(len(ev) // 2048 + 1, (400_002_148 + len(ev)) // 2048)
    tr = np.load(tr_path, mmap_mode="r")
    if skip == 0:
        skip = len(ev) // 2048 + 1

    @torch.no_grad()
    def head_pairs(x, source="chunk", align="next_byte"):
        model(x)
        out, idx0 = model.stage0._last_child_out, model.stage0._last_idx
        B, T = x.shape
        T0 = out.shape[1]
        ar = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        start = torch.full((B, T0), T, device=x.device, dtype=torch.long).scatter_reduce(1, idx0, ar, reduce="amin", include_self=True)
        base, state, first = (start[:, 1:], out[:, :-1], 0) if align == "next_chunk" else (start, out, 1)
        if source == "embed":
            state = model._last_emb.gather(1, base.clamp(max=T - 1).unsqueeze(-1).expand(-1, -1, model._last_emb.shape[-1]))
        pairs = []
        for j in range(cfg.next_chunk_bytes):
            pos = base + first + j
            ok = (base < T) & (pos < T)
            if ok.any():
                pairs.append((j, model.next_head(state + model.next_pos.weight[j])[ok], x.gather(1, pos.clamp(max=T - 1))[ok]))
        return pairs

    hist_j = {}
    for b in range(args.marginal_bytes // 2048):
        base = (skip + b) * 2048
        xt = torch.from_numpy(np.asarray(tr[base:base + 2048], dtype=np.int64)).unsqueeze(0).to(dev)
        for j, _lg, tgt in head_pairs(xt, "chunk", args.align):
            hist_j[j] = hist_j.get(j, torch.zeros(256, device=dev)) + torch.bincount(tgt, minlength=256).float()
    logp_j = {j: torch.log((h + 1e-3) / (h + 1e-3).sum()) for j, h in hist_j.items()}
    agg, lm_tot = {}, 0.0
    for b in range(args.batches):
        s = b * 2048
        if s + 2048 > len(ev): break
        x = torch.from_numpy(np.asarray(ev[s:s + 2048], dtype=np.int64)).unsqueeze(0).to(dev)
        lm_tot += F.cross_entropy(model(x)[0][:, :-1].reshape(-1, 256).float(), x[:, 1:].reshape(-1)).item()
        for j, lg, tgt in head_pairs(x, args.source, args.align):
            a = agg.setdefault(j, {"ce": 0.0, "h": 0.0, "n": 0})
            a["ce"] += F.cross_entropy(lg.float(), tgt, reduction="sum").item()
            a["h"] += (-logp_j[j][tgt]).mean().item() * int(tgt.numel())
            a["n"] += int(tgt.numel())
    rows = {j: {"n": a["n"], "head_ce": a["ce"] / a["n"], "marginal_h": a["h"] / a["n"], "gain": (a["h"] - a["ce"]) / a["n"]} for j, a in sorted(agg.items())}
    ok_pos = all(v["gain"] > 0.05 for j, v in rows.items() if j >= 1)
    print(f"next_head ok_pos={ok_pos} rows={rows}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"ckpt": str(args.ckpt), "step": ck.get("step"), "model_next_byte_nats": lm_tot / max(args.batches, 1),
                                              "align": args.align, "offsets": rows, "passes_marginal_offsets_ge_1": bool(ok_pos)}, indent=1) + "\n")
    return 0 if ok_pos else 1


def cmd_pass_norms(args) -> int:
    if args.bytes is None:
        args.bytes = args.batch * args.block
    dev = args.device if torch.cuda.is_available() else "cpu"
    run_args = json.loads((Path(args.ckpt).parent / "config.json").read_text())["args"]
    ev, buf_desc = build_buffer(run_args, args)
    x_bytes = torch.from_numpy(np.asarray(ev[: args.batch * args.block], dtype=np.uint8).reshape(args.batch, args.block).astype(np.int64)).to(dev)
    model, _, _ = load_ckpt_model(args.ckpt, dev, strict=False)
    rep = measure_pass_norms(model, x_bytes, dev)
    rep["ckpt"], rep["buffer"] = args.ckpt, buf_desc
    Path(args.out).write_text(json.dumps(rep, indent=2))
    print(f"pass_norms ({args.ckpt}): init_rms={rep['init_rms']}")
    return 0


def cmd_router_swap(args) -> int:
    from synth_tasks import STAGES, CurriculumSource, gate
    dev = args.device if torch.cuda.is_available() else "cpu"
    model, cfg, ck = load_ckpt_model(args.ckpt, dev, strict=False)
    stage, r0 = STAGES[args.stage], model.stage0.router
    out = {"ckpt": str(args.ckpt), "step": ck.get("step"), "stage": stage.idx, "stage0_router_tied": bool(r0.tie), "orders": {}}
    for order in ("post_fix", "legacy"):
        if order == "legacy" and r0.tie: continue
        orig = r0.forward
        if order == "legacy": r0.forward = types.MethodType(legacy_router_forward, r0)
        try:
            g = gate(model, stage, n=args.n, device=dev)
            x, _ = CurriculumSource(stage.idx, rehearsal=0.15, seed=1234).get_batch(16, 2048, random.Random(1234), dev)
            k0 = float(np.mean([float(model.chunk_boundaries(x[w:w + 1])[0].float().mean()) for w in range(16)]))
        finally:
            r0.forward = orig
        out["orders"][order] = {"gate_correct": g["correct"], "gate_n": g["n"], "gate_acc": g["accuracy"], "keep0_packed_windows": k0}
        print(f"  {order}: gate={g['accuracy']:.4f} keep0={k0:.4f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    return 0


@torch.no_grad()
def _run_pass_curve(ckpt_d: str, eval_npy: Path, out_path: Path, device: str, n_bytes: int = 65536, block: int = 2048, batch: int = 2) -> dict:
    model, _, ck = load_ckpt_model(ckpt_d, device)
    inner, r_max = model.inner, int(model.inner.gate.shape[0])
    ev = np.load(eval_npy, mmap_mode="r")
    n_win = (min(n_bytes, len(ev)) // block // batch) * batch
    buf = np.asarray(ev[: n_win * block], dtype=np.int64)
    batches = [torch.from_numpy(buf[w * block : (w + batch) * block].reshape(batch, block)).to(device) for w in range(0, n_win, batch)]
    per_pass = {}
    try:
        for r in range(1, r_max + 1):
            inner._passes_override = r
            wins = []
            with amp_ctx(device):
                for xb in batches:
                    wins.extend(F.cross_entropy(model(xb)[0][:, :-1].float().transpose(1, 2), xb[:, 1:], reduction="none").mean(1).float().cpu().tolist())
            per_pass[r] = np.asarray(wins, dtype=np.float64)
    finally:
        inner._passes_override = None
    pnorms = measure_pass_norms(model, batches[0], device)
    li, nbp = model.loop_instrument(), {p["pass"]: p for p in pnorms["passes"]}
    summary = []
    for r in range(1, r_max + 1):
        arr = per_pass[r]
        row = {"pass": r, "loss_nats": round(float(arr.mean()), 6), "bpb": round(float(arr.mean()) / LN2, 6),
               "sem_nats": round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 6),
               "gate_abs_mean": li["gate_means"][r - 1], "gate_corr_vs_0": 1.0 if r == 1 else li["gate_corr_vs_0"][r - 2],
               **{k: nbp[r][k] for k in ("step_rms", "m_rms", "cos_prev", "cos_step", "rel_move")}}
        if r > 1:
            adj, cum = per_pass[r] - per_pass[r - 1], per_pass[r] - per_pass[1]
            asem, csem = float(np.std(adj, ddof=1) / math.sqrt(len(adj))), float(np.std(cum, ddof=1) / math.sqrt(len(cum)))
            row.update(adj_delta_nats=round(float(adj.mean()), 6), adj_delta_sem=round(asem, 6),
                       adj_z=round(float(adj.mean()) / max(asem, 1e-12), 2), adj_delta_bpb=round(float(adj.mean()) / LN2, 6),
                       cum_delta_nats=round(float(cum.mean()), 6), cum_delta_sem=round(csem, 6))
        summary.append(row)
    payload = {"ckpt": ckpt_d, "step": ck.get("step"), "buffer": str(eval_npy), "n_windows": n_win, "init_rms": pnorms["init_rms"], "loop_pos_rms": li["loop_pos_rms"], "passes": summary}
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


@torch.no_grad()
def _run_entity_diag(ckpts: dict[str, str], eval_npy: Path, out_path: Path, device: str) -> dict:
    from eval_suite import sample_full_forward
    ev = np.load(eval_npy, mmap_mode="r")
    raw_2mb = bytes(np.asarray(ev[: 2 * 1024 * 1024], dtype=np.uint8).tolist())
    docs = [raw_2mb[i : i + 4096] for i in range(0, len(raw_2mb) - 4096 + 1, 4096)]
    filler = bytes(np.asarray(ev[:2000], dtype=np.uint8).tolist())
    arms_out = {}
    for arm, cp in ckpts.items():
        model, _, ck = load_ckpt_model(cp, device)
        ns = name_split(model, docs, device, n_windows=32, window=1024, max_subs=4, seed=0)
        with amp_ctx(device):
            rec = recall_probe(model, filler, device, facts=FACTS, distances=(200, 500, 1000))
        mention, reemit = {}, {}
        for kind, names in NAMES_3CAT.items():
            curves = []
            for nm in names:
                p = MENTION_TPL.replace(b"%s", nm)
                lp = F.log_softmax(model(torch.tensor(list(p), dtype=torch.long, device=device)[None])[0].float(), -1)[0]
                pos, st = [], 0
                while (i := p.find(nm, st)) >= 0:
                    pos.append(i)
                    st = i + len(nm)
                curves.append([float(np.mean([-lp[q + j - 1, p[q + j]].item() for j in range(1, len(nm))])) for q in pos])
            mean = np.asarray(curves, dtype=np.float64).mean(axis=0)
            mention[kind] = {"curve": [round(float(v), 4) for v in mean], "first": round(float(mean[0]), 4), "fifth": round(float(mean[4]), 4)}
            tot_h = tot_n = 0
            per_n = {}
            for nm in names:
                pb = REEMIT_TPL.replace(b"%s", nm)
                h = sum(int(nm in sample_full_forward(model, pb, 160, 0.8, 0.95, seed=s, device=device)) for s in range(6))
                tot_h += h
                tot_n += 6
                per_n[nm.decode("ascii")] = {"hits": h, "n": 6}
            reemit[kind] = {"hits": tot_h, "n": tot_n, "rate": round(tot_h / max(tot_n, 1), 4), "per_name": per_n}
        arms_out[arm] = {"ckpt": cp, "step": ck.get("step"), "n_params": model.n_params(), "name_split": ns, "recall_probe": rec, "mention_1_to_5": mention, "re_emission": reemit}
        del model
        if device == "cuda": torch.cuda.empty_cache()
    payload = {"eval_npy": str(eval_npy), "arms": arms_out}
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def cmd_v13_diag(args) -> int:
    dev = args.device if torch.cuda.is_available() else "cpu"
    eval_npy = Path(args.eval_npy)
    if args.entity_only:
        ckpts = {s.split("=", 1)[0].strip(): s.split("=", 1)[1].strip() for s in args.entity_ckpts}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        _run_entity_diag(ckpts, eval_npy, Path(args.out), dev)
        return 0
    if args.pass_curve_only:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        _run_pass_curve(args.ckpt, eval_npy, Path(args.out), dev)
        return 0
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _run_pass_curve(args.ckpt_d, eval_npy, out_dir / "arm_d_pass_curve.json", dev)
    _run_entity_diag({"A-wn": args.ckpt_awn, "D": args.ckpt_d, "B": args.ckpt_b}, eval_npy, out_dir / "entity_handling.json", dev)
    return 0


def cmd_inner(args) -> int:
    dev = args.device if torch.cuda.is_available() else "cpu"
    model, _, ck = load_ckpt_model(args.ckpt, dev, strict=False)
    ev = np.load(Path(args.cache_dir) / "fineweb_13750mb.eval.npy", mmap_mode="r")
    rng = np.random.default_rng(7)
    x = torch.from_numpy(np.stack([np.asarray(ev[s : s + args.block], dtype=np.int64) for s in rng.integers(0, len(ev) - args.block - 1, size=args.batch)])).to(dev)
    s0 = model.stage0
    inner = s0.child if model.cfg.n_stages == 1 else s0.child.child
    model.train()
    lg, _ = model(x)
    F.cross_entropy(lg[:, :-1].reshape(-1, 256).float(), x[:, 1:].reshape(-1)).backward()
    gn = lambda m: sum(float(p.grad.detach().float().pow(2).sum()) for p in m.parameters() if p.grad is not None) ** 0.5  # noqa: E731
    print(f"grad_norm inner={gn(inner):.4f} stage0={gn(s0):.4f}")
    model.eval()
    loss_of = lambda: float(F.cross_entropy(model(x)[0][:, :-1].reshape(-1, 256).float(), x[:, 1:].reshape(-1)))  # noqa: E731
    with torch.no_grad():
        base = loss_of()
        h = inner.register_forward_hook(lambda _m, inp, _o: inp[0])
        ident = loss_of()
        h.remove()
    print(f"base={base:.6f} identity={ident:.6f} delta={base-ident:+.6f}")
    return 0


def cmd_extend_passes(args) -> int:
    dev = args.device if torch.cuda.is_available() else "cpu"
    old, old_cfg, ck = load_ckpt_model(args.ckpt, dev, strict=False)
    R_old = int(old_cfg.inner_loops)
    if args.passes <= R_old:
        raise SystemExit(f"checkpoint already has R={R_old}")
    new_cfg = replace(old_cfg, inner_loops=args.passes)
    new = HNetV5ByteLM(new_cfg).to(dev)
    sd = {k: v for k, v in ck["model"].items() if not (k.endswith("gate") or k.endswith("loop_pos"))}
    missing, _ = new.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not (k.endswith("gate") or k.endswith("loop_pos"))]
    if missing:
        raise SystemExit(f"unexpected missing weights: {missing}")
    with torch.no_grad():
        new.inner.gate[:R_old].copy_(old.inner.gate[:R_old])
        new.inner.loop_pos[:R_old].copy_(old.inner.loop_pos[:R_old])
        new.inner.gate[R_old:].zero_()
    run_args = json.loads((Path(args.ckpt).parent / "config.json").read_text())["args"]
    ev = np.load(ROOT / "data/processed/v5cache" / f"fineweb_{int(run_args.get('fineweb_bytes', 0)) // 1_000_000}mb.eval.npy")
    x = torch.from_numpy(np.asarray(ev[:2048], dtype=np.int64)).unsqueeze(0).to(dev)
    with torch.no_grad():
        l_old = F.cross_entropy(old(x)[0][:, :-1].reshape(-1, 256).float(), x[:, 1:].reshape(-1)).item()
        l_new = F.cross_entropy(new(x)[0][:, :-1].reshape(-1, 256).float(), x[:, 1:].reshape(-1)).item()
    d = abs(l_new - l_old)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "noop_check.json").write_text(json.dumps({"source_ckpt": str(args.ckpt), "R_old": R_old, "R_new": args.passes, "abs_diff": d, "passed": d <= 1e-4}, indent=1) + "\n")
    if d > 1e-4:
        return 1
    torch.save({"model": new.state_dict(), "step": ck.get("step"), "args": ck.get("args"), "hcfg": asdict(new_cfg), "extended_from": str(args.ckpt), "R_before": R_old}, out)
    (out.parent / "config.json").write_text(json.dumps({"args": {**run_args, "inner_loops": args.passes, "random_passes": f"1,{args.passes}"}}, indent=1))
    print(f"Extended R={R_old}->{args.passes} -> {out} (diff={d:.3e})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Probes & diagnostics CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("abl")
    p.add_argument("ckpt")
    p.add_argument("--bytes", type=int, default=65536)
    p.add_argument("--block", type=int, default=2048)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=999_999)
    p.add_argument("--eval-npy", default=None)
    p.add_argument("--build-run-corpus", action="store_true")
    p.add_argument("--out", default=None)

    p = sub.add_parser("boundary-timing")
    p.add_argument("ckpt")
    p.add_argument("--stage", type=int, required=True)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--packed", action="store_true")
    p.add_argument("--n-windows", type=int, default=16)
    p.add_argument("--block", type=int, default=2048)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out", default=None)

    p = sub.add_parser("cot-pair")
    p.add_argument("ckpt")
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--depths", default="2,4,6,8")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=11)

    p = sub.add_parser("hierarchy")
    p.add_argument("ckpt")
    p.add_argument("--stage", type=int, required=True)
    p.add_argument("--n", type=int, default=800)
    p.add_argument("--device", default="cuda")
    p.add_argument("--legacy-router", action="store_true")
    p.add_argument("--out", default=None)

    p = sub.add_parser("next-head")
    p.add_argument("ckpt")
    p.add_argument("--batches", type=int, default=16)
    p.add_argument("--source", default="chunk", choices=["chunk", "embed"])
    p.add_argument("--align", default="next_byte", choices=["next_byte", "next_chunk"])
    p.add_argument("--train-npy", default=None)
    p.add_argument("--marginal-bytes", type=int, default=1 << 20)
    p.add_argument("--device", default="cuda")
    p.add_argument("--eval-npy", default=None)
    p.add_argument("--out", default=None)

    p = sub.add_parser("pass-norms")
    p.add_argument("ckpt")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--block", type=int, default=2048)
    p.add_argument("--seed", type=int, default=999_999)
    p.add_argument("--bytes", type=int, default=None)
    p.add_argument("--eval-npy", default=None)
    p.add_argument("--build-run-corpus", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)

    p = sub.add_parser("router-swap")
    p.add_argument("ckpt")
    p.add_argument("--stage", type=int, required=True)
    p.add_argument("--n", type=int, default=800)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)

    p = sub.add_parser("v13-diag")
    p.add_argument("--ckpt-awn", default="runs/v13-ov-d384-L1-R1-wnorm/ckpt_0015000.pt")
    p.add_argument("--ckpt-d", default="runs/v13-ov-d384-L1-R6-wnorm/ckpt_0015000.pt")
    p.add_argument("--ckpt-b", default="runs/v13-ov-d384-L6-R1/ckpt_0015000.pt")
    p.add_argument("--eval-npy", default="data/processed/v5cache/fineweb_11500mb.eval.npy")
    p.add_argument("--out-dir", default="runs/v13-step3/wp1")
    p.add_argument("--pass-curve-only", action="store_true")
    p.add_argument("--entity-only", action="store_true")
    p.add_argument("--entity-ckpts", nargs="+", default=None)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cuda")

    p = sub.add_parser("inner")
    p.add_argument("ckpt")
    p.add_argument("--block", type=int, default=4096)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--cache-dir", default=str(ROOT / "data/processed/v5cache"))
    p.add_argument("--device", default="cuda")

    p = sub.add_parser("extend-passes")
    p.add_argument("ckpt")
    p.add_argument("--passes", type=int, default=3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)

    args = ap.parse_args()
    return {
        "abl": cmd_abl, "boundary-timing": cmd_boundary_timing, "cot-pair": cmd_cot_pair, "hierarchy": cmd_hierarchy,
        "next-head": cmd_next_head, "pass-norms": cmd_pass_norms, "router-swap": cmd_router_swap,
        "v13-diag": cmd_v13_diag, "inner": cmd_inner, "extend-passes": cmd_extend_passes,
    }[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""A mastery curriculum over compositional depth, with gates that cannot be passed by guessing.

Idea (the user's): teach the easiest thing first, verify it works, and only advance when the
previous stage is genuinely learned. Two design decisions make it work rather than stall or lie.

**Order by compositional depth, not by mathematical topic.** Topic changes which rule applies;
our measurements show the binding variable is how many sequential applications are needed and
whether the operand is visible. Addition at depth 1 and multiplication at depth 1 are the same
task to this model.

**Gate on held-out seeds with a confidence interval and an invariance test.** "All tests
correct" on a small in-distribution probe is satisfiable by memorisation - at 524 MB of data
every prompt in the 90,000-point space has been seen ~19 times (docs/audit-scale.md B1). So the
gate draws from a seed range the training corpus never sees, needs n >= 800, and additionally
requires that the model agrees with itself on two presentations that are equal by construction.

Usage:
    .venv/bin/python experiments/train/curriculum.py --list
    .venv/bin/python experiments/train/curriculum.py --gate runs/<run>/ckpt_0001000.pt --stage 2
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
from synth_math import SynthMathGenerator  # noqa: E402

RULE_NAMES = [n for n, _ in SynthMathGenerator.RULES]

# The split is a frozen random 80/20 assignment, not a numeric residue. See
# SynthMathGenerator._seed for why both earlier splits failed: contiguous (000-799 / 800-999)
# removed the hundreds digit 8-9 from training, and seed % 5 is a partition of the *units*
# digit (s % 5 == 0 means the units digit is 0 or 5), which removed 0 and 5 instead. A residue
# split is always a split on a digit; a fixed-seed sample is uniform in every digit.
TRAIN_PARTITION = "train"
GATE_PARTITION = "gate"
gen_mod = SynthMathGenerator()
gate_gen = SynthMathGenerator(seed_split=GATE_PARTITION)


@dataclass(frozen=True)
class Stage:
    """One rung. `depths` is the set of k values trained; `form` is what the model must emit."""

    idx: int
    name: str
    depths: tuple[int, ...]
    form: str            # "direct" | "chain"
    note: str = ""

    def gate_depths(self) -> tuple[int, ...]:
        return self.depths


STAGES: tuple[Stage, ...] = (
    Stage(0, "one-step-direct", (1,), "direct",
          "read the operands and apply one rule. Out of distribution in the old corpus, which "
          "sampled k in [2,10] - this is the control everything else rests on"),
    Stage(1, "two-step-chain", (2,), "chain",
          "execute two steps with the intermediate written in bytes"),
    Stage(2, "two-step-direct", (2,), "direct",
          "compose two steps inside one forward pass"),
    Stage(3, "three-four-direct", (3, 4), "direct", "composition scales"),
    Stage(4, "six-eight-direct", (6, 8), "direct", "long composition"),
)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval - correct at small n and near 0/1, unlike the normal approximation."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - s) / d, (c + s) / d)


# --------------------------------------------------------------------- data for a stage
class CurriculumGen:
    """Documents for one stage, at a fixed depth and form, from a chosen seed range."""

    def __init__(self, stage: Stage, partition: str = TRAIN_PARTITION, seed: int = 0):
        self.stage = stage
        self.gen = SynthMathGenerator(seed_split=partition)
        self.rng = random.Random(seed)

    def doc(self) -> str:
        k = self.rng.choice(self.stage.depths)
        name = self.rng.choice(RULE_NAMES)
        x = self.gen._seed(self.rng)
        parts = [x]
        for _ in range(k):
            x = self.gen._apply(name, x, self.gen.mod)
            parts.append(x)
        prefix = f"series {name} seed {parts[0]:03d} n {k:02d}"
        if self.stage.form == "direct":
            return prefix + f" ⇛ {parts[-1]}\n"
        return prefix + " ⇝ " + "→".join(str(v) for v in parts) + "\n"

    def sample_bytes(self, n_bytes: int):
        import numpy as np
        chunks, total = [], 0
        while total < n_bytes:
            d = self.doc().encode("utf-8")
            chunks.append(d)
            total += len(d)
        return np.frombuffer(b"".join(chunks)[:n_bytes], dtype=np.uint8)


class CurriculumSource:
    """The stage's own data plus rehearsal from every earlier stage.

    Rehearsal is not optional: a later stage erases an earlier one otherwise, and the point of
    the ladder is that the rungs stay climbed. `rehearsal` is the fraction of documents drawn
    from earlier stages (uniformly among them).
    """

    def __init__(self, stage_idx: int, rehearsal: float = 0.15, seed: int = 0):
        self.stage = STAGES[stage_idx]
        self.rehearsal = rehearsal
        self.own = CurriculumGen(self.stage, TRAIN_PARTITION, seed=seed)
        self.earlier = [CurriculumGen(s, TRAIN_PARTITION, seed=seed + 1 + s.idx)
                        for s in STAGES[:stage_idx]]
        # Interface parity with MixedCorpus so the trainer needs no special-casing.
        self.eval_buf = None
        self.eval_bufs: dict = {}
        self.weights = {"curriculum": 1.0}
        # A small non-empty probe corpus, so the trainer's prose/entity probe paths do not see
        # an empty byte string. These are stage documents, not prose - the ladder does not
        # measure prose bpb and must not be read as if it did.
        self.probe_docs = [b"".join(self.own.doc().encode() for _ in range(120))
                           for _ in range(8)]

    def doc(self) -> str:
        if self.earlier and self.own.rng.random() < self.rehearsal:
            return self.earlier[self.own.rng.randrange(len(self.earlier))].doc()
        return self.own.doc()

    def sample_bytes(self, n_bytes: int):
        import numpy as np
        chunks, total = [], 0
        while total < n_bytes:
            d = self.doc().encode("utf-8")
            chunks.append(d)
            total += len(d)
        return np.frombuffer(b"".join(chunks)[:n_bytes], dtype=np.uint8)

    def get_batch(self, batch_size, block_size, rng, device="cuda"):
        """Same contract as MixedCorpus.get_batch: fresh documents, windows sliced out of them."""
        import numpy as np
        import torch
        # Independent windows. The old form requested `block_size + 1 + batch_size * 64`
        # bytes and then cut `batch_size` windows of `block_size` out of that one buffer, so
        # every start landed inside the first `64 * batch_size` bytes and the whole batch was
        # the same ~2.3 KB of text shifted by a few dozen bytes. Measured: 9,220 distinct bytes
        # per step against the 32,768 the log printed, and a batch with one example's diversity.
        stride = block_size + 1 + 64
        buf = self.sample_bytes(batch_size * stride)
        starts = [i * stride + rng.randrange(64) for i in range(batch_size)]
        x = np.stack([buf[s:s + block_size] for s in starts])
        y = np.stack([buf[s + 1:s + 1 + block_size] for s in starts])
        return (torch.from_numpy(x.copy()).long().to(device),
                torch.from_numpy(y.copy()).long().to(device))


# --------------------------------------------------------------------- the gate
@torch.no_grad()
def _generate(model, prompt: bytes, n_new: int, device: str) -> str:
    ids = torch.tensor([list(prompt)], dtype=torch.long, device=device)
    out = []
    for _ in range(n_new):
        logits, _ = model(ids)
        tok = int(logits[0, -1].argmax())
        out.append(tok)
        ids = torch.cat([ids, torch.tensor([[tok]], dtype=torch.long, device=device)], dim=1)
        if chr(tok) == "\n":
            break
    return bytes(out).decode("utf-8", "ignore")


def _parse_last_number(txt: str) -> int | None:
    nums = re.findall(r"\d{1,4}", txt)
    return int(nums[-1]) if nums else None


def gate(model, stage: Stage, n: int = 800, device: str = "cuda", seed: int = 1234) -> dict:
    """Exact-match accuracy on held-out seeds, plus the invariance check.

    Invariance: two prompts that are equal by construction must get the same answer, at the
    same depth and in the same form as the stage trains.
        series x+7  seed S        n k  ->  S + k*7
        series x+13 seed S-6k     n k  ->  S + k*7
    A model that computes agrees; a model keying on surface form does not. It costs one extra
    decode per problem and is the check a memorising model cannot pass.
    """
    model.eval()
    rng = random.Random(seed)
    ok = 0
    inv_ok = 0
    inv_n = 0
    per_depth: dict[int, list[int]] = {}
    raw_samples: list[tuple[str, str, int | None, int]] = []

    for _ in range(n):
        k = rng.choice(stage.gate_depths())
        name = rng.choice(RULE_NAMES)
        x = gate_gen._seed(rng)          # held-out partition
        parts = [x]
        for _ in range(k):
            x = gen_mod._apply(name, x, gen_mod.mod)
            parts.append(x)
        want = parts[-1]
        prefix = f"series {name} seed {parts[0]:03d} n {k:02d}"
        if stage.form == "direct":
            got_txt = _generate(model, (prefix + " ⇛ ").encode(), 6, device)
        else:
            got_txt = _generate(model, (prefix + " ⇝ ").encode(), (k + 1) * 6 + 8, device)
        got = _parse_last_number(got_txt)
        hit = int(got == want)
        ok += hit
        per_depth.setdefault(k, []).append(hit)
        if len(raw_samples) < 5:
            raw_samples.append((prefix, got_txt, got, want))

        # Invariance, on additive rules only. Both prompts are the SAME depth and the SAME
        # form as the stage trains, and are equal by construction:
        #
        #     x+a applied k times to S          = S + k*a
        #     x+b applied k times to S + k*(a-b) = S + k*a
        #
        # The earlier version compared `x+a n k` against `x+(a*k) n 01`. That is equal by
        # construction too, but at stage 0 it asks for a depth-3 chain when only depth 1 was
        # ever trained, so it read 0% for a structural reason and would have blocked any
        # stage-0 pass no matter how good the accuracy was.
        if name.startswith("x+"):
            a = int(name[2:])
            b = 13 if a == 7 else 7
            x2 = (parts[0] + k * (a - b)) % gen_mod.mod
            comp = f"series x+{b} seed {x2:03d} n {k:02d}"
            # NOTE the leading space: the corpus writes "... n 02 ⇛ ". Dropping it produces
            # "n 02⇛ ", a prompt the model has never seen, and the invariance reading then
            # measures robustness to a malformed prompt instead of agreement on the task.
            op = " ⇛ " if stage.form == "direct" else " ⇝ "
            prompt2 = comp + op
            assert prompt2 == f"{comp} ⇛ " or prompt2 == f"{comp} ⇝ ", prompt2
            got2_txt = _generate(model, prompt2.encode(), (k + 1) * 6 + 8, device)
            got2 = _parse_last_number(got2_txt)
            inv_n += 1
            inv_ok += int(got2 == want)

    lo, hi = wilson(ok, n)
    inv_lo, inv_hi = wilson(inv_ok, inv_n) if inv_n else (0.0, 0.0)
    return {
        "stage": stage.idx,
        "name": stage.name,
        "depths": list(stage.depths),
        "form": stage.form,
        "n": n,
        "correct": ok,
        "accuracy": ok / n,
        "wilson_lo": lo,
        "wilson_hi": hi,
        "invariance_n": inv_n,
        "invariance_accuracy": (inv_ok / inv_n) if inv_n else None,
        "invariance_wilson": [inv_lo, inv_hi] if inv_n else None,
        "per_depth": {str(k): {"n": len(v), "correct": sum(v)} for k, v in sorted(per_depth.items())},
        "raw_samples": raw_samples,
    }


def passed(result: dict, min_acc: float = 0.99, min_lo: float = 0.97,
           min_inv: float | None = 0.95) -> tuple[bool, str]:
    """Pre-registered gate. Both the point estimate and the interval's lower bound must clear."""
    if result["accuracy"] < min_acc:
        return False, f"accuracy {result['accuracy']:.3f} < {min_acc}"
    if result["wilson_lo"] < min_lo:
        return False, f"wilson lower bound {result['wilson_lo']:.3f} < {min_lo}"
    if min_inv is not None and result["invariance_accuracy"] is not None:
        if result["invariance_accuracy"] < min_inv:
            return False, f"invariance {result['invariance_accuracy']:.3f} < {min_inv}"
    return True, "passed"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--gate", metavar="CKPT")
    ap.add_argument("--stage", type=int, default=None)
    ap.add_argument("--all-stages", action="store_true")
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None, help="write the result JSON here")
    args = ap.parse_args()

    if args.list:
        for s in STAGES:
            print(f"{s.idx}  {s.name:18} depths={s.depths} form={s.form}  {s.note}")
        return 0

    if not args.gate:
        ap.error("--gate CKPT is required unless --list")
    from hnet_v5 import HNetV5ByteLM  # noqa: E402
    from probe_cot_pair import build_cfg  # noqa: E402

    ck = torch.load(args.gate, map_location="cpu", weights_only=False)
    model = HNetV5ByteLM(build_cfg(ck)).to(args.device)
    model.load_state_dict(ck["model"], strict=False)
    print(f"checkpoint {args.gate} step {ck.get('step')}")

    stages = STAGES if args.all_stages else (STAGES[args.stage],)
    results = []
    for st in stages:
        r = gate(model, st, n=args.n, device=args.device)
        ok, why = passed(r)
        results.append({**r, "passed": ok, "reason": why})
        inv = r["invariance_accuracy"]
        inv_s = "n/a" if inv is None else f"{inv:.1%}"
        print(f"\nstage {st.idx} {st.name}: {r['correct']}/{r['n']} = {r['accuracy']:.1%} "
              f"(95% CI {r['wilson_lo']:.1%}-{r['wilson_hi']:.1%})  "
              f"invariance {inv_s}  -> {why}")
        for d, v in r["per_depth"].items():
            print(f"    depth {d}: {v['correct']}/{v['n']}")
        for prefix, got_txt, got, want in r["raw_samples"][:3]:
            print(f"    raw: {prefix!r} -> {got_txt!r} (got {got}, want {want})")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
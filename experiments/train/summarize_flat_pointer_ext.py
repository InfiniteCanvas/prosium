#!/usr/bin/env python3
"""Summarise the extended flat-pointer runs against the thresholds the review fixed in advance.

Reads runs/flat-pointer-ext/seed-*/ (200k-step runs) and start-at-end-s1337/ and evaluates each
pre-registered criterion of review 4, T9 item 1. The thresholds are in THRESHOLDS below and were
written before any extended run existed; do not edit them after reading a result.

    uv run python experiments/train/summarize_flat_pointer_ext.py [--root runs/flat-pointer-ext]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

THRESHOLDS = {
    "necessary": "at 200k, acc(k, R=k) < 0.50 for k = 2,3,4 AND acc(k, R=k+1) >= 0.85, in >= 4 of 5 seeds",
    "compiled": "acc(4, R=4) >= 0.85 in >= 3 of 5 seeds; then report acc(4, R=3) (>= 0.85 => depth is log k)",
    "offset": "start_at_end arm: acc(1, R=1) >= 0.95 confirms the layout explanation; < 0.50 kills it",
    "taxonomy": ">= 80% of errors at R >= k+1 on revisit documents explains the ceiling",
    "echo": "R=1 fraction of predictions equal to s, per k; >= 0.8 for k >= 2 confirms the echo reading",
}


def load_log(d: Path):
    j = json.loads((d / "log.json").read_text())
    return (j["evals"], j.get("meta", {})) if isinstance(j, dict) else (j, {})


def cell(fe, k, R):
    return fe["cells"][f"k{k}_R{R}"]["acc"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/flat-pointer-ext")
    args = ap.parse_args()
    root = Path(args.root)
    seeds = sorted(p for p in root.glob("seed-*") if (p / "final_eval.json").exists())
    out: dict = {"thresholds": THRESHOLDS, "seeds": {}}
    print(f"{len(seeds)} finished seeds: {[p.name for p in seeds]}\n")

    necessary, compiled, comp_r3 = 0, 0, []
    for d in seeds:
        fe = json.loads((d / "final_eval.json").read_text())
        evals, meta = load_log(d)
        one_short = {k: cell(fe, k, k) for k in (2, 3, 4)}
        solved = {k: cell(fe, k, k + 1) for k in (2, 3, 4)}
        is_nec = all(one_short[k] < 0.5 for k in (2, 3, 4)) and all(solved[k] >= 0.85 for k in (2, 3, 4))
        is_comp = cell(fe, 4, 4) >= 0.85
        necessary += is_nec
        compiled += is_comp
        comp_r3.append(cell(fe, 4, 3))
        tax = fe["taxonomy_at_R_eq_k_plus_1"]
        echo = {k: v["frac"] for k, v in fe["r1_echo"].items()}
        # one-short accuracy acc(k, R=k), every logged step: the 40k run's readings at steps
        # 4k..40k are what "does the curve keep moving" is judged on.
        traj = {str(e["step"]): {f"k{k}R{k}": e["eval"].get(str(k), {}).get("per_k", {}).get(str(k))
                                 for k in (1, 2, 3, 4)} for e in evals}
        out["seeds"][d.name] = {
            "acc_R_eq_k": one_short, "acc_R_eq_k_plus_1": solved, "necessary": is_nec,
            "acc_4_R4_ge_085": is_comp, "acc_4_R3": cell(fe, 4, 3),
            "frac_errors_on_revisit": {k: t["frac_errors_on_revisit"] for k, t in tax.items()},
            "r1_echo_frac": echo,
            # the original 40k log predates gate logging; a run without gates reports None
            "final_gates": evals[-1].get("gates"), "elapsed_s": meta.get("elapsed_s"),
            "one_short_trajectory": traj}
        print(f"{d.name}: R=k  k2 {one_short[2]:.2f} k3 {one_short[3]:.2f} k4 {one_short[4]:.2f} | "
              f"R=k+1  k2 {solved[2]:.2f} k3 {solved[3]:.2f} k4 {solved[4]:.2f} | acc(4,R=3) {cell(fe, 4, 3):.2f}")
        print(f"   echo@R1 {', '.join(f'{k}:{v:.2f}' for k, v in echo.items())}; "
              f"revisit share of errors {', '.join(f'{k}:{v:.0%}' if v is not None else f'{k}:-' for k, v in out['seeds'][d.name]['frac_errors_on_revisit'].items())}")
        if evals[-1].get("gates") is not None:
            print(f"   gates {[round(g, 3) for g in evals[-1]['gates']]}")
        # review 4, step 3: when the revisit share is below 80% it does not explain the ceiling,
        # so print what the errors ARE - a start-letter histogram and the intermediate nodes.
        for key, t in tax.items():
            fr = t.get("frac_errors_on_revisit")
            if fr is None or fr >= 0.8:
                continue
            by_s = t.get("errors_by_start_letter") or {}
            by_m = t.get("errors_by_intermediate_node") or {}
            tot_s = sum(by_s.values()) or 1
            tot_m = sum(by_m.values()) or 1
            top_s = sorted(by_s.items(), key=lambda kv: -kv[1])[:4]
            top_m = sorted(by_m.items(), key=lambda kv: -kv[1])[:4]
            print(f"   {key}: revisit {fr:.0%} (<80%%) -> errors by start letter "
                  f"{[(a, f'{b / tot_s:.0%}') for a, b in top_s]}; by intermediate node "
                  f"{[(a, f'{b / tot_m:.0%}') for a, b in top_m]}")

    n = len(seeds)
    verdict = {
        "n_seeds": n,
        "passes_stay_necessary": f"{necessary}/{n} seeds (need >= 4 of 5)",
        "passes_compiled_into_fewer": f"{compiled}/{n} seeds with acc(4,R=4) >= 0.85 (need >= 3 of 5)",
        "acc_4_R3_per_seed": comp_r3,
    }
    out["verdict"] = verdict
    print("\nVERDICT")
    for k, v in verdict.items():
        print(f"  {k}: {v}")

    sae = root / "start-at-end-s1337" / "final_eval.json"
    if sae.exists():
        fe = json.loads(sae.read_text())
        a = cell(fe, 1, 1)
        out["start_at_end"] = {"acc_k1_R1": a, "echo": fe["r1_echo"],
                               "reading": "confirms layout" if a >= 0.95 else "kills layout" if a < 0.5 else "in between"}
        print(f"  start_at_end acc(1, R=1) = {a:.3f} -> {out['start_at_end']['reading']}")
    (root / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"\nwrote {root}/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

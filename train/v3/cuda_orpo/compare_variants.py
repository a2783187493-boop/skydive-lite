#!/usr/bin/env python3
"""Paired comparison of exact-match eval JSONs (CUDA `cuda_eval_exact.py` or MLX `eval_analyze_v2.py`).
Both formats hold results[i].exact lists; train_probe dict (CUDA) or probe from ORPO log is separate.
"""
import argparse
import json
import math
import random
from pathlib import Path


def exact_list(obj, key):
    d = obj[key]
    if isinstance(d, dict) and "results" in d:
        rs = d["results"]
    elif isinstance(d, list):
        rs = d
    else:
        raise SystemExit(f"no results in {key}")
    rs = sorted(rs, key=lambda z: z.get("i", 0))
    return [int(bool(r["exact"])) for r in rs]


def mcnemar(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    # exact two-sided binomial test p=0.5
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) * 2 / (2 ** n)
    return min(1.0, p)


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h) * 100, 2), round(min(1.0, c + h) * 100, 2)]


def paired(base, var, reps=10000, seed=42):
    n = len(base)
    assert len(var) == n
    b = sum(base)
    v = sum(var)
    wins = sum(1 for x, y in zip(base, var) if y and not x)
    losses = sum(1 for x, y in zip(base, var) if x and not y)
    diffs = [y - x for x, y in zip(base, var)]
    rng = random.Random(seed)
    boots = []
    for _ in range(reps):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        boots.append(s / n * 100)
    boots.sort()
    ci = [round(boots[int(0.025 * reps)], 2), round(boots[int(0.975 * reps) - 1], 2)]
    return {
        "n": n, "base_exact": b, "var_exact": v,
        "base_pct": round(100 * b / n, 2), "var_pct": round(100 * v / n, 2),
        "delta_pp": round(100 * (v - b) / n, 2),
        "wins": wins, "losses": losses, "mcnemar_p": round(mcnemar(wins, losses), 4),
        "delta_bootstrap_95ci": ci,
        "base_wilson95": wilson(b, n), "var_wilson95": wilson(v, n),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-valid", required=True)
    ap.add_argument("--base-test", required=True)
    ap.add_argument("--var-valid", required=True)
    ap.add_argument("--var-test", required=True)
    ap.add_argument("--label", default="variant")
    ap.add_argument("--base-probe", default=None, help="CUDA base eval JSON for train_probe")
    ap.add_argument("--var-probe", default=None, help="CUDA variant eval JSON for train_probe")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    bv = json.loads(Path(a.base_valid).read_text())
    bt = json.loads(Path(a.base_test).read_text())
    vv = json.loads(Path(a.var_valid).read_text())
    vt = json.loads(Path(a.var_test).read_text())
    out = {"label": a.label, "valid_legacy": paired(exact_list(bv, "valid_legacy"), exact_list(vv, "valid_legacy")),
           "test_legacy": paired(exact_list(bt, "test_legacy"), exact_list(vt, "test_legacy"))}
    if a.base_probe and a.var_probe:
        bp = json.loads(Path(a.base_probe).read_text())["train_probe"]
        vp = json.loads(Path(a.var_probe).read_text())["train_probe"]
        out["train_probe"] = {"n": vp["n"], "base_correct": bp["correct"], "var_correct": vp["correct"],
                              "base_acc": bp["acc"], "var_acc": vp["acc"],
                              "delta_pp": round(100 * (vp["acc"] - bp["acc"]), 1),
                              "base_loss": bp["loss"], "var_loss": vp["loss"],
                              "base_margin": bp["margin_mean"], "var_margin": vp["margin_mean"]}
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
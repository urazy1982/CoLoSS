#!/usr/bin/env python3
"""Robustness of the synthetic screening study to its oracle assumptions (CPU; added in review round 1).

The original oracle (synthetic_screen.py, unchanged) has one exact planted set, a fixed list of collapse
inhibitors and independent noise. Here the same six strategies, the same mandatory base/singleton prefix
and the same scoring are run against oracles that relax one assumption at a time:

  collapse_ratio      share of collapse-inducing adapters: 0.02, 0.05, 0.12 (original), 0.25
  noise               false-positive / false-negative rate per composition: (0, 0), (0.001, 0.03),
                      (0.01, 0.03) (original noisy arm), (0.05, 0.10)
  antidotes           number of antidote adapters per planted set: 0, 1 (original antidote regime), 2, 3
  dilution            heterogeneous effect: a planted superset with j extra adapters is POSITIVE with
                      probability q**j (q = 1, 0.9, 0.7, 0.5), otherwise NEGATIVE; the planted set itself
                      is always POSITIVE
  correlated_noise    correlated false positives: 5% of adapters are 'noisy', and any composition that
                      contains one is a false positive with probability 0.2 (else 0.01); fn 0.03
  size_collapse       endogenous collapse: a composition of size k is INCONCLUSIVE with probability
                      1-(1-c)**k, c = 0.01, 0.03, 0.05, instead of through designated inhibitors

Draws are deterministic per (library, composition), as in the original study, so asking twice returns the
same answer. Every setting uses n = 100 adapters, 30 libraries and extra budgets of 64, 256 and 768 queries
after the 101 mandatory queries. These are statements about strategies under stated oracle assumptions,
not about real adapters.

Usage: python3 -I analysis/src/sim_robustness.py --out analysis/results/sim_robustness
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic_screen as SS  # noqa: E402

POS, NEG, UNKNOWN = SS.POS, SS.NEG, SS.UNKNOWN


def _u(seed, s, tag):
    h = hashlib.blake2b(f"{seed}/{tag}/{s}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") / 2 ** 64


class RobustScenario:
    def __init__(self, n, seed, family, level):
        rng = random.Random(seed)
        self.n, self.library_seed, self.regime = n, seed, f"{family}={level}"
        self.complexes = (SS.asmask(rng.sample(range(n), 2)),)
        c = self.complexes[0]
        outside = [i for i in range(n) if not c >> i & 1]
        self.antidotes, self.collapsers, self.noisy = 0, 0, 0
        self.fp, self.fn, self.q, self.c_size = 0.0, 0.0, 1.0, 0.0
        if family == "collapse_ratio":
            for i in rng.sample(outside, max(1, round(level * n))):
                self.collapsers |= 1 << i
        elif family == "noise":
            self.fp, self.fn = level
        elif family == "antidotes":
            for i in rng.sample(outside, level):
                self.antidotes |= 1 << i
        elif family == "dilution":
            self.q = level
        elif family == "correlated_noise":
            for i in rng.sample(range(n), max(1, round(0.05 * n))):
                self.noisy |= 1 << i
            self.fp, self.fn = 0.01, 0.03
        elif family == "size_collapse":
            self.c_size = level
        else:
            raise ValueError(family)

    def latent(self, s):
        c = self.complexes[0]
        return (s & c) == c and not (s & self.antidotes)

    def observe(self, s):
        k = s.bit_count()
        if s & self.collapsers:
            return UNKNOWN
        if self.c_size and _u(self.library_seed, s, "collapse") < 1 - (1 - self.c_size) ** k:
            return UNKNOWN
        truth = self.latent(s)
        if truth and self.q < 1:
            extra = k - self.complexes[0].bit_count()
            if _u(self.library_seed, s, "dilution") >= self.q ** extra:
                truth = False                       # the effect has faded in this superset
                return NEG
        r = _u(self.library_seed, s, "noise")
        if truth:
            return NEG if r < self.fn else POS
        fp = 0.2 if (s & self.noisy) else self.fp
        return POS if r < fp else NEG


_CA_CACHE = {}


def covering_design(n, k, seed, candidates=400):
    """Greedy strength-2 covering design over n adapters with blocks of k: every pair of adapters lies in
    at least one block. Built once per library (seeded) and reused for every budget."""
    key = (n, k, seed)
    if key in _CA_CACHE:
        return _CA_CACHE[key]
    rng = random.Random(f"ca/{seed}")
    cov = [[False] * n for _ in range(n)]
    left = n * (n - 1) // 2
    rows = []
    while left:
        best, gain = None, -1
        for _ in range(candidates):
            cand = rng.sample(range(n), k)
            g = sum(not cov[i][j] for x, i in enumerate(cand) for j in cand[x + 1:])
            if g > gain:
                best, gain = cand, g
        if gain <= 0:   # force progress on a remaining pair
            i, j = next((i, j) for i in range(n) for j in range(i + 1, n) if not cov[i][j])
            best = [i, j] + rng.sample([x for x in range(n) if x not in (i, j)], k - 2)
        for x, i in enumerate(best):
            for j in best[x + 1:]:
                if not cov[i][j]:
                    cov[i][j] = cov[j][i] = True
                    left -= 1
        rows.append(SS.asmask(best))
    _CA_CACHE[key] = rows
    return rows


def covering_array(o, rng, k=15):
    """Strength-2 covering design (added for Reviewer 4): test the blocks of a greedy covering design in
    which every pair of adapters is active together in at least one tested composition of k adapters (the
    'both present' interactions of a binary covering array); shrink every POSITIVE block with the same
    routine as adaptive group testing; once all blocks are tested, spend the rest like random_small."""
    for mask in covering_design(o.n, k, o.scenario.library_seed):
        if o.query(mask) == POS:
            SS._shrink(o, mask, rng)
    SS.random_small(o, rng)


METHODS = dict(SS.METHODS, covering_array=covering_array)

# Measured GPU cost per composition (Section 5.4): about 44-50 s for the base model and 159-164 s with six
# active adapters on 300 prompts, i.e. roughly t(k) = 47 + 19 k seconds for k active adapters on an RTX 5090.
COST_T0, COST_PER_ADAPTER = 47.0, 19.0


FAMILIES = {"collapse_ratio": (0.02, 0.05, 0.12, 0.25),
            "noise": ((0.0, 0.0), (0.001, 0.03), (0.01, 0.03), (0.05, 0.10)),
            "antidotes": (0, 1, 2, 3),
            "dilution": (1.0, 0.9, 0.7, 0.5),
            "correlated_noise": ("5% noisy adapters",),
            "size_collapse": (0.01, 0.03, 0.05)}


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def run(out, n=100, libraries=30, extras=(64, 256, 768)):
    rows = []
    for fi, (family, levels) in enumerate(FAMILIES.items()):
        for li, level in enumerate(levels):
            for rep in range(libraries):
                seed = 20261127 + fi * 1_000_000 + li * 10_000 + rep
                sc = RobustScenario(n, seed, family, level if family != "correlated_noise" else None)
                for extra in extras:
                    budget = n + 1 + extra
                    for mi, (method, fn) in enumerate(METHODS.items()):
                        o = SS.BudgetOracle(sc, budget)
                        rng = random.Random(seed * 77 + budget * 97 + mi * 17)
                        try:
                            fn(o, rng)
                        except StopIteration:
                            pass
                        ev = dict(o.log)
                        pos = [m for m, y in ev.items() if y == POS]
                        tp = [m for m in pos if sc.latent(m)]
                        rows.append({"family": family, "level": str(level), "library": rep, "budget_extra": extra,
                                     "method": method, "queries": len(o.log),
                                     "adapters_loaded": sum(m.bit_count() for m, _ in o.log),
                                     "gpu_hours_linear_model": round(sum(COST_T0 + COST_PER_ADAPTER * m.bit_count() for m, _ in o.log) / 3600, 3),
                                     "exact_hit": int(ev.get(sc.complexes[0]) == POS),
                                     "true_witness": int(bool(tp)), "positives": len(pos), "true_positives": len(tp),
                                     "inconclusive_fraction": sum(y == UNKNOWN for y in ev.values()) / len(o.log)})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = []
    keys = sorted({(r["family"], r["level"], r["budget_extra"], r["method"]) for r in rows},
                  key=lambda k: (list(FAMILIES).index(k[0]), k[1], k[2], k[3]))
    for fam, lev, ex, me in keys:
        g = [r for r in rows if (r["family"], r["level"], r["budget_extra"], r["method"]) == (fam, lev, ex, me)]
        hits = sum(r["exact_hit"] for r in g)
        npos = sum(r["positives"] for r in g)
        ntp = sum(r["true_positives"] for r in g)
        lo, hi = wilson(hits, len(g))
        summary.append({"family": fam, "level": lev, "budget_extra": ex, "method": me, "libraries": len(g),
                        "exact_recall": round(hits / len(g), 3), "recall_wilson95": f"{lo:.2f}-{hi:.2f}",
                        "true_witness_rate": round(sum(r["true_witness"] for r in g) / len(g), 3),
                        "precision_of_positives": round(ntp / npos, 3) if npos else "",
                        "mean_inconclusive_fraction": round(sum(r["inconclusive_fraction"] for r in g) / len(g), 3),
                        "mean_queries": round(sum(r["queries"] for r in g) / len(g), 1),
                        "mean_gpu_hours_linear_model": round(sum(r["gpu_hours_linear_model"] for r in g) / len(g), 2)})
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    (out / "meta.json").write_text(json.dumps({"n": n, "libraries_per_cell": libraries, "extras": list(extras),
                                               "families": {k: [str(v) for v in vs] for k, vs in FAMILIES.items()},
                                               "methods": list(METHODS), "runs": len(rows),
                                               "cost_model_seconds": f"{COST_T0} + {COST_PER_ADAPTER} * active adapters",
                                               "note": "synthetic oracle robustness; not evidence about real adapters"}, indent=2) + "\n")
    return rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="analysis/results/sim_robustness")
    a = ap.parse_args()
    rows, summary = run(a.out)
    print("runs", len(rows), "summary rows", len(summary), "->", a.out)


if __name__ == "__main__":
    main()

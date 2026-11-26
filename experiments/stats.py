"""Paired comparisons between detectors on the same test seeds.

For each (scenario, metric, a - b): mean difference, percentile-bootstrap 95% interval over seeds, two-sided paired
t-test p-value, Holm-adjusted p-value over the whole family of tests, and a TOST equivalence test with margin
+/-EPS (equivalent if both one-sided paired t-tests reject at 0.05). Writes <out>/stats.json.
Usage: python3 experiments/stats.py [--quick]
"""
import sys, os, json, argparse
import numpy as np
import pandas as pd
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from experiments.simulate_all import out_dir

EPS = 0.02
COMPARISONS = [("hybrid", "fog", ("f1", "macro_f1", "roc_auc", "pr_auc")),
               ("cloud", "fog", ("f1", "macro_f1", "roc_auc", "pr_auc")),
               ("cloud_mlp", "cloud", ("f1", "roc_auc")),
               ("fog", "fog_net", ("f1",)),
               ("fog", "rules", ("f1",)),
               ("fog", "edge", ("f1",))]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj


def compare(ps, sc, a, b, metric, rng):
    x = ps[(ps.scenario == sc) & (ps.tier == a)].set_index("seed")[metric]
    y = ps[(ps.scenario == sc) & (ps.tier == b)].set_index("seed")[metric]
    d = (x - y).dropna().values; n = len(d)
    bs = rng.choice(d, (4000, n)).mean(1)
    p = float(stats.ttest_1samp(d, 0.0).pvalue) if n > 1 and d.std() > 0 else 1.0
    se = d.std(ddof=1) / np.sqrt(n) if n > 1 else np.inf
    if se == 0: se = 1e-12
    p_lo = 1 - stats.t.cdf((d.mean() + EPS) / se, n - 1)     # H0: diff <= -EPS
    p_hi = stats.t.cdf((d.mean() - EPS) / se, n - 1)         # H0: diff >= +EPS
    return dict(scenario=sc, a=a, b=b, metric=metric, n=n, diff=round(float(d.mean()), 4),
                ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                p=p, p_tost=float(max(p_lo, p_hi)))


def main(quick=False):
    out = out_dir(quick); ps = pd.read_csv(os.path.join(out, "per_seed.csv"))
    rng = np.random.default_rng(7)
    rows = [compare(ps, sc, a, b, m, rng) for sc in sorted(ps.scenario.unique()) for a, b, ms in COMPARISONS for m in ms]
    adj = holm([r["p"] for r in rows]); adj_t = holm([r["p_tost"] for r in rows])
    for r, h, ht in zip(rows, adj, adj_t):
        r["p_holm"] = float(h); r["p_tost_holm"] = float(ht)
        r["equivalent"] = bool(ht < 0.05); r["different"] = bool(h < 0.05)
    json.dump(dict(eps=EPS, family_size=len(rows), rows=rows), open(os.path.join(out, "stats.json"), "w"), indent=1)
    for r in rows:
        if r["metric"] == "f1":
            print(f"{r['scenario']:9s} {r['a']:>9s}-{r['b']:<8s} {r['diff']:+.3f} {r['ci']} p_holm={r['p_holm']:.3g} "
                  f"equiv={r['equivalent']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)

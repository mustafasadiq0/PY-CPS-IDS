"""Fit IDS tiers on training seeds, set thresholds on the validation seeds, evaluate on held-out test seeds.

Outputs <out>/results.json and <out>/*.csv (out = results/ or results_quick/). Every number in the paper comes from
these files. Usage: python3 experiments/evaluate.py [--quick]
"""
import sys, os, json, argparse, warnings, gc
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pycps_ids import ids as I
from pycps_ids.features import W
from experiments.simulate_all import TRAIN, VAL, TEST, NOATTACK, QUICK_TEST, key, out_dir
warnings.filterwarnings("ignore")
TIERS = ["rules", "edge", "fog", "cloud", "hybrid"]
ABL = ["fog_net", "fog_phy", "hybrid_noctx", "hybrid_noedge", "cloud_mlp"]
ATTACKS = ["dos", "spoof", "replay", "fdi"]
BATCHES = [0, 5, 30]
RNG = np.random.default_rng(20261126)


def load(cache, sc, net, noise, seeds, minutes, tag=""):
    dfs, metas = [], {}
    for s in seeds:
        k = key(sc, net, noise, s, minutes, tag); p = os.path.join(cache, k + ".parquet")
        if not os.path.exists(p): raise FileNotFoundError(p)
        dfs.append(pd.read_parquet(p))
        m = json.load(open(os.path.join(cache, k + ".json")))
        m["link_mean"] = {int(a): b for a, b in m["link_mean"].items()}; m["bh_mean"] = {int(a): b for a, b in m["bh_mean"].items()}
        metas[s] = m
    return pd.concat(dfs, ignore_index=True), metas


def boot_ci(x, B=4000):
    """percentile bootstrap over seeds; stays inside the metric's range."""
    x = np.asarray([v for v in x if not np.isnan(v)])
    if len(x) < 2: return [float(np.mean(x)) if len(x) else np.nan] * 2
    bs = RNG.choice(x, (B, len(x))).mean(1)
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def fit_all(train, val, kinds):
    """edge model on all training seeds; the hybrid is trained on CROSS-FITTED edge scores (edge models fit on the
    other half of the training seeds), so its training inputs match what it will see at test time."""
    tiers = {"edge": I.fit_tier("edge", train, val)}
    seeds = sorted(train.seed.unique()); half = [seeds[: len(seeds) // 2], seeds[len(seeds) // 2:]]
    parts = []
    for a, b in ((0, 1), (1, 0)):
        m = I.fit_tier("edge", train[train.seed.isin(half[a])], val)["model"]
        parts.append(I.add_hybrid_inputs(train[train.seed.isin(half[b])], m))
    train_h = pd.concat(parts, ignore_index=True)
    val_h = I.add_hybrid_inputs(val, tiers["edge"]["model"])
    for k in kinds:
        if k != "edge":
            tiers[k] = I.fit_tier(k, train_h, val_h)
    return tiers


def evaluate(tiers, test, metas, kinds, with_latency=True):
    test = I.add_hybrid_inputs(test, tiers["edge"]["model"])
    per_seed, per_attack, lat, ovh = [], [], [], []
    for k in kinds:
        t = tiers[k]; p_all = I.score(t, test)
        for s, d in test.assign(p=p_all).groupby("seed"):
            m = I.detection_metrics(d.y.values, d.p.values, t["thr"])
            f1s = []
            for a in ATTACKS:
                sub = d[(d.atype == a) | (d.y == 0)]
                am = I.detection_metrics(sub.y.values, sub.p.values, t["thr"])
                per_attack.append(dict(tier=k, seed=s, attack=a, tpr=am["tpr"], f1=am["f1"], precision=am["precision"]))
                f1s.append(am["f1"])
            m.update(tier=k, seed=s, macro_f1=float(np.mean(f1s))); per_seed.append(m)
            if with_latency:
                alert = d.p.values >= t["thr"]; meta = metas[s]
                for b in (BATCHES if k == "cloud" else [None]):
                    for r in I.latency(k, d, alert, meta, b):
                        r.update(tier=k if b is None else f"cloud_b{b}", seed=s); lat.append(r)
                ovh.append(dict(tier=k, seed=s, backhaul_Bps=I.overhead(k, meta, int(alert.sum()), meta["T"] - 300)))
    return pd.DataFrame(per_seed), pd.DataFrame(per_attack), pd.DataFrame(lat), pd.DataFrame(ovh)


def summarize(ps, cols=("tpr", "fpr", "precision", "f1", "macro_f1", "roc_auc", "pr_auc")):
    out = {}
    for k, g in ps.groupby("tier"):
        out[k] = {c: dict(mean=round(float(g[c].mean()), 4), ci=boot_ci(g[c].values)) for c in cols if c in g}
        out[k]["n_seeds"] = int(len(g))
    return out


def alarms_per_hour(tiers, cache, sc, minutes, seeds, kinds):
    """false alerts per hour on attack-free runs (whole city, all devices)."""
    df, _ = load(cache, sc, "moderate", "clean", seeds, minutes, "-noattack")
    df = I.add_hybrid_inputs(df, tiers["edge"]["model"])
    hours = df.win.nunique() * W / 3600.0
    return {k: round(float((I.score(tiers[k], df) >= tiers[k]["thr"]).sum() / df.seed.nunique() / hours), 1) for k in kinds}


def recalibrate(tiers, val, kinds):
    """same models, thresholds re-chosen on new validation data (separates threshold shift from model shift)."""
    v = I.add_hybrid_inputs(val, tiers["edge"]["model"]); out = dict(tiers)
    for k in kinds:
        t = dict(tiers[k]); pv = I.score(t, v)
        grid = np.unique(np.quantile(pv, np.linspace(0.5, 0.9999, 400)))
        t["thr"] = float(grid[int(np.argmax([f1_score(v.y.values, pv >= g, zero_division=0) for g in grid]))])
        out[k] = t
    return out


def main(quick=False):
    out = out_dir(quick); cache = os.path.join(out, "cache")
    minutes = 40 if quick else 90
    scen = ["small"] if quick else ["small", "corridor", "medium"]
    test_seeds = QUICK_TEST if quick else TEST
    R = dict(protocol=dict(train=TRAIN, val=VAL, test=test_seeds, window_s=W, minutes=minutes,
                           threshold="max F1 on the pooled validation seeds, fixed before test evaluation",
                           ci="percentile bootstrap over test seeds (4000 resamples)"))
    allps, allpa, alllat, allovh = [], [], [], []
    for sc in scen:
        tr, _ = load(cache, sc, "moderate", "clean", TRAIN, minutes); va, _ = load(cache, sc, "moderate", "clean", VAL, minutes)
        te, metas = load(cache, sc, "moderate", "clean", test_seeds, minutes)
        tiers = fit_all(tr, va, TIERS + ABL)
        ps, pa, lat, ovh = evaluate(tiers, te, metas, TIERS + ABL)
        for df_ in (ps, pa, lat, ovh): df_["scenario"] = sc
        allps.append(ps); allpa.append(pa); alllat.append(lat); allovh.append(ovh)
        teh = I.add_hybrid_inputs(te.head(20000), tiers["edge"]["model"])
        R[sc] = dict(
            n_test_windows=int(len(te)), positives=int(te.y.sum()), pos_by_attack=te[te.y == 1].atype.value_counts().to_dict(),
            thresholds={k: round(t["thr"], 4) for k, t in tiers.items()},
            detection=summarize(ps),
            per_attack={k: {a: dict(tpr=round(float(g2.tpr.mean()), 4), tpr_ci=boot_ci(g2.tpr.values),
                                    f1=round(float(g2.f1.mean()), 4), f1_ci=boot_ci(g2.f1.values))
                            for a, g2 in g.groupby("attack")} for k, g in pa.groupby("tier")},
            latency={k: dict(instances=int(len(g)), detected=round(float(g.detected.mean()), 4),
                             median_s=round(float(g.latency.median()), 2), p90_s=round(float(g.latency.quantile(0.9)), 2))
                     for k, g in lat.groupby("tier")},
            latency_by_attack={k: {a: dict(detected=round(float(g2.detected.mean()), 3), median_s=round(float(g2.latency.median()), 2))
                                   for a, g2 in g.groupby("type")} for k, g in lat.groupby("tier")},
            overhead_Bps={k: round(float(g.backhaul_Bps.mean()), 1) for k, g in ovh.groupby("tier")},
            telemetry_Bps=round(float(np.mean([I.overhead("cloud", m, 0, m["T"] - 300) for m in metas.values()])), 1),
            compute={k: I.compute_cost(tiers[k], teh[tiers[k]["feats"]].values) for k in TIERS})
        print(f"[{sc}] F1:", {k: v["f1"]["mean"] for k, v in R[sc]["detection"].items()}, flush=True)
        if sc == "medium" or quick:
            R[sc]["alarms_per_hour_attack_free"] = alarms_per_hour(tiers, cache, sc, minutes, NOATTACK[: (1 if quick else 3)], TIERS)
            rob = {}
            for net in ("mild", "moderate", "severe"):
                te2, m2 = load(cache, sc, net, "clean", test_seeds, minutes)
                ps2, _, lat2, _ = evaluate(tiers, te2, m2, TIERS)
                rob[net] = dict(detection=summarize(ps2), detected=lat2.groupby("tier").detected.mean().round(4).to_dict(),
                                cloud_missing=round(float(te2.c_missing.mean()), 4))
                del te2; gc.collect()
            R[sc]["robustness"] = rob
            noise = {}
            va3, _ = load(cache, sc, "moderate", "messy", VAL, minutes, "-cleanref")
            te3, m3 = load(cache, sc, "moderate", "messy", test_seeds, minutes, "-cleanref")
            noise["clean_trained"] = summarize(evaluate(tiers, te3, m3, TIERS, with_latency=False)[0])
            noise["clean_trained_recalibrated"] = summarize(evaluate(recalibrate(tiers, va3, TIERS), te3, m3, TIERS, with_latency=False)[0])
            del te3, va3; gc.collect()
            tr4, _ = load(cache, sc, "moderate", "messy", TRAIN, minutes); va4, _ = load(cache, sc, "moderate", "messy", VAL, minutes)
            te4, m4 = load(cache, sc, "moderate", "messy", test_seeds, minutes)
            noise["messy_trained"] = summarize(evaluate(fit_all(tr4, va4, TIERS), te4, m4, TIERS, with_latency=False)[0])
            R[sc]["noise"] = noise
            print(f"[{sc}] robustness/noise done", flush=True)
            del tr4, va4, te4; gc.collect()
        json.dump(R, open(os.path.join(out, "results.json"), "w"), indent=1, default=float)
        del tr, va, te, tiers; gc.collect()
    pd.concat(allps).to_csv(os.path.join(out, "per_seed.csv"), index=False)
    pd.concat(allpa).to_csv(os.path.join(out, "per_attack.csv"), index=False)
    pd.concat(alllat).to_csv(os.path.join(out, "latency.csv"), index=False)
    pd.concat(allovh).to_csv(os.path.join(out, "overhead.csv"), index=False)
    json.dump(R, open(os.path.join(out, "results.json"), "w"), indent=1, default=float)
    print(f"saved {out}/results.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)

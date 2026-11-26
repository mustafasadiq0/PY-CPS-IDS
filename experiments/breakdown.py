"""Detection broken down by attack type x intensity x sensor type (medium scenario, test seeds), for the hybrid and
fog-physical-only detectors. Uses the same training/validation/test split as evaluate.py. Writes <out>/breakdown.json.
"""
import sys, os, json, warnings
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.evaluate import load, fit_all, TRAIN, VAL, TEST
from experiments.simulate_all import out_dir, QUICK_TEST
from pycps_ids import ids as I
from pycps_ids.features import W
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def intensity_map(df, metas):
    """intensity of the attack covering each positive device-window."""
    inten = np.full(len(df), "", dtype=object)
    key = {}
    for s, m in metas.items():
        for ep in m["attacks"]:
            w0, w1 = int(ep["t0"] // W), int(np.ceil(ep["t1"] / W))
            for v in ep["targets"]:
                for wi in range(w0, w1 + 1):
                    key[(s, v, wi)] = ep["intensity"]
    for i, (s, v, wi, y) in enumerate(zip(df.seed.values, df.dev.values, df.win.values, df.y.values)):
        if y: inten[i] = key.get((int(s), int(v), int(wi)), "")
    return inten


def main(sc="medium", quick=False):
    out = out_dir(quick); cache = os.path.join(out, "cache"); minutes = 40 if quick else 90
    if quick: sc = "small"
    tr, _ = load(cache, sc, "moderate", "clean", TRAIN, minutes); va, _ = load(cache, sc, "moderate", "clean", VAL, minutes)
    te, metas = load(cache, sc, "moderate", "clean", QUICK_TEST if quick else TEST, minutes)
    metas = {int(k): v for k, v in metas.items()}
    tiers = fit_all(tr, va, ["fog_phy", "hybrid", "fog"])
    te = I.add_hybrid_inputs(te, tiers["edge"]["model"])
    te["intensity"] = intensity_map(te, metas)
    res = {}
    for k in ["fog_phy", "fog", "hybrid"]:
        t = tiers[k]; te["alert"] = I.score(t, te) >= t["thr"]
        pos = te[te.y == 1]
        g = pos.groupby(["atype", "intensity", "dtype"]).alert.agg(["mean", "size"]).reset_index()
        res[k] = [dict(attack=r["atype"], intensity=r["intensity"], sensor=r["dtype"], tpr=round(float(r["mean"]), 3), n=int(r["size"]))
                  for _, r in g.iterrows()]
        neg = te[te.y == 0]
        res[k + "_fpr_by_sensor"] = neg.groupby("dtype").alert.mean().round(4).to_dict()
    json.dump(res, open(os.path.join(out, "breakdown.json"), "w"), indent=1)
    for k in ["fog_phy", "hybrid"]:
        df = pd.DataFrame(res[k])
        print(f"\n== {k}\n", df[df.attack.isin(["fdi", "replay"])].pivot_table(index=["attack", "intensity"], columns="sensor", values="tpr").round(2))


if __name__ == "__main__":
    import argparse; ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    main(quick=ap.parse_args().quick)

"""Simulate every run used in the paper and cache per-tier features.

Seeds: training 1-4, validation 5-6 (thresholds), test 201-210. The test seeds were drawn only after the pipeline was
frozen (seeds 101-110 served as development seeds while building it). Medium area also gets network-degradation,
messy-sensor and attack-free runs.
Full run  -> results/cache/      Quick run (--quick, small scenario, 40 min) -> results_quick/cache/
Usage: python3 experiments/simulate_all.py [--quick]
"""
import sys, os, time, json, argparse
from multiprocessing import Pool
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pycps_ids.config import SCENARIOS, NET_LEVELS, NOISE_LEVELS, RunConfig
from pycps_ids.simulate import run
from pycps_ids.features import extract, learn_reference

TRAIN, VAL, TEST = [1, 2, 3, 4], [5, 6], list(range(201, 211))
NOATTACK = [301, 302, 303]
QUICK_TEST = [101, 102]            # smoke-test seeds (development seeds), never the confirmatory test seeds


def out_dir(quick):
    return os.path.join(ROOT, "results_quick" if quick else "results")


def key(sc, net, noise, seed, minutes, tag=""):
    return f"{sc}_{net}_{noise}{tag}_{seed}_{minutes}m"


def meta_of(r):
    return dict(attacks=r["attacks"], link_mean={int(k): v for k, v in r["link_mean"].items()},
                bh_mean={int(k): v for k, v in r["bh_mean"].items()}, district=[d["district"] for d in r["topo"]["dev"]],
                gw_bytes=float(r["gw"]["size"].sum()), gw_pkts=int(len(r["gw"]["t"])), n_dev=len(r["topo"]["dev"]),
                T=r["T"], drops=int(len(r["drop"]["t"])), outages=r["outages"], h0=r["phys"]["h0"],
                cloud_pkts=int(len(r["cloud"]["t"])), dev_pkts=int(len(r["dev"]["t"])))


def _job(args):
    cache, sc, net, noise, seed, ref, minutes, tag, attacks = args
    k = key(sc, net, noise, seed, minutes, tag)
    if os.path.exists(os.path.join(cache, k + ".parquet")):
        return k
    r = run(RunConfig(SCENARIOS[sc], seed, NET_LEVELS[net], NOISE_LEVELS[noise], sim_minutes=minutes, attacks=attacks))
    df, _ = extract(r, ref)
    df.to_parquet(os.path.join(cache, k + ".parquet"))
    json.dump(meta_of(r), open(os.path.join(cache, k + ".json"), "w"), default=float)
    return k


def reference(cache, sc, minutes, noise="clean"):
    """per-device neighbor and city references learned on the training seeds only (moderate network)."""
    f = os.path.join(cache, f"ref_{sc}_{noise}_{minutes}m.npz")
    if os.path.exists(f):
        z = np.load(f); return {k: z[k] for k in z.files}
    aux = []
    for s in TRAIN:
        r = run(RunConfig(SCENARIOS[sc], s, NET_LEVELS["moderate"], NOISE_LEVELS[noise], sim_minutes=minutes))
        aux.append(extract(r, None)[1])
    ref = learn_reference(aux); np.savez(f, **ref); return ref


def main(quick=False):
    cache = os.path.join(out_dir(quick), "cache"); os.makedirs(cache, exist_ok=True)
    minutes = 40 if quick else 90
    test = QUICK_TEST if quick else TEST
    t0 = time.time(); jobs = []
    for sc in (["small"] if quick else ["small", "corridor", "medium"]):
        ref = reference(cache, sc, minutes)
        for s in TRAIN + VAL + test:
            jobs.append((cache, sc, "moderate", "clean", s, ref, minutes, "", True))
        if sc == "medium" or quick:
            for net in ("mild", "severe"):
                for s in test: jobs.append((cache, sc, net, "clean", s, ref, minutes, "", True))
            ref_m = reference(cache, sc, minutes, "messy")
            for s in TRAIN + VAL + test: jobs.append((cache, sc, "moderate", "messy", s, ref_m, minutes, "", True))
            for s in VAL + test: jobs.append((cache, sc, "moderate", "messy", s, ref, minutes, "-cleanref", True))
            for s in NOATTACK[: (1 if quick else 3)]: jobs.append((cache, sc, "moderate", "clean", s, ref, minutes, "-noattack", False))
        print(f"{sc}: references learned ({time.time()-t0:.0f}s)", flush=True)
    with Pool(2) as pool:
        for i, k in enumerate(pool.imap_unordered(_job, jobs)):
            if i % 10 == 0: print(f"  {i+1}/{len(jobs)} {k} ({time.time()-t0:.0f}s)", flush=True)
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)

"""IDS tiers, training, thresholding, and evaluation (detection, per-attack, latency, overhead, compute)."""
import pickle, time
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from .features import EDGE, FOG, CLOUD, FOG_NET, FOG_PHY, W

CTX = ["h_val_z", "h_nbr_res_60", "h_dup_60", "h_mism_60", "h_missing"]
RULE_FEATS = ["f_count_ratio", "f_dup", "f_n_links", "f_link_mismatch", "f_nbr_res", "f_val_z", "f_jump"]


def add_hybrid_inputs(df, edge_model):
    """edge score (sent up to the fog) and the cloud's context for the PREVIOUS window (returned to the fog)."""
    df = df.sort_values(["seed", "dev", "win"]).copy()
    df["x_edge_score"] = edge_model.predict_proba(df[EDGE].values)[:, 1]
    for c in CTX:
        df["x_" + c] = df.groupby(["seed", "dev"])[c].shift(1).fillna(0.0)
    return df


HYBRID = FOG + ["x_edge_score"] + ["x_" + c for c in CTX]


class RuleIDS:
    """alert when any rule feature exceeds its 99.9th percentile over clean training windows."""
    def fit(self, X, y):
        self.thr = np.percentile(np.abs(X[y == 0]), 99.9, axis=0) + 1e-9; return self

    def predict_proba(self, X):
        s = (np.abs(X) / self.thr).max(axis=1)
        p = np.clip(s / 2, 0, 1)          # score 0.5 = at threshold
        return np.vstack([1 - p, p]).T


def make_model(kind, seed=0):
    if kind == "edge":
        return DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=seed)
    if kind in ("fog", "cloud", "hybrid", "fog_net", "fog_phy", "hybrid_noctx", "hybrid_noedge"):
        return RandomForestClassifier(n_estimators=100, max_depth=14, min_samples_leaf=3,
                                      class_weight="balanced_subsample", n_jobs=2, random_state=seed, max_samples=0.5)
    if kind == "cloud_mlp":
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=60,
                                                             early_stopping=True, random_state=seed))
    if kind == "rules":
        return RuleIDS()
    raise ValueError(kind)


FEATS = dict(edge=EDGE, fog=FOG, cloud=CLOUD, cloud_mlp=CLOUD, hybrid=HYBRID, rules=RULE_FEATS, fog_net=FOG_NET, fog_phy=FOG_PHY,
             hybrid_noctx=FOG + ["x_edge_score"], hybrid_noedge=FOG + ["x_" + c for c in CTX])


def _balance(X, y, rng, ratio=1.0):
    """oversample positives for models without class weights (MLP)."""
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    k = int(ratio * len(neg)) - len(pos)
    if k <= 0 or len(pos) == 0: return X, y
    extra = rng.choice(pos, k)
    idx = np.concatenate([neg, pos, extra]); rng.shuffle(idx)
    return X[idx], y[idx]


def fit_tier(kind, train, val, seed=0):
    f = FEATS[kind]
    m = make_model(kind, seed)
    X, y = train[f].values, train["y"].values
    if kind == "cloud_mlp":
        X, y = _balance(X, y, np.random.default_rng(seed), ratio=0.5)
    m.fit(X, y)
    # threshold chosen on the validation run(s): maximize F1 (fixed before looking at test runs)
    pv = m.predict_proba(val[f].values)[:, 1]      # val may hold several seeds
    grid = np.unique(np.quantile(pv, np.linspace(0.5, 0.9999, 400)))
    f1s = [f1_score(val["y"].values, pv >= t, zero_division=0) for t in grid]
    thr = float(grid[int(np.argmax(f1s))]) if len(grid) else 0.5
    return dict(kind=kind, model=m, feats=f, thr=thr)


def score(tier, df):
    return tier["model"].predict_proba(df[tier["feats"]].values)[:, 1]


def detection_metrics(y, p, thr):
    yhat = p >= thr
    tp = int((yhat & (y == 1)).sum()); fp = int((yhat & (y == 0)).sum())
    fn = int((~yhat & (y == 1)).sum()); tn = int((~yhat & (y == 0)).sum())
    return dict(tpr=tp / max(tp + fn, 1), fpr=fp / max(fp + tn, 1), precision=tp / max(tp + fp, 1),
                f1=2 * tp / max(2 * tp + fp + fn, 1),
                roc_auc=roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan,
                pr_auc=average_precision_score(y, p) if y.sum() > 0 else np.nan, tp=tp, fp=fp, fn=fn, tn=tn)


def tier_delay(kind, meta, dev, win_end, batch=None):
    """time at which a tier's decision on window `win_end` exists (s)."""
    link = meta["link_mean"][dev]
    if kind == "edge":
        return win_end
    if kind in ("fog", "rules", "hybrid", "fog_net", "fog_phy", "hybrid_noctx", "hybrid_noedge"):
        return win_end + link
    if kind in ("cloud", "cloud_mlp") or kind.startswith("cloud_b"):
        t = win_end + link + meta["bh_mean"][meta["district"][dev]]
        b = batch if batch is not None else 30.0
        return np.ceil(t / b) * b if b > 0 else t   # cloud batch job every b seconds (b = 0: streaming)
    raise ValueError(kind)


def latency(kind, df_seed, alert, meta, batch=None):
    """per (episode, target): detection time - attack start, using the first alerted positive window."""
    out = []
    d = df_seed.assign(alert=alert)
    pos = d[(d.y == 1) & d.alert]
    first = pos.groupby("dev")["win"].apply(np.array).to_dict()
    for ep in meta["attacks"]:
        for v in ep["targets"]:
            wins = first.get(v, np.array([]))
            w0 = int(ep["t0"] // W); w1 = int(np.ceil(ep["t1"] / W))
            hit = wins[(wins >= w0) & (wins <= w1)]
            if len(hit):
                t = tier_delay(kind, meta, v, (hit.min() + 1) * W, batch)
                out.append(dict(type=ep["type"], intensity=ep["intensity"], detected=1, latency=max(0.0, t - ep["t0"])))
            else:
                out.append(dict(type=ep["type"], intensity=ep["intensity"], detected=0, latency=np.nan))
    return out


def overhead(kind, meta, n_alerts, T):
    """IDS-related bytes per second crossing the backhaul (gateway -> cloud), from the run's own logs."""
    ALERT_B, SUMMARY_B, HDR_B = 32, 20, 20
    if kind == "edge":
        return n_alerts * ALERT_B / T
    if kind in ("fog", "rules"):
        return n_alerts * ALERT_B / T
    if kind == "cloud":
        return (meta["gw_bytes"] + HDR_B * meta["gw_pkts"]) / T
    if kind == "hybrid":
        return (n_alerts * ALERT_B + meta["n_dev"] * (T / W) * SUMMARY_B) / T
    return np.nan


def compute_cost(tier, X):
    t = time.perf_counter(); tier["model"].predict_proba(X); dt = time.perf_counter() - t
    return dict(us_per_window=1e6 * dt / len(X), model_kb=len(pickle.dumps(tier["model"])) / 1024)

"""Per-tier feature extraction. Every tier computes features only from the log it can actually observe.

edge  : the device's own transmitted stream (device log, one device)
fog   : packets received by the district gateway (all devices of the district, link id, queue, drops)
cloud : packets that survived the backhaul (all districts), with longer history (60 s and 10 min)
Windows are 10 s; a device-window is positive when an attack targeting that device overlaps it by >= 5 s.
"""
import numpy as np
import pandas as pd
from .config import WINDOW_S

W = WINDOW_S
WARMUP_W = 30                       # first 5 min only feed history
NET_FEATS = ["count_ratio", "dup", "ooo", "seq_gap", "n_links", "link_mismatch", "iat_cv", "qlen", "drops"]
PHY_FEATS = ["val_z", "jump", "std_ratio", "nbr_res"]


def _grid(run):
    devs = run["topo"]["dev"]
    nW = int(run["T"] // W)
    return devs, nW


def labels(run):
    devs, nW = _grid(run)
    y = np.zeros((len(devs), nW), dtype=np.int8)
    typ = np.full((len(devs), nW), "", dtype=object)
    t_start = np.arange(nW) * W
    for ep in run["attacks"]:
        ov = np.clip(np.minimum(t_start + W, ep["t1"]) - np.maximum(t_start, ep["t0"]), 0, None)
        hit = ov >= W / 2
        for v in ep["targets"]:
            y[v, hit] = 1
            typ[v, hit] = ep["type"]
    return y, typ


def _win_stats(t, dev, val, n_dev, nW):
    """mean, std, count of values per (device, window)."""
    w = np.clip((t // W).astype(int), 0, nW - 1)
    k = dev.astype(int) * nW + w
    n = np.bincount(k, minlength=n_dev * nW).astype(float)
    s = np.bincount(k, weights=val, minlength=n_dev * nW)
    s2 = np.bincount(k, weights=val * val, minlength=n_dev * nW)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = s / n
        sd = np.sqrt(np.maximum(s2 / n - m * m, 0))
    return m.reshape(n_dev, nW), sd.reshape(n_dev, nW), n.reshape(n_dev, nW)


def _ffill(a):
    """forward-fill NaNs along windows."""
    out = a.copy()
    for i in range(out.shape[0]):
        row = out[i]; last = np.nan
        for j in range(len(row)):
            if np.isnan(row[j]): row[j] = last
            else: last = row[j]
    return out


def _history(m, H):
    """mean and std of the previous H windows (excluding current)."""
    n_dev, nW = m.shape
    mu = np.full_like(m, np.nan); sd = np.full_like(m, np.nan)
    mf = _ffill(m)
    c = np.nancumsum(np.nan_to_num(mf), axis=1); c2 = np.nancumsum(np.nan_to_num(mf) ** 2, axis=1)
    for j in range(1, nW):
        lo = max(0, j - H); n = j - lo
        s = c[:, j - 1] - (c[:, lo - 1] if lo > 0 else 0); s2 = c2[:, j - 1] - (c2[:, lo - 1] if lo > 0 else 0)
        mu[:, j] = s / n; sd[:, j] = np.sqrt(np.maximum(s2 / n - (s / n) ** 2, 0))
    return mu, sd


def _phys(m, sd, devs, H, nbr_ref=None):
    """physical-consistency features from window means m (n_dev, nW)."""
    tr = np.array([d["type"] == "traffic" for d in devs])
    lm = np.where(tr[:, None], np.log1p(np.maximum(m, 0)), np.log(np.maximum(m, 1e-3)))
    mu, hs = _history(lm, H)
    scale = hs + 0.02 + 0.02 * np.abs(mu)
    val_z = (lm - mu) / scale
    prev = np.roll(_ffill(lm), 1, axis=1); prev[:, 0] = np.nan
    jump = np.abs(lm - prev) / scale
    _, sdh = _history(sd, H)
    std_ratio = sd / (sdh + 1e-6)
    # same-type neighbors at the same intersection: log ratio to their median, minus the learned typical ratio
    nbr = np.full_like(lm, np.nan)
    groups = {}
    for d in devs:
        groups.setdefault((d["inter"], d["type"]), []).append(d["id"])
    for ids in groups.values():
        if len(ids) < 2: continue
        sub = lm[ids]
        for a, i in enumerate(ids):
            others = np.delete(sub, a, axis=0)
            nbr[i] = sub[a] - np.nanmedian(others, axis=0) if others.shape[0] > 1 else sub[a] - others[0]
    # residual in units of the device's own benign spread (median and robust scale learned on training runs)
    if nbr_ref is not None:
        med, sc = nbr_ref
        nbr_res = (nbr - med[:, None]) / sc[:, None]
    else:
        nbr_res = nbr
    return dict(val_z=val_z, jump=jump, std_ratio=std_ratio, nbr_res=nbr_res, _nbr=nbr, _lm=lm)


def _city(lm, devs):
    """log-ratio of each device to the city-wide median of its sensor type (other districts included): a view only
    the cloud has, since each gateway sees one district."""
    out = np.full_like(lm, np.nan)
    typ = np.array([d["type"] for d in devs])
    for t in ("traffic", "light", "energy"):
        idx = np.where(typ == t)[0]
        med = np.nanmedian(lm[idx], axis=0)
        out[idx] = lm[idx] - med[None, :]
    return out


def _net(log, devs, nW, expected, registry_link, extra_drop=None):
    n_dev = len(devs)
    t = log["t"]; dev = log["dev"].astype(int); seq = log["seq"]; link = log["link"]
    order = np.lexsort((t, dev)); t, dev, seq, link = t[order], dev[order], seq[order], link[order]
    w = np.clip((t // W).astype(int), 0, nW - 1)
    cnt = np.zeros((n_dev, nW)); dup = np.zeros((n_dev, nW)); ooo = np.zeros((n_dev, nW))
    gap = np.zeros((n_dev, nW)); mism = np.zeros((n_dev, nW)); iat_cv = np.full((n_dev, nW), np.nan)
    links = [[set() for _ in range(nW)] for _ in range(n_dev)]
    np.add.at(cnt, (dev, w), 1)
    np.add.at(mism, (dev, w), (link != registry_link[dev]).astype(float))
    bounds = np.searchsorted(dev, np.arange(n_dev + 1))
    for i in range(n_dev):
        a, b = bounds[i], bounds[i + 1]
        if b - a == 0: continue
        s, ww, tt, ll = seq[a:b], w[a:b], t[a:b], link[a:b]
        seen = {}; last = -1
        for k in range(len(s)):
            q = int(s[k]); wk = ww[k]
            if q in seen and tt[k] - seen[q] < 60: dup[i, wk] += 1
            if q < last: ooo[i, wk] += 1
            if q > last + 1 and last >= 0: gap[i, wk] += q - last - 1
            seen[q] = tt[k]; last = max(last, q)
            links[i][wk].add(ll[k])
        d_t = np.diff(tt); wk = ww[1:]
        for j in np.unique(wk):
            x = d_t[wk == j]
            if len(x) > 1: iat_cv[i, j] = x.std() / (x.mean() + 1e-9)
    n_links = np.array([[len(x) for x in row] for row in links], dtype=float)
    return dict(count_ratio=cnt / expected[:, None], dup=dup, ooo=ooo, seq_gap=gap / expected[:, None],
                n_links=n_links, link_mismatch=mism / np.maximum(cnt, 1), iat_cv=iat_cv)


def _district_series(log, key, devs, nW, agg="mean"):
    n_gw = int(max(d["district"] for d in devs)) + 1
    out = np.zeros((n_gw, nW))
    if len(log["t"]) == 0: return out
    w = np.clip((log["t"] // W).astype(int), 0, nW - 1); g = log["gw"].astype(int)
    if agg == "mean":
        s = np.zeros((n_gw, nW)); n = np.zeros((n_gw, nW))
        np.add.at(s, (g, w), log[key]); np.add.at(n, (g, w), 1)
        out = np.where(n > 0, s / np.maximum(n, 1), 0)
    else:
        np.add.at(out, (g, w), 1)
    return out


def extract(run, ref=None):
    """Return a DataFrame with one row per (device, window) and columns e_*, f_*, c_*, plus labels.
    ref: dict of per-device typical neighbor ratios learned on training runs (None while learning them)."""
    devs, nW = _grid(run)
    n_dev = len(devs)
    period = np.array([d["period"] for d in devs]); expected = W / period
    reg = np.array([d["link"] for d in devs], dtype=float)
    district = np.array([d["district"] for d in devs])
    out = {}
    # ---------------- edge: own transmitted stream
    L = run["dev"]; legit = L["extra"] == 0
    m, sd, n = _win_stats(L["t"], L["dev"], L["val"], n_dev, nW)
    ph = _phys(m, sd, devs, H=12)
    cnt_all = np.zeros((n_dev, nW)); np.add.at(cnt_all, (L["dev"].astype(int), np.clip((L["t"] // W).astype(int), 0, nW - 1)), 1)
    out.update(e_rate=cnt_all / expected[:, None], e_val_z=ph["val_z"], e_jump=ph["jump"], e_std_ratio=ph["std_ratio"])
    # ---------------- fog: what the gateway received
    G = run["gw"]
    m, sd, n = _win_stats(G["t"], G["dev"], G["val"], n_dev, nW)
    ph = _phys(m, sd, devs, H=12, nbr_ref=None if ref is None else (ref["fog"], ref["fog_scale"]))
    net = _net(G, devs, nW, expected, reg)
    q = _district_series(G, "qlen", devs, nW)[district]
    dr = _district_series(run["drop"], "t", devs, nW, agg="count")[district] if len(run["drop"]["t"]) else np.zeros((n_dev, nW))
    net.update(qlen=q, drops=dr)
    for k in NET_FEATS: out["f_" + k] = net[k]
    for k in PHY_FEATS: out["f_" + k] = ph[k]
    fog_nbr = ph["_nbr"]
    # hybrid context: long-horizon statistics the cloud computes from the fog's per-window summaries (20 B per
    # device-window). A summary is lost with the backhaul loss probability or during an outage; the cloud then keeps
    # the last value it received and flags it missing.
    ph60 = _phys(m, sd, devs, H=60, nbr_ref=None if ref is None else (ref["fog"], ref["fog_scale"]))
    k6 = np.ones(6) / 6
    smooth = lambda a: np.vstack([np.convolve(np.nan_to_num(r), k6, mode="full")[:nW] for r in a])
    ctx = dict(val_z=ph60["val_z"], nbr_res_60=smooth(np.abs(np.nan_to_num(ph["nbr_res"]))), dup_60=smooth(net["dup"]),
               mism_60=smooth(net["link_mismatch"]))
    rng = np.random.default_rng(run["cfg"].seed + 7)
    t_end = (np.arange(nW) + 1) * W
    down = np.zeros(nW, dtype=bool)
    for a, b in run["outages"]:
        down |= (t_end >= a) & (t_end < b)
    lost = (rng.uniform(size=(n_dev, nW)) < run["cfg"].net.backhaul_loss) | down[None, :]
    for k, v in ctx.items():
        v = np.where(lost, np.nan, np.nan_to_num(v)); out["h_" + k] = _ffill(v)
    out["h_missing"] = lost.astype(float)
    # ---------------- cloud: what survived the backhaul, plus long history
    C = run["cloud"]
    m, sd, n = _win_stats(C["t"], C["dev"], C["val"], n_dev, nW)
    ph = _phys(m, sd, devs, H=60, nbr_ref=None if ref is None else (ref["cloud"], ref["cloud_scale"]))
    net = _net(dict(C, gw=C["gw"]), devs, nW, expected, reg)
    missing = (n == 0).astype(float)
    for k in NET_FEATS[:-2]: out["c_" + k] = net[k]
    for k in PHY_FEATS: out["c_" + k] = ph[k]
    k6 = np.ones(6) / 6
    smooth = lambda a: np.vstack([np.convolve(np.nan_to_num(r), k6, mode="full")[:nW] for r in a])
    out.update(c_nbr_res_60=smooth(np.abs(np.nan_to_num(ph["nbr_res"]))), c_dup_60=smooth(net["dup"]),
               c_mism_60=smooth(net["link_mismatch"]), c_missing=missing)
    cloud_nbr = ph["_nbr"]
    city = _city(ph["_lm"], devs)
    if ref is not None:
        out["c_city_res"] = (city - ref["city"][:, None]) / ref["city_scale"][:, None]
    else:
        out["c_city_res"] = city
    # ---------------- assemble
    y, typ = labels(run)
    rows = {k: v[:, WARMUP_W:].ravel() for k, v in out.items()}
    df = pd.DataFrame(rows)
    df["dev"] = np.repeat(np.arange(n_dev), nW - WARMUP_W)
    df["win"] = np.tile(np.arange(WARMUP_W, nW), n_dev)
    df["district"] = district[df["dev"].values]
    df["dtype"] = [devs[i]["type"] for i in df["dev"].values]
    for t in ("traffic", "light", "energy"):
        df["t_" + t] = (df["dtype"] == t).astype(float)
    df["y"] = y[:, WARMUP_W:].ravel(); df["atype"] = typ[:, WARMUP_W:].ravel()
    df["seed"] = run["cfg"].seed
    feats = [c for c in df.columns if c[:2] in ("e_", "f_", "c_", "h_")]
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-50, 50)
    return df, dict(fog=fog_nbr, cloud=cloud_nbr, city=city, y=y)


def learn_reference(runs_aux):
    """per device: median and robust scale (1.4826 x MAD) of the same-type neighbor log-ratio over clean (y == 0)
    windows of the training runs. Commissioning-time knowledge the gateway and cloud can hold."""
    def med_scale(key):
        X = np.hstack([np.where(aux["y"] == 0, aux[key], np.nan) for aux in runs_aux])
        m = np.nanmedian(X, axis=1); sc = 1.4826 * np.nanmedian(np.abs(X - m[:, None]), axis=1)
        return np.nan_to_num(m), np.where(np.isfinite(sc) & (sc > 1e-3), sc, 1.0)
    f, fs = med_scale("fog"); c, cs = med_scale("cloud"); ct, cts = med_scale("city")
    return dict(fog=f, cloud=c, fog_scale=fs, cloud_scale=cs, city=ct, city_scale=cts)


TYPE = ["t_traffic", "t_light", "t_energy"]          # sensor type from the device registry (known to every tier)
EDGE = ["e_rate", "e_val_z", "e_jump", "e_std_ratio"] + TYPE
FOG = ["f_" + k for k in NET_FEATS + PHY_FEATS] + TYPE
CLOUD = ["c_" + k for k in NET_FEATS[:-2] + PHY_FEATS] + ["c_nbr_res_60", "c_dup_60", "c_mism_60", "c_missing", "c_city_res"] + TYPE
FOG_NET = ["f_" + k for k in NET_FEATS] + TYPE
FOG_PHY = ["f_" + k for k in PHY_FEATS] + TYPE

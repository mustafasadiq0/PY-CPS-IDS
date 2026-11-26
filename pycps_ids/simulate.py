"""PyCPS-IDS simulation core.

Physical processes (traffic, ambient light, adaptive street lighting, energy) are computed on a 1 s grid with
NumPy. Devices, wireless links, gateway queues and the backhaul to the cloud are discrete-event processes in SimPy.
Each run returns what every tier can observe:
  device log  - what the device itself sent (edge view)
  gateway log - packets the district gateway actually received and served, plus queue drops (fog view)
  cloud log   - packets that survived the backhaul (cloud view)
and the attack ground truth.
"""
import zlib
import numpy as np
import simpy
from .config import (RunConfig, ATTACK_SPECS, ATTACK_TYPES, INTENSITIES, EPISODES_PER_DISTRICT, MULTISTAGE_FRAC,
                     ATTACK_FROM_MIN)

TYPE_PATTERN = ["traffic", "traffic", "light", "energy", "traffic", "light", "traffic", "energy", "traffic", "light"]
TYPE_CODE = {"traffic": 0, "light": 1, "energy": 2}


# ----------------------------------------------------------------------------- topology (fixed per scenario)
def build_topology(sc, noise):
    rng = np.random.default_rng(zlib.crc32(sc.name.encode()))
    n_int, n_dev, n_gw = sc.n_intersections, sc.n_devices, sc.n_gateways
    int_district = np.array([i * n_gw // n_int for i in range(n_int)])
    dev = []
    for d in range(n_dev):
        it = d % n_int
        k = d // n_int
        typ = TYPE_PATTERN[k % len(TYPE_PATTERN)]
        dev.append(dict(id=d, inter=it, district=int(int_district[it]), type=typ,
                        period=float(rng.choice([1.0, 2.0, 3.0])), share=float(rng.uniform(0.15, 0.40)),
                        gain=float(rng.uniform(0.9, 1.1)), link=d))
    # noise sigma per device is drawn from a separate stream so 'clean' and 'messy' share the same topology
    rs = np.random.default_rng(zlib.crc32((sc.name + "sigma").encode()))
    u = rs.uniform(0, 1, n_dev)
    for d in dev:
        d["sigma"] = noise.sigma[0] + u[d["id"]] * (noise.sigma[1] - noise.sigma[0])
    lam0 = rng.uniform(0.3, 1.8, n_int)          # peak arrival rate per intersection (veh/s)
    return dict(dev=dev, int_district=int_district, lam0=lam0)


# ----------------------------------------------------------------------------- physics on a 1 s grid
def _ou(rng, n, mu, theta, sigma, lo, hi, x0=None):
    x = np.empty(n); x[0] = mu if x0 is None else x0
    e = rng.normal(0, 1, n)
    for t in range(1, n):
        x[t] = x[t - 1] + theta * (mu - x[t - 1]) + sigma * e[t]
    return np.clip(x, lo, hi)


def simulate_physics(topo, sc, T, rng):
    n_int, n_gw = sc.n_intersections, sc.n_gateways
    h0 = rng.uniform(0, 24)                               # time of day at t = 0
    hours = h0 + np.arange(T) / 3600.0
    hod = hours % 24
    peak = 0.3 + 0.7 * np.maximum(np.exp(-((hod - 8) / 1.5) ** 2), np.exp(-((hod - 17) / 2.0) ** 2))
    day = np.clip(np.sin(np.pi * (hod - 6) / 12), 0, None)             # 0 at night
    # traffic: non-homogeneous Poisson with micro-bursts
    lam = np.outer(topo["lam0"], peak)                                  # (n_int, T)
    for i in range(n_int):
        for _ in range(rng.poisson(6 * T / 3600)):
            s = rng.integers(0, T); dur = rng.integers(10, 31)
            lam[i, s:s + dur] *= rng.uniform(1.5, 2.5)
    arrivals = rng.poisson(lam)                                         # vehicles per second per intersection
    # ambient light per district: daylight x cloud factor (OU)
    cloud = np.vstack([_ou(rng, T, 0.75, 0.002, 0.01, 0.2, 1.0) for _ in range(n_gw)])
    ambient = 20000.0 * day[None, :] * cloud                            # lux
    brown = np.ones((n_gw, T))                                          # brownouts: lamps at 70% for 30-120 s
    for g in range(n_gw):
        for _ in range(rng.poisson(1.0 * T / 3600)):
            s = rng.integers(0, T); brown[g, s:s + rng.integers(30, 121)] = 0.7
    # adaptive street lighting per intersection, driven by ambient light and smoothed traffic
    kern = np.ones(60) / 60
    tr_s = np.vstack([np.convolve(arrivals[i], kern, mode="same") for i in range(n_int)])
    tr_norm = tr_s / (topo["lam0"][:, None] + 1e-9)
    dist = topo["int_district"]
    lamp = np.clip(1 - ambient[dist] / 2000.0, 0.2, 1.0) * (0.8 + 0.2 * np.clip(tr_norm, 0, 1)) * brown[dist]
    load = np.vstack([_ou(rng, T, 1.0, 0.001, 0.004, 0.85, 1.15) for _ in range(n_int)])   # +-10-15% fluctuation
    energy = (2.0 + 4.0 * lamp) * load                                  # kW per intersection
    return dict(arrivals=arrivals, ambient=ambient, lamp=lamp, energy=energy, h0=h0)


def lane_flow(arrivals_i, share, rng, T):
    """Per-sensor lane flow in veh/min: binomial thinning of the intersection arrivals, 30 s moving count."""
    lane = rng.binomial(arrivals_i, share)
    c = np.concatenate([[0], np.cumsum(lane)])
    idx = np.arange(T)
    lo = np.maximum(0, idx - 29)
    return (c[idx + 1] - c[lo]) * 60.0 / 30.0


# ----------------------------------------------------------------------------- attack schedule
def schedule_attacks(topo, sc, T, rng):
    eps = []
    by_district = {}
    for d in topo["dev"]:
        by_district.setdefault(d["district"], []).append(d)
    t_lo = ATTACK_FROM_MIN * 60
    for g, devs in by_district.items():
        phys = [d["id"] for d in devs]
        slots = np.linspace(t_lo, T - 240, EPISODES_PER_DISTRICT + 1)
        for k in range(EPISODES_PER_DISTRICT):
            typ = ATTACK_TYPES[(k + g) % len(ATTACK_TYPES)]
            inten = INTENSITIES[rng.integers(0, 3)]
            spec = ATTACK_SPECS[typ]
            dur = int(rng.integers(spec["duration"][0], spec["duration"][1] + 1))
            t0 = int(rng.uniform(slots[k], max(slots[k] + 1, slots[k + 1] - dur - 30)))
            nt = int(min(rng.integers(spec["targets"][0], spec["targets"][1] + 1), max(1, len(phys) // 3)))
            tg = sorted(rng.choice(phys, nt, replace=False).tolist())
            ep = dict(type=typ, intensity=inten, district=g, targets=tg, t0=t0, t1=t0 + dur)
            if typ == "dos":
                ep["mult"] = float(rng.uniform(*spec["rate_mult"][inten]))
            elif typ == "spoof":
                ep["mode"] = spec["mode"][inten]
                ep["bias"] = float(rng.uniform(*spec["bias"]) * rng.choice([-1, 1]))
            elif typ == "replay":
                ep["offset"] = int(rng.uniform(*spec["offset_min"][inten]) * 60)
            elif typ == "fdi":
                ep["bias"] = float(rng.uniform(*spec["bias"][inten]) * rng.choice([-1, 1]))
                ep["ramp"] = inten == "medium"
            eps.append(ep)
            if typ == "fdi" and rng.uniform() < MULTISTAGE_FRAC and ep["t1"] + 90 < slots[k + 1]:
                eps.append(dict(type="replay", intensity=inten, district=g, targets=tg, t0=ep["t1"] + 5,
                                t1=ep["t1"] + 5 + int(rng.integers(60, 121)),
                                offset=int(rng.uniform(*ATTACK_SPECS["replay"]["offset_min"][inten]) * 60), stage2=True))
    return eps


# ----------------------------------------------------------------------------- the event-driven network
class Gateway:
    def __init__(self, env, gid, mu, cap, cfg, rng, log_gw, log_drop, log_cloud, outages):
        self.env, self.gid, self.mu, self.cap, self.cfg, self.rng = env, gid, mu, cap, cfg, rng
        self.q, self.busy = [], False
        self.log_gw, self.log_drop, self.log_cloud, self.outages = log_gw, log_drop, log_cloud, outages
        self.bh_mean = rng.uniform(*cfg.net.backhaul_delay_ms) / 1000.0

    def arrive(self, pkt):
        if self.busy and len(self.q) >= self.cap:
            self.log_drop.append((self.env.now, pkt[0], self.gid)); return
        self.q.append((pkt, self.env.now))
        if not self.busy:
            self._serve()

    def _serve(self):
        if not self.q:
            self.busy = False; return
        self.busy = True
        pkt, t_in = self.q.pop(0)
        ev = self.env.timeout(self.rng.exponential(1.0 / self.mu))
        ev.callbacks.append(lambda e, pkt=pkt, t_in=t_in: self._done(pkt, t_in))

    def _done(self, pkt, t_in):
        now = self.env.now
        dev, seq, tgen, val, link, size = pkt
        self.log_gw.append((now, dev, seq, tgen, val, link, size, len(self.q), self.gid))
        down = any(a <= now < b for a, b in self.outages)
        if not down and self.rng.uniform() >= self.cfg.net.backhaul_loss:
            d = self.rng.lognormal(np.log(self.bh_mean), 0.3)
            self.log_cloud.append((now + d, dev, seq, tgen, val, link, size, self.gid))
        self._serve()


def run(cfg: RunConfig):
    sc, net, noise = cfg.scenario, cfg.net, cfg.noise
    T = cfg.sim_minutes * 60
    rng = np.random.default_rng(cfg.seed)
    topo = build_topology(sc, noise)
    phys = simulate_physics(topo, sc, T, rng)
    attacks = schedule_attacks(topo, sc, T, rng) if cfg.attacks else []

    # true readings per device on the 1 s grid (before noise)
    truth = {}
    for d in topo["dev"]:
        i, g = d["inter"], d["district"]
        if d["type"] == "traffic":
            truth[d["id"]] = lane_flow(phys["arrivals"][i], d["share"], rng, T)
        elif d["type"] == "light":
            truth[d["id"]] = d["gain"] * (phys["ambient"][g] + 30.0 * phys["lamp"][i])
        else:
            truth[d["id"]] = d["gain"] * phys["energy"][i]

    # attack lookups
    dos = {}; fdi = {}; rep = {}; spoof = []; jam = {}
    cur_seq = {}
    for ep in attacks:
        for v in ep["targets"]:
            if ep["type"] == "dos": dos.setdefault(v, []).append(ep)
            elif ep["type"] == "fdi": fdi.setdefault(v, []).append(ep)
            elif ep["type"] == "replay": rep.setdefault(v, []).append(ep)
        if ep["type"] == "spoof":
            spoof.append(ep)
            for v in ep["targets"]:
                jam.setdefault(v, []).append(ep)

    env = simpy.Environment()
    log_dev, log_gw, log_drop, log_cloud = [], [], [], []
    # nominal offered load per district -> gateway service rate
    load = {}
    for d in topo["dev"]:
        load[d["district"]] = load.get(d["district"], 0) + 1.0 / d["period"]
    outages = []
    for _ in range(rng.poisson(net.outage_rate_per_h * T / 3600)):
        s = rng.uniform(0, T); outages.append((s, s + rng.uniform(*net.outage_s)))
    gws = {g: Gateway(env, g, cfg.gw.headroom * load[g], int(rng.integers(cfg.gw.queue_capacity[0], cfg.gw.queue_capacity[1] + 1)),
                      cfg, rng, log_gw, log_drop, log_cloud, outages) for g in load}
    link_mean = {d["id"]: rng.uniform(*net.link_delay_ms) / 1000.0 for d in topo["dev"]}

    def active(lst, t):
        for ep in lst:
            if ep["t0"] <= t < ep["t1"]:
                return ep
        return None

    def send(dev_id, link, seq, tgen, val, district, size):
        if rng.uniform() < net.link_loss:
            return
        d = rng.lognormal(np.log(link_mean[dev_id] if dev_id >= 0 else 0.05), 0.3)
        ev = env.timeout(d)
        pkt = (dev_id, seq, tgen, val, link, size)
        ev.callbacks.append(lambda e, pkt=pkt, g=district: gws[g].arrive(pkt))

    def device(d):
        did, per, dist = d["id"], d["period"], d["district"]
        x = truth[did]; seq = 0; stuck_until = -1.0; stuck_val = None
        yield env.timeout(rng.uniform(0, per))
        while True:
            t = env.now
            if t >= T - 1:
                return
            ti = int(t)
            ep_dos = active(dos.get(did, []), t)
            # --- reading (noise, stuck-at, dropouts)
            val = x[ti] * (1 + d["sigma"] * rng.normal())
            if noise.stuck_rate_per_h > 0 and t > stuck_until and rng.uniform() < noise.stuck_rate_per_h * per / 3600:
                stuck_until = t + rng.uniform(*noise.stuck_s); stuck_val = val
            if t < stuck_until:
                val = stuck_val
            # --- physical-data attacks (applied by compromised firmware before transmission)
            ep = active(fdi.get(did, []), t)
            if ep is not None:
                frac = min(1.0, (t - ep["t0"]) / max(1.0, 0.5 * (ep["t1"] - ep["t0"]))) if ep["ramp"] else 1.0
                val = val * (1 + ep["bias"] * frac)
            ep = active(rep.get(did, []), t)
            if ep is not None:
                val = x[max(0, ti - ep["offset"])] * (1 + d["sigma"] * rng.normal())
            tgen = t
            if noise.jitter_frac > 0 and rng.uniform() < noise.jitter_frac:
                tgen = t + rng.uniform(-noise.jitter_s, noise.jitter_s)
            seq += 1; cur_seq[did] = seq
            size = int(rng.integers(40, 61))
            jammed = active(jam.get(did, []), t) is not None      # the spoofer jams the victim's transmissions
            if not (noise.dropout > 0 and rng.uniform() < noise.dropout):
                log_dev.append((t, did, seq, val, size, 0))      # the device believes it sent the packet
                if not jammed:
                    send(did, d["link"], seq, tgen, val, dist, size)
            # --- DoS: the compromised device floods at mult x its normal rate (extra packets, normal-looking payload)
            if ep_dos is not None:
                n_extra = int(round(ep_dos["mult"])) - 1
                for _ in range(n_extra):
                    seq += 1
                    log_dev.append((t, did, seq, val, size, 1))
                    send(did, d["link"], seq, tgen, val, dist, size)
            yield env.timeout(per * rng.uniform(0.98, 1.02))

    def spoofer(ep, victim, k):
        """attacker on the victim's own link: the victim is jammed, the attacker continues its sequence numbers
        at the victim's reporting period, so no link-level or sequence anomaly reaches the gateway."""
        d = topo["dev"][victim]
        yield env.timeout(ep["t0"] + rng.uniform(0, d["period"]))
        lo, hi = np.percentile(truth[victim][: ATTACK_FROM_MIN * 60], [5, 95])
        seq_a = cur_seq.get(victim, 0)
        while env.now < ep["t1"]:
            t = env.now; ti = int(t)
            seq_a += 1
            last = truth[victim][max(0, ti - 5)] * (1 + d["sigma"] * rng.normal())     # overheard recent value
            if ep["mode"] == "copy":
                val = last
            elif ep["mode"] == "bias":
                val = last * (1 + ep["bias"])
            else:
                val = rng.uniform(lo, hi)                                                # plausible range, wrong state
            send(victim, d["link"], seq_a, t, val, d["district"], int(rng.integers(40, 61)))
            yield env.timeout(d["period"] * rng.uniform(0.98, 1.02))

    for d in topo["dev"]:
        env.process(device(d))
    for k, ep in enumerate(spoof):
        for v in ep["targets"]:
            env.process(spoofer(ep, v, k))
    env.run(until=T)

    def arr(rows, cols):
        a = np.array(rows, dtype=float) if rows else np.zeros((0, len(cols)))
        return {c: a[:, j] for j, c in enumerate(cols)}
    return dict(
        cfg=cfg, T=T, topo=topo, phys=dict(h0=phys["h0"]), attacks=attacks, outages=outages,
        dev=arr(log_dev, ["t", "dev", "seq", "val", "size", "extra"]),
        gw=arr(log_gw, ["t", "dev", "seq", "tgen", "val", "link", "size", "qlen", "gw"]),
        drop=arr(log_drop, ["t", "dev", "gw"]),
        cloud=arr(log_cloud, ["t", "dev", "seq", "tgen", "val", "link", "size", "gw"]),
        link_mean=link_mean, gw_mu={g: gws[g].mu for g in gws}, bh_mean={g: gws[g].bh_mean for g in gws})

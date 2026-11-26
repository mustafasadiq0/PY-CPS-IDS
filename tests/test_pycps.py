import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pycps_ids.config import SCENARIOS, NET_LEVELS, NOISE_LEVELS, RunConfig
from pycps_ids.simulate import run, build_topology
from pycps_ids.features import extract, labels, EDGE, FOG, CLOUD


class TestSimulator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = run(RunConfig(SCENARIOS["small"], seed=11, sim_minutes=90))
        cls.clean = run(RunConfig(SCENARIOS["small"], seed=11, sim_minutes=90, attacks=False))

    def test_deterministic(self):
        r2 = run(RunConfig(SCENARIOS["small"], seed=11, sim_minutes=90))
        self.assertEqual(len(r2["gw"]["t"]), len(self.r["gw"]["t"]))
        self.assertTrue(np.allclose(r2["gw"]["val"][:500], self.r["gw"]["val"][:500]))

    def test_topology_matches_scenario(self):
        for sc in SCENARIOS.values():
            topo = build_topology(sc, NOISE_LEVELS["clean"])
            self.assertEqual(len(topo["dev"]), sc.n_devices)
            self.assertEqual(len({d["district"] for d in topo["dev"]}), sc.n_gateways)
            types = {d["type"] for d in topo["dev"]}
            self.assertEqual(types, {"traffic", "light", "energy"})

    def test_no_drops_without_attack(self):
        self.assertEqual(len(self.clean["drop"]["t"]), 0)
        self.assertEqual(len(self.clean["attacks"]), 0)

    def test_dos_raises_device_rate(self):
        dos = [e for e in self.r["attacks"] if e["type"] == "dos"]
        self.assertTrue(dos)
        e = dos[0]; v = e["targets"][0]; L = self.r["dev"]
        m = L["dev"] == v
        during = ((L["t"] >= e["t0"]) & (L["t"] < e["t1"]) & m).sum() / (e["t1"] - e["t0"])
        before = ((L["t"] >= e["t0"] - 300) & (L["t"] < e["t0"]) & m).sum() / 300
        self.assertGreater(during, 1.5 * before)

    def test_spoof_uses_victim_link_and_jams_victim(self):
        sp = [e for e in self.r["attacks"] if e["type"] == "spoof"]
        self.assertTrue(sp)
        G, D = self.r["gw"], self.r["dev"]
        self.assertEqual(int((G["link"] < 0).sum()), 0)   # attacker transmits on the victim's own link
        e = sp[0]; v = e["targets"][0]
        dev_in = ((D["dev"] == v) & (D["t"] >= e["t0"] + 20) & (D["t"] < e["t1"])).sum()
        self.assertGreater(dev_in, 0)                      # victim keeps sampling (its own log continues)
        self.assertIn(e["mode"], ("copy", "bias", "payload"))

    def test_fdi_shifts_values(self):
        fdi = [e for e in self.r["attacks"] if e["type"] == "fdi" and abs(e["bias"]) > 0.3]
        if not fdi: self.skipTest("no high-intensity FDI in this seed")
        e = fdi[0]; v = e["targets"][0]
        L, C = self.r["dev"], self.clean["dev"]
        a = L["val"][(L["dev"] == v) & (L["t"] >= e["t0"] + 5) & (L["t"] < e["t1"])].mean()
        b = C["val"][(C["dev"] == v) & (C["t"] >= e["t0"] + 5) & (C["t"] < e["t1"])].mean()
        self.assertGreater(abs(a / b - 1), 0.25)

    def test_cloud_sees_subset_of_gateway(self):
        self.assertLessEqual(len(self.r["cloud"]["t"]), len(self.r["gw"]["t"]))


class TestFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = run(RunConfig(SCENARIOS["small"], seed=12, sim_minutes=90))
        cls.df, _ = extract(cls.r)

    def test_shape_and_labels(self):
        n_w = int(self.r["T"] // 10) - 30
        self.assertEqual(len(self.df), 40 * n_w)
        y, _ = labels(self.r)
        self.assertEqual(int(self.df.y.sum()), int(y[:, 30:].sum()))

    def test_episodes_do_not_overlap_within_district(self):
        by = {}
        for e in self.r["attacks"]:
            if e.get("stage2"): continue
            by.setdefault(e["district"], []).append((e["t0"], e["t1"]))
        for iv in by.values():
            iv.sort()
            for (a0, a1), (b0, b1) in zip(iv, iv[1:]):
                self.assertLessEqual(a1, b0)

    def test_no_nan(self):
        self.assertFalse(self.df[EDGE + FOG + CLOUD].isna().any().any())

    def test_spoof_not_visible_in_edge_rate(self):
        s = self.df[self.df.atype == "spoof"]; n = self.df[self.df.y == 0]
        self.assertAlmostEqual(s.e_rate.mean(), n.e_rate.mean(), delta=0.15)

    def test_city_feature_present(self):
        self.assertIn("c_city_res", self.df.columns)

    def test_edge_sees_own_dos(self):
        d = self.df[self.df.atype == "dos"]; n = self.df[self.df.y == 0]
        self.assertGreater(d.e_rate.mean(), 1.5 * n.e_rate.mean())


if __name__ == "__main__":
    unittest.main()

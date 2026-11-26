"""Write the title and the number-bearing prose of the paper from the result files. No number is typed by hand.

Reads results/{results,stats,breakdown}.json, results/per_attack.csv, and the archived development results in
results_v0/ and results_dev/ (for the development-history table).
"""
import os, json
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results"); GEN = os.path.join(HERE, "generated")
REPO_URL = "https://github.com/OWNER/PyCPS-IDS"          # <- set to the public repository before submission

R = json.load(open(os.path.join(RES, "results.json")))
S = json.load(open(os.path.join(RES, "stats.json")))
B = json.load(open(os.path.join(RES, "breakdown.json")))
PA = pd.read_csv(os.path.join(RES, "per_attack.csv"))
SC = ["small", "corridor", "medium"]; ML = ["fog", "cloud", "hybrid"]
M = R["medium"]; D = M["detection"]; L = M["latency"]; LA = M["latency_by_attack"]; O = M["overhead_Bps"]
C = M["compute"]; RB = M["robustness"]; NZ = M["noise"]; AL = M["alarms_per_hour_attack_free"]
P = R["protocol"]
for _sc in ("small", "corridor", "medium"):            # the default cloud batch is 30 s
    R[_sc]["latency"]["cloud"] = R[_sc]["latency"]["cloud_b30"]
f1 = lambda sc, t: R[sc]["detection"][t]["f1"]["mean"]
met = lambda sc, t, k: R[sc]["detection"][t][k]["mean"]
tpr = lambda sc, t, a: R[sc]["per_attack"][t][a]["tpr"]
st = {(r["scenario"], r["a"], r["b"], r["metric"]): r for r in S["rows"]}
bd = lambda k: {(r["attack"], r["intensity"], r["sensor"]): r["tpr"] for r in B[k]}
BP, BH, BF = bd("fog_phy"), bd("hybrid"), bd("fog")
LE = ("light", "energy"); INT = ("low", "medium", "high")


def rng(vals, fmt="{:.2f}"):
    lo, hi = fmt.format(min(vals)), fmt.format(max(vals))
    return lo if lo == hi else f"{lo}--{hi}"


def pct(x): return f"{100*x:.0f}\\%"


def pv(p): return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def w(name, s):
    os.makedirs(GEN, exist_ok=True); open(os.path.join(GEN, name), "w").write(s.strip() + "\n")


# ------------------------------------------------------------------ derived quantities
n_eq_hf = sum(st[(sc, "hybrid", "fog", "f1")]["equivalent"] for sc in SC)
n_eq_cf = sum(st[(sc, "cloud", "fog", "f1")]["equivalent"] for sc in SC)
eq_cf_sc = [sc for sc in SC if st[(sc, "cloud", "fog", "f1")]["equivalent"]]
max_abs_ml = max(abs(st[(sc, a, "fog", "f1")]["diff"]) for sc in SC for a in ("hybrid", "cloud"))
roc_gain = [st[(sc, "hybrid", "fog", "roc_auc")]["diff"] for sc in SC]
dos_min = min(tpr(sc, t, "dos") for sc in SC for t in ["edge"] + ML)
spoof_ml = [tpr(sc, t, "spoof") for sc in SC for t in ML]
spoof_net = [tpr(sc, "fog_net", "spoof") for sc in SC]
fdi_le = [BP[("fdi", i, s)] for i in INT for s in LE]
fdi_tr = max(BP[("fdi", i, "traffic")] for i in INT)
rep_le = [BP[("replay", i, s)] for i in INT for s in LE]
rep_tr = max(BP[("replay", i, "traffic")] for i in INT)
sp = {i: [BP[("spoof", i, s)] for s in LE] for i in INT}
sp_tr = max(BP[("spoof", i, "traffic")] for i in INT)
loss = {t: 1 - NZ["clean_trained"][t]["f1"]["mean"] / D[t]["f1"]["mean"] for t in ML}
recal = [NZ["clean_trained_recalibrated"][t]["f1"]["mean"] for t in ML]
retr = [NZ["messy_trained"][t]["f1"]["mean"] for t in ML]
ov_cf = O["cloud"] / O["fog"]; ov_ch = O["cloud"] / O["hybrid"]
lat_b = {b: L[f"cloud_b{b}"]["median_s"] for b in (0, 5, 30)}
mlp_gap = [f1(sc, "cloud") - f1(sc, "cloud_mlp") for sc in SC]
net_gap = [st[(sc, "fog", "fog_net", "f1")]["diff"] for sc in SC]
rules_gap = [st[(sc, "fog", "rules", "f1")]["diff"] for sc in SC]
share_rf = (M["pos_by_attack"]["replay"] + M["pos_by_attack"]["fdi"] + M["pos_by_attack"]["spoof"]) / M["positives"]
fp_attack_h = D["fog"]["fpr"]["mean"] * (M["n_test_windows"] - M["positives"]) / len(P["test"]) / ((P["minutes"] - 5) / 60)

# development history (medium area)
HIST = []
for tag, d, seeds in (("v0", "results_v0", "101--110"), ("v1", "results_dev", "101--110"), ("v2 (this paper)", "results", "201--210")):
    r = json.load(open(os.path.join(ROOT, d, "results.json")))["medium"]
    pa = pd.read_csv(os.path.join(ROOT, d, "per_attack.csv")); pa = pa[pa.scenario == "medium"]
    t = lambda tier, a: pa[(pa.tier == tier) & (pa.attack == a)].tpr.mean()
    HIST.append(dict(tag=tag, seeds=seeds, fog=r["detection"]["fog"]["f1"]["mean"], cloud=r["detection"]["cloud"]["f1"]["mean"],
                     hybrid=r["detection"]["hybrid"]["f1"]["mean"], spoof=t("fog", "spoof"), fdi=t("fog", "fdi"),
                     phy=r["detection"]["fog_phy"]["f1"]["mean"]))
h0, h1, h2 = HIST

# ------------------------------------------------------------------ title
w("title.tex", r"Observability, Not Placement: A PyCPS-IDS Simulation Study of\\ Edge, Fog, Cloud and Hybrid Intrusion Detection in Smart-City IoT")

# ------------------------------------------------------------------ abstract
def prng(vals): return f"{100*min(vals):.0f}--{100*max(vals):.0f}\\%"


w("abstract.tex", rf"""
Where should intrusion detection run in a smart-city IoT network: on the device, at the district gateway (fog), in the cloud, or across tiers? Recorded datasets cannot answer this, because they fix what each tier observes. PyCPS-IDS is an open-source Python discrete-event simulator that couples traffic, lighting and energy processes with lossy links, finite gateway queues and a lossy backhaul, injects flooding, spoofing, replay and false data injection (FDI) under an explicit threat model, and records what each tier sees. On ten fresh seeds per scenario, evaluated after the pipeline was frozen, fog, cloud and hybrid detectors using the same model reached F1 {rng([f1(sc, t) for sc in SC for t in ML])}, and hybrid and fog were statistically equivalent within $\pm${S['eps']:.2f} in {'all three' if n_eq_hf == 3 else n_eq_hf} city scenarios. Placement changed cost, not detection: the cloud used {ov_cf:,.0f} times the backhaul traffic of fog alerts, its latency followed its batch interval ({lat_b[30]:.0f}\,s median at 30\,s batches, {lat_b[0]:.0f}\,s streaming, {L['fog']['median_s']:.0f}\,s at the fog) and it degraded under backhaul loss, while the hybrid cut false alarms on attack-free runs from {AL['fog']:.0f} to {AL['hybrid']:.0f} per hour. Detection was limited by observability. Flooding was detected in at least {pct(dos_min)} of malicious windows at every tier. Spoofing by an attacker who jams the victim and continues its sequence numbers left no network evidence and was detected in {prng(spoof_ml)} of windows; FDI in {prng(fdi_le)} on light and energy sensors and almost never on noisy traffic counters; replay of a device's own past readings in {pct(tpr('medium', 'fog', 'replay'))}. These attacks call for authentication, redundant sensing and physical watermarking, not a different detector placement.
""")

# ------------------------------------------------------------------ protocol
w("protocol.tex", rf"""
For each scenario, models are trained on seeds {P['train'][0]}--{P['train'][-1]}, and each model's decision threshold is set to maximize F1 on the pooled validation seeds {P['val'][0]}--{P['val'][-1]}; thresholds are then fixed. Each run simulates {P['minutes']} minutes; the first 5 minutes only feed history, and attacks start after minute 25. Per-device neighbor and city references are learned on attack-free windows of the training seeds.

\paragraph{{Development and confirmatory seeds.}} The simulator, features and models were developed over several iterations using seeds 101--110 for evaluation; design changes were made after seeing those results (Section~\ref{{sec:history}}). The pipeline was then frozen, and all results in this paper come from ten \emph{{confirmatory}} test seeds ({P['test'][0]}--{P['test'][-1]}) per scenario that were simulated only after freezing. (A 40-minute smoke test of the small scenario touched two of these seeds to check that the scripts ran; its results were not used, and no code changed after it.)

\paragraph{{Metrics and statistics.}} We report true-positive rate (TPR), false-positive rate (FPR), precision, F1, macro-F1 over the four attack types, ROC-AUC and PR-AUC per test seed, and give means with 95\% percentile-bootstrap intervals over the ten seeds. Per-attack results use the positives of one attack type together with all negatives. Detectors are compared by paired differences on the same seeds; we report two-sided paired $t$-tests with Holm correction over the whole family of {S['family_size']} comparisons, and paired TOST equivalence tests with a margin of $\pm${S['eps']:.2f}, also Holm-corrected. Two detectors are called \emph{{equivalent}} only when the TOST test rejects, not merely when a difference test fails to. False alarms per hour are counted on three additional attack-free runs of the medium area.
""")

# ------------------------------------------------------------------ results
def stat_row(sc, a, b, m="f1"):
    r = st[(sc, a, b, m)]
    nm = lambda x: {"fog_net": "fog (network only)", "cloud_mlp": "cloud (MLP)"}.get(x, x)
    eq = "yes" if r["equivalent"] else "no"
    return f"{sc.capitalize()} & {nm(a)} $-$ {nm(b)} & {r['diff']:+.3f} & [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] & {pv(r['p_holm'])} & {eq}\\\\"


stat_rows = "\n".join(stat_row(sc, a, b) for sc in SC for a, b in (("hybrid", "fog"), ("cloud", "fog"), ("cloud_mlp", "cloud"), ("fog", "fog_net"), ("fog", "rules")))
auc_rows = "\n".join(stat_row(sc, a, "fog", m) for sc in SC for a in ("hybrid", "cloud") for m in ("roc_auc",))

hist_rows = "\n".join(f"{h['tag']} & {h['seeds']} & {h['fog']:.3f} & {h['cloud']:.3f} & {h['hybrid']:.3f} & {h['phy']:.2f} & {h['spoof']:.2f} & {h['fdi']:.2f}\\\\" for h in HIST)

w("results.tex", rf"""
\subsection{{Overall detection}}
Table~\ref{{tab:main}} gives detection on the confirmatory test seeds. In all three scenarios the fog, cloud and hybrid detectors reached similar F1 ({rng([f1(sc, t) for sc in SC for t in ML])}); the largest mean difference between any of them and the fog was {max_abs_ml:.3f}. Table~\ref{{tab:stats}} gives the paired comparisons. The hybrid was equivalent to the fog within $\pm${S['eps']:.2f} F1 in {n_eq_hf} of three scenarios. The cloud was equivalent to the fog in {n_eq_cf} ({', '.join(eq_cf_sc) if eq_cf_sc else 'none'}); in the other scenarios its interval was too wide to show equivalence, and no difference survived Holm correction. Small differences can be statistically detectable without being practically relevant: in the corridor the hybrid's {st[('corridor', 'hybrid', 'fog', 'f1')]['diff']:+.3f} F1 over the fog was significant after correction ($p$={pv(st[('corridor', 'hybrid', 'fog', 'f1')]['p_holm'])}) and also inside the equivalence margin. The hybrid ranked windows better than the fog in every scenario (ROC-AUC {rng(roc_gain, '{:+.3f}')}; Table~\ref{{tab:stats}}), but at the operating threshold this did not translate into higher F1.

Fog improved on the percentile-rule baseline by {rng(rules_gap, '{:.3f}')} F1 and on its own network-only variant by {rng(net_gap, '{:.3f}')}. The edge detector, which sees only the device's own stream, reached F1 {rng([f1(sc, 'edge') for sc in SC])} with precision {rng([met(sc, 'edge', 'precision') for sc in SC])} and the lowest recall. Recall is limited by attack type rather than placement: replay, FDI and spoofing make up {pct(share_rf)} of malicious windows in the medium area, and Section~\ref{{sec:attackres}} shows that most of them leave no evidence that any tier can see.

\gen{{table_main.tex}}

\begin{{table}}[t]\centering\small
\caption{{Paired differences on the same 10 test seeds: mean, 95\% bootstrap interval, Holm-adjusted two-sided $p$ (family of {S['family_size']} tests), and whether a Holm-adjusted paired TOST test shows equivalence within $\pm${S['eps']:.2f}. Upper block: F1; lower block: ROC-AUC.}}\label{{tab:stats}}
\begin{{tabular}}{{llrrrc}}\toprule
Scenario & Comparison & $\Delta$ & 95\% interval & $p_\text{{Holm}}$ & Equivalent\\\midrule
{stat_rows}
\midrule
{auc_rows}
\bottomrule\end{{tabular}}
\end{{table}}

\subsection{{Detection by attack type}}\label{{sec:attackres}}
Figure~\ref{{fig:attack}} and Table~\ref{{tab:attack}} break detection down by attack. \textbf{{Flooding}} was detected in {pct(dos_min)} or more of malicious windows by every tier, including the edge, because a flooding device sees its own send rate rise. \textbf{{Spoofing}} was detected in {prng(spoof_ml)} of windows at the fog and above and never at the edge. Because the attacker jams the victim, transmits on the victim's link and continues its sequence numbers, the gateway sees one well-formed stream, and the network-only fog variant detected {prng(spoof_net)} of spoofed windows. What remains is the content of the injected values. Table~\ref{{tab:breakdown}} shows that spoofing with biased values (medium intensity) was caught in {prng(sp['medium'])} of windows on light and energy sensors and spoofing with random in-range values (high) in {prng(sp['high'])}, while copying the victim's last overheard reading (low) was caught in {pct(max(sp['low']))} or fewer. \textbf{{FDI}} was detected in {pct(tpr('medium', 'fog', 'fdi'))} and \textbf{{replay}} in {pct(tpr('medium', 'fog', 'replay'))} of malicious windows by the fog in the medium area.

The network-only fog ablation detected flooding as well as the full detector and almost no FDI, replay or spoofing; the physical-only ablation did the reverse (Table~\ref{{tab:attack}}).

\begin{{figure}}[t]\centering
\includegraphics[width=\linewidth]{{figures/tpr_by_attack.pdf}}
\caption{{Share of malicious windows detected by attack type and detector, per scenario (mean over 10 test seeds; error bars are one standard deviation across seeds).}}\label{{fig:attack}}
\end{{figure}}

\gen{{table_attack.tex}}

\paragraph{{Which value attacks are detectable.}} Table~\ref{{tab:breakdown}} splits the physical-only fog detector's recall by sensor type and intensity. On light sensors and energy meters, FDI was detected in {prng(fdi_le)} of windows, rising with intensity, and replay in {prng(rep_le)}. On traffic counters, value attacks were detected in at most {pct(max(fdi_tr, rep_tr, sp_tr))} of windows at any intensity: a counter reports a 30\,s count of a few to a few dozen vehicles, so its benign window-to-window variation exceeds even a 40--60\% bias, and at the chosen threshold no per-window detector separated the two. Traffic counters are half of all devices, so this one sensor type bounds the achievable recall for value attacks.

\begin{{table}}[t]\centering\small
\caption{{Recall of the physical-only fog detector by attack, intensity and sensor type (medium urban area, 10 test seeds). Spoofing intensities: low = copy of the victim's last overheard reading; medium = that reading biased by +15--25\%; high = random values in the victim's normal range.}}\label{{tab:breakdown}}
\begin{{tabular}}{{llrrr}}\toprule
Attack & Intensity & Light & Energy & Traffic\\\midrule
{chr(10).join(f"{dict(fdi='FDI', replay='Replay', spoof='Spoofing')[a]} & {i} & {BP[(a, i, 'light')]:.2f} & {BP[(a, i, 'energy')]:.2f} & {BP[(a, i, 'traffic')]:.2f}\\\\" for a in ('fdi', 'replay', 'spoof') for i in INT)}
\bottomrule\end{{tabular}}
\end{{table}}

\subsection{{Latency, overhead, false alarms and compute}}
Table~\ref{{tab:ops}} reports operational costs for the medium area. Fog, cloud and hybrid alerted on about the same share of attacked devices ({rng([L[t]['detected'] for t in ML], '{:.2f}')}). The cloud's median time to first alert was {lat_b[30]:.0f}\,s with its default 30\,s batch, {lat_b[5]:.0f}\,s with 5\,s batches and {lat_b[0]:.0f}\,s when streaming, against {L['fog']['median_s']:.0f}\,s for the fog (Figure~\ref{{fig:latency}}): the cloud's delay comes from how it batches, not from the backhaul. For flooding the fog alerted within one window (median {LA['fog']['dos']['median_s']:.0f}\,s); for the FDI attacks it detected, the median was {LA['fog']['fdi']['median_s']:.0f}\,s. Streaming every reading to the cloud generated {O['cloud']:,.0f}\,B/s of traffic on the backhaul that exists only for detection, against {O['fog']:.0f}\,B/s of fog alerts and {O['hybrid']:,.0f}\,B/s for the hybrid's summaries and alerts --- a {ov_ch:.0f}-fold difference between cloud and hybrid at equal detection (Figure~\ref{{fig:overhead}}). If the readings are sent to the cloud anyway for other purposes, the cloud's incremental IDS traffic is close to zero; the comparison then reduces to latency, robustness and false alarms.

False alarms separated the detectors more than detection did. On attack-free runs of the medium area the fog raised {AL['fog']:.1f} false alarms per hour for the whole city, the rule baseline {AL['rules']:.1f}, the cloud {AL['cloud']:.1f}, the hybrid {AL['hybrid']:.1f} and the edge {AL['edge']:.1f}. During attack runs the false alarm rate was higher for every detector (about {fp_attack_h:.0f} per hour for the fog), because most false positives fall on benign devices next to an attack (for example, devices whose packets are dropped by a flooded queue). The forest-based fog, cloud and hybrid models took {rng([C[t]['us_per_window'] for t in ML], '{:.1f}')}\,$\mu$s per device-window and serialized to {rng([C[t]['model_kb'] / 1024 for t in ML], '{:.0f}')}\,MB; the edge tree took {C['edge']['us_per_window']:.2f}\,$\mu$s and {C['edge']['model_kb']:.0f}\,kB.

\gen{{table_ops.tex}}

\begin{{figure}}[t]\centering
\begin{{minipage}}{{0.49\linewidth}}\centering\includegraphics[width=\linewidth]{{figures/latency_cdf.pdf}}\caption{{Time from attack start to first alert, medium area (cloud: 30\,s batch). Curves end at the share of attacked devices detected.}}\label{{fig:latency}}\end{{minipage}}\hfill
\begin{{minipage}}{{0.49\linewidth}}\centering\includegraphics[width=\linewidth]{{figures/f1_vs_overhead.pdf}}\caption{{F1 against IDS traffic on the backhaul, medium area (95\% intervals over seeds).}}\label{{fig:overhead}}\end{{minipage}}
\end{{figure}}

\subsection{{Robustness to network degradation and sensor faults}}
With models trained at the moderate network level, the severe level (8\% link loss, 8\% backhaul loss, about four backhaul outages per hour) left the cloud without data for {pct(RB['severe']['cloud_missing'])} of device-windows and lowered its F1 from {RB['moderate']['detection']['cloud']['f1']['mean']:.3f} to {RB['severe']['detection']['cloud']['f1']['mean']:.3f}; fog and hybrid F1 changed by at most {max(abs(RB['severe']['detection'][t]['f1']['mean'] - RB['moderate']['detection'][t]['f1']['mean']) for t in ('fog', 'hybrid')):.3f} (Table~\ref{{tab:robust}}). The hybrid keeps deciding at the fog when cloud context is missing, which is why it stayed at the fog's level.

Sensor faults had a larger effect. Applied to messy runs (more noise, dropouts and stuck-at faults), models trained on clean runs lost {prng(list(loss.values()))} of their F1, mainly through more false positives (fog FPR {D['fog']['fpr']['mean']:.4f} on clean and {NZ['clean_trained']['fog']['fpr']['mean']:.4f} on messy runs). Re-choosing only the thresholds on messy validation runs, without retraining, restored F1 to {rng(recal)}, and retraining on messy runs to {rng(retr)}. The rule baseline ({NZ['clean_trained']['rules']['f1']['mean']:.2f}) and the edge tree ({NZ['clean_trained']['edge']['f1']['mean']:.2f}) were unaffected.

\gen{{table_robust.tex}}

\subsection{{Ablations}}
Removing the edge score or the cloud context from the hybrid changed F1 by at most {max(abs(f1(sc, 'hybrid') - f1(sc, k)) for sc in SC for k in ('hybrid_noedge', 'hybrid_noctx')):.3f} in any scenario (Table~\ref{{tab:ablation}}). Replacing the cloud's random forest by a multilayer perceptron lowered cloud F1 by {rng(mlp_gap, '{:.3f}')}: with a different model family at the cloud, a placement comparison would have attributed part of that gap to placement.

\gen{{table_ablation.tex}}

\subsection{{Development history}}\label{{sec:history}}
Table~\ref{{tab:history}} lists the three versions of the pipeline. In v0, physical features entered the models in raw units and without the sensor type, so noisy traffic counters masked the informative light and energy sensors (physical-only F1 {h0['phy']:.2f}). v1 added per-device scaling learned on training seeds and the sensor type. v2 made the spoofing attacker transmit on the victim's link with jamming and continued sequence numbers (in v0 and v1 it used its own link, which made spoofing nearly trivial to detect), gave the cloud the same model family as the fog and a city-wide feature, cross-fitted the hybrid's edge scores, set replay offsets by intensity and removed unused timestamp jitter. Each change was made after looking at results on development seeds. The ranking of fog, cloud and hybrid changed between versions by amounts of the order of 0.01--0.02 F1, which is why we report only differences that hold on confirmatory seeds and treat smaller ones as ties.

\begin{{table}}[t]\centering\small
\caption{{Development history, medium urban area: F1 of the fog, cloud and hybrid detectors, F1 of the physical-only fog detector, and fog TPR for spoofing and FDI. v0 and v1 were evaluated on development seeds; v2 is the frozen pipeline on confirmatory seeds. Result files of every version are in the repository.}}\label{{tab:history}}
\begin{{tabular}}{{llrrrrrr}}\toprule
Version & Seeds & Fog & Cloud & Hybrid & Fog, physical & Spoof TPR & FDI TPR\\\midrule
{hist_rows}
\bottomrule\end{{tabular}}
\end{{table}}
""")

# ------------------------------------------------------------------ discussion
w("discussion.tex", rf"""
\paragraph{{Observability decides detection; placement decides cost.}} Each attack class was detected by the tiers that observe its evidence and missed by the others. Flooding changes the attacker's own send rate, so even the edge saw it. FDI and value-changing spoofing are visible only as disagreement between neighboring sensors, which needs at least the fog's district view. With the same model family at every tier, giving a detector more history (cloud), a city-wide view (cloud) or more inputs (hybrid) left F1 within a few hundredths of the fog's. What placement did change was cost: backhaul traffic, latency (driven by the cloud's batching), robustness to backhaul loss, and false alarms. For deployments resembling our scenarios this suggests the gateway as the primary decision point; a hybrid that adds cloud context to fog decisions if the false alarm burden matters ({AL['fog']:.0f} against {AL['hybrid']:.0f} per hour here, for {O['hybrid']:,.0f}\,B/s of summaries); and the cloud for forensics and retraining, streaming if it must alert.

\paragraph{{Easy spoofing is an artifact of an easy attacker.}} In v1, where the attacker transmitted on its own link, spoofing was detected in {pct(h1['spoof'])} of windows from link mismatch and duplicate sequence numbers. An attacker who jams the victim and continues its sequence numbers removes both signals, and detection fell to {pct(h2['spoof'])}. Spoofing then becomes a data-integrity problem: it is caught when the injected values disagree with neighbors and not when they copy the truth. A copying attacker does no immediate harm, but it holds the device's identity for later manipulation. Reliable detection needs per-packet authentication or radio-level evidence such as signal strength \citep{{chen2010identity}}, which our simulator does not model. Spoofing results from simulators or testbeds in which the attacker does not suppress the victim should be read as upper bounds.

\paragraph{{Physical consistency is redundancy.}} FDI detection here is detection of disagreement with redundant neighbors. It worked where neighboring sensors measure nearly the same quantity with little noise (light, energy) and not where they do not (traffic counts). Designers who want FDI detection on such sensors need redundant, lower-noise measurements of the same quantity, or a process model whose residuals are tighter than the bias they want to detect \citep{{giraldo2018survey,urbina2016stealthy}}.

\paragraph{{Replay needs an active defense.}} A reading replayed from minutes earlier differs from the truth only by how much the world has changed since, so passive detectors catch replay only when conditions changed quickly. Because compromised firmware (A1) produces fresh sequence numbers, timestamps and signatures, message freshness does not help either. The defense is physical watermarking \citep{{mo2015watermark,satchidanandan2017dynamic}}: the lighting controller adds a small secret dimming pattern to each lamp, and a light sensor whose readings do not reflect it is reporting something other than the present. Replay by an on-path attacker, which we did not model, is stopped by authenticated freshness. In neither case does detector placement help.

\paragraph{{Most of the cost of sensor faults was a threshold problem.}} Clean-trained detectors lost much of their F1 on faulty sensors, but re-choosing thresholds on a small set of messy validation runs recovered most of it without retraining. This is a concrete instance of the distribution-shift pitfall described by \citet{{arp2022dos}}. In operation, it argues for periodically recalibrating thresholds on recent benign data and for training on degraded conditions, which simulation makes cheap.
""")

# ------------------------------------------------------------------ limitations
w("limitations.tex", rf"""
The physical models are deliberately simple: Poisson traffic, a sinusoidal daylight profile and a linear lighting load. They produce correlated, noisy time series with daily structure, but they are not calibrated to any real city, and the absolute detection rates in this paper should not be read as field performance. Links are modeled by independent loss and lognormal delay, not by a radio channel or a MAC protocol, so radio-level evidence (signal strength, jamming detection) is absent; the spoofing attacker is assumed to jam perfectly and to overhear the victim's readings. Attackers are not adaptive: no attacker shapes its manipulation to stay below a known detector, which \citet{{urbina2016stealthy}} show is possible, so recall for value attacks is optimistic against such an attacker. The edge monitor is assumed to be outside the compromised firmware. Each scenario is trained and tested on the same topology, with one window length (10\,s) and one labeling rule (at least half-window overlap); we did not sweep them. Model hyperparameters were set once for all tiers and not tuned. Ten seeds per scenario resolve F1 differences of about 0.01--0.02, and false alarms per hour come from three attack-free runs of one scenario. The latency model treats computation time as negligible. All of these are parameters of the released code.
""")

# ------------------------------------------------------------------ conclusion
w("conclusion.tex", rf"""
PyCPS-IDS makes it possible to ask where intrusion detection should run in a smart-city IoT network and to answer with measured detection, latency, overhead and false alarms instead of assumptions. In our scenarios, with the same model at every tier, fog, cloud and hybrid detectors detected attacks equally well within a few hundredths of F1. They differed in cost: the cloud in backhaul traffic, batching latency and sensitivity to backhaul loss, the fog in false alarms, which the hybrid's longer context reduced about {AL['fog'] / max(AL['hybrid'], 0.1):.0f}-fold. What limited detection was observability. Flooding was almost always caught; spoofing by an attacker who suppresses the victim, FDI on noisy sensors and replay mostly were not, because they leave no evidence at any tier. Those attacks call for authentication, redundant sensing and physical watermarking rather than for moving the detector. Next steps are adaptive attackers, a radio-level link model, transfer across city topologies, and an implementation of watermark-based replay detection in the simulator.
""")

# ------------------------------------------------------------------ availability
w("availability.tex", rf"""
The simulator, experiment scripts, result files of every pipeline version (v0, v1 and the confirmatory v2), and the scripts that generate every table, figure and number in this paper are released under the MIT license at \url{{{REPO_URL}}}. \texttt{{experiments/simulate\_all.py}}, \texttt{{experiments/evaluate.py}}, \texttt{{experiments/breakdown.py}} and \texttt{{experiments/stats.py}} reproduce all results (about 45 minutes on two CPU cores); \texttt{{paper/make\_assets.py}} and \texttt{{paper/make\_text.py}} regenerate the tables, figures and number-bearing text. An earlier version of this work, with a different simulator and without the confirmatory protocol, was submitted to a journal in 2026 and posted as a preprint on ResearchGate; this paper supersedes it.
""")
print("text written")

"""Generate every table and figure of the paper from config.py and results/*.json|csv. No number is typed by hand."""
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from pycps_ids.config import SCENARIOS, NET_LEVELS, NOISE_LEVELS, ATTACK_SPECS, WINDOW_S
GEN = os.path.join(HERE, "generated"); FIG = os.path.join(HERE, "figures")
os.makedirs(GEN, exist_ok=True); os.makedirs(FIG, exist_ok=True)
R = json.load(open(os.path.join(ROOT, "results", "results.json")))
for _sc in ("small", "corridor", "medium"):            # the default cloud batch is 30 s
    R[_sc]["latency"]["cloud"] = R[_sc]["latency"]["cloud_b30"]
TIERS = ["rules", "edge", "fog", "cloud", "hybrid"]
NAME = dict(rules="Rules", edge="Edge", fog="Fog", cloud="Cloud", hybrid="Hybrid", fog_net="Fog, network only",
            fog_phy="Fog, physical only", cloud_mlp="Cloud, MLP", hybrid_noctx="Hybrid, no cloud context", hybrid_noedge="Hybrid, no edge score")
SC = ["small", "corridor", "medium"]
SCN = dict(small="Small district", corridor="Critical corridor", medium="Medium urban area")
ATK = ["dos", "spoof", "fdi", "replay"]; ATKN = dict(dos="DoS", spoof="Spoofing", fdi="FDI", replay="Replay")
COL = dict(rules="#8c8c8c", edge="#e69f00", fog="#0072b2", cloud="#009e73", hybrid="#cc3311")


def w(name, s):
    open(os.path.join(GEN, name), "w").write(s.strip() + "\n")


def f2(x): return f"{x:.2f}"
def f3(x): return f"{x:.3f}"
def pm(d, k, fmt=f2):
    m = d[k]["mean"]; lo, hi = d[k]["ci"]
    return f"{fmt(m)} \\scriptsize{{[{fmt(max(lo, 0))}, {fmt(min(hi, 1))}]}}"


# ------------------------------------------------------------------ design table (from config)
def design_table():
    rows = "\n".join(f"{SCN[k]} & {s.n_intersections} & {s.n_devices} & {s.n_gateways} \\\\" for k, s in
                     [(k, SCENARIOS[k]) for k in SC])
    nets = "\n".join(f"{n.capitalize()} & {v.link_delay_ms[0]}--{v.link_delay_ms[1]} & {100*v.link_loss:g} & "
                     f"{v.backhaul_delay_ms[0]}--{v.backhaul_delay_ms[1]} & {100*v.backhaul_loss:g} & {v.outage_rate_per_h:g} \\\\"
                     for n, v in NET_LEVELS.items())
    noise = "\n".join(f"{n.capitalize()} & {100*v.sigma[0]:g}--{100*v.sigma[1]:g} & {100*v.dropout:g} & {v.stuck_rate_per_h:g} & "
                      f"{v.stuck_s[0]}--{v.stuck_s[1]} \\\\" for n, v in NOISE_LEVELS.items())
    w("design_table.tex", rf"""
\begin{{table}}[t]\centering\small\setlength{{\tabcolsep}}{{5pt}}
\caption{{Simulation scenarios, network levels and sensor noise levels (values from \texttt{{pycps\_ids/config.py}}). Runs last 90 simulated minutes; features use {WINDOW_S:g}\,s windows. The moderate network level is used unless stated otherwise.}}\label{{tab:design}}
\begin{{tabular}}{{lrrr}}\toprule
Scenario & Intersections & Devices & Gateways\\\midrule
{rows}
\bottomrule\end{{tabular}}\\[6pt]
\begin{{tabular}}{{lrrrrr}}\toprule
Network level & Link delay (ms) & Link loss (\%) & Backhaul delay (ms) & Backhaul loss (\%) & Outages/h\\\midrule
{nets}
\bottomrule\end{{tabular}}\\[6pt]
\begin{{tabular}}{{lrrrr}}\toprule
Noise level & Reading noise (\%) & Dropouts (\%) & Stuck-at faults/device-h & Stuck for (s)\\\midrule
{noise}
\bottomrule\end{{tabular}}
\end{{table}}""")


def features_table():
    w("features_table.tex", r"""
\begin{table}[t]\centering\small
\caption{Features per device and 10\,s window, by the tier that can compute them.}\label{tab:features}
\begin{tabularx}{\linewidth}{lX}\toprule
Tier & Features\\\midrule
Edge & own send rate / expected rate; level of own values vs.\ own last 2\,min ($z$-score); jump from previous window; variability ratio\\
Fog (network) & received count / expected; duplicate sequence numbers; out-of-order packets; sequence gaps; distinct ingress links; share of packets on an unregistered link; inter-arrival coefficient of variation; gateway queue length; queue drops\\
Fog (physical) & $z$-score vs.\ own last 2\,min; jump; variability ratio; log-ratio to the median of same-type neighbors at the intersection, as a robust $z$-score against the median and MAD learned on attack-free training windows (neighbor residual)\\
Cloud & fog network and physical features recomputed from packets that survived the backhaul (no queue length or drops); 10\,min self history; 60\,s means of neighbor residual, duplicates and link mismatch; missing-data flag; deviation from the city-wide median of the same sensor type (all districts)\\
Hybrid & fog features + edge model score + cloud context for the previous window (10\,min $z$-score, 60\,s neighbor residual, duplicates and link mismatch, missing flag), computed from fog summaries\\
All tiers & sensor type (traffic, light, energy), from the device registry\\
\bottomrule\end{tabularx}
\end{table}""")


# ------------------------------------------------------------------ results tables
def main_table():
    lines = []
    for sc in SC:
        det = R[sc]["detection"]
        lines.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{SCN[sc]}}} ({R[sc]['positives']:,} malicious of {R[sc]['n_test_windows']:,} test device-windows)}}\\")
        for t in TIERS:
            d = det[t]
            lines.append(f"{NAME[t]} & {pm(d,'tpr')} & {pm(d,'fpr',f3)} & {pm(d,'precision')} & {pm(d,'f1')} & {f2(d['roc_auc']['mean'])} & {f2(d['pr_auc']['mean'])}\\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    return rf"""
\begin{{table}}[t]\centering\small
\caption{{Detection on held-out test seeds (moderate network, clean sensors). Means over the 10 confirmatory test seeds (201--210) with 95\% bootstrap intervals in brackets. Thresholds were fixed on validation seeds 5--6.}}\label{{tab:main}}
\begin{{tabular}}{{lrrrrrr}}\toprule
Detector & TPR & FPR & Precision & F1 & ROC-AUC & PR-AUC\\\midrule
{chr(10).join(lines)}
\end{{tabular}}
\end{{table}}"""


def attack_table():
    sc = "medium"; pa = R[sc]["per_attack"]
    head = " & ".join(ATKN[a] for a in ATK)
    rows = []
    for t in TIERS + ["fog_net", "fog_phy"]:
        cells = []
        for a in ATK:
            v = pa[t][a]; cells.append(f"{v['tpr']:.2f}")
        rows.append(f"{NAME[t]} & " + " & ".join(cells) + r"\\")
    pos = R[sc]["pos_by_attack"]
    npos = " & ".join(f"{pos.get(a,0):,}" for a in ATK)
    return rf"""
\begin{{table}}[t]\centering\small
\caption{{Share of malicious device-windows detected (TPR) by attack type, medium urban area, mean over 10 test seeds. The last two rows are fog ablations.}}\label{{tab:attack}}
\begin{{tabular}}{{lrrrr}}\toprule
Detector & {head}\\\midrule
{chr(10).join(rows)}\midrule
Malicious windows & {npos}\\
\bottomrule\end{{tabular}}
\end{{table}}"""


def ops_table():
    sc = "medium"; L = R[sc]["latency"]; O = R[sc]["overhead_Bps"]; C = R[sc]["compute"]; A = R[sc]["alarms_per_hour_attack_free"]
    rows = []
    for t in TIERS:
        rows.append(f"{NAME[t]} & {100*L[t]['detected']:.0f}\\% & {L[t]['median_s']:.1f} & {L[t]['p90_s']:.1f} & {O[t]:,.1f} & {A[t]:.1f} & {C[t]['us_per_window']:.2f} & {C[t]['model_kb']:,.0f}\\\\")
        if t == "cloud":
            for b in (5, 0):
                lb = L[f"cloud_b{b}"]
                rows.append(f"\\quad batch {b}\\,s{' (streaming)' if b == 0 else ''} & {100*lb['detected']:.0f}\\% & {lb['median_s']:.1f} & {lb['p90_s']:.1f} & & & & \\\\")
    return rf"""
\begin{{table}}[t]\centering\small
\caption{{Operational cost, medium urban area (10 test seeds). \emph{{Attacked devices detected}}: share of (episode, target) pairs with at least one alert during the attack. Latency is from attack start to the first alert, over detected pairs. Backhaul overhead is IDS-related traffic between gateways and cloud for the whole city. \emph{{False alarms/h}}: alerts per hour for the whole city on three attack-free runs. The cloud row uses a 30\,s batch; the indented rows repeat its latency for 5\,s batches and streaming. Inference time is per device-window on one CPU core (batch prediction); model size is the serialized size, not run-time memory.}}\label{{tab:ops}}
\footnotesize\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{lrrrrrrr}}\toprule
 & Attacked devices & \multicolumn{{2}}{{c}}{{Latency (s)}} & Backhaul & False & Inference & Model\\
Detector & detected & median & 90th pct. & (B/s) & alarms/h & ($\mu$s/window) & (kB)\\\midrule
{chr(10).join(rows)}
\bottomrule\end{{tabular}}
\end{{table}}"""


def robust_table():
    rb = R["medium"]["robustness"]; nz = R["medium"]["noise"]
    rows = []
    for t in TIERS:
        cells = [f"{rb[n]['detection'][t]['f1']['mean']:.2f}" for n in ("mild", "moderate", "severe")]
        cells += [f"{nz[k][t]['f1']['mean']:.2f}" for k in ("clean_trained", "clean_trained_recalibrated", "messy_trained")]
        rows.append(f"{NAME[t]} & " + " & ".join(cells) + r"\\")
    miss = " & ".join(f"{100*rb[n]['cloud_missing']:.1f}\\%" for n in ("mild", "moderate", "severe"))
    return rf"""
\begin{{table}}[t]\centering\small
\caption{{F1 in the medium urban area under network degradation (models trained at the moderate level) and under messy sensors: clean-trained models; the same models with thresholds re-chosen on messy validation runs (\emph{{recalibrated}}); and models retrained on messy runs. Mean over 10 test seeds.}}\label{{tab:robust}}
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{lrrrrrr}}\toprule
 & \multicolumn{{3}}{{c}}{{Network level}} & \multicolumn{{3}}{{c}}{{Messy sensors}}\\\cmidrule(lr){{2-4}}\cmidrule(lr){{5-7}}
Detector & Mild & Moderate & Severe & clean-trained & recalibrated & messy-trained\\\midrule
{chr(10).join(rows)}\midrule
No cloud data & {miss} & & & \\
\bottomrule\end{{tabular}}
\end{{table}}"""


def ablation_table():
    rows = []
    for t in ["fog", "fog_net", "fog_phy", "cloud", "cloud_mlp", "hybrid", "hybrid_noedge", "hybrid_noctx"]:
        rows.append(f"{NAME[t]} & " + " & ".join(f"{R[sc]['detection'][t]['f1']['mean']:.2f}" for sc in SC) + r"\\")
    return rf"""
\begin{{table}}[t]\centering\small
\caption{{Ablations: F1 per scenario (mean over 10 test seeds).}}\label{{tab:ablation}}
\begin{{tabular}}{{lrrr}}\toprule
Detector & Small & Corridor & Medium\\\midrule
{chr(10).join(rows)}
\bottomrule\end{{tabular}}
\end{{table}}"""


# ------------------------------------------------------------------ figures (from csv)
def figures():
    pa = pd.read_csv(os.path.join(ROOT, "results", "per_attack.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), sharey=True)
    for ax, sc in zip(axes, SC):
        d = pa[(pa.scenario == sc) & pa.tier.isin(TIERS)]
        x = np.arange(len(ATK)); bw = 0.16
        for i, t in enumerate(TIERS):
            g = d[d.tier == t].groupby("attack").tpr
            m = g.mean().reindex(ATK); s = g.std().reindex(ATK)
            ax.bar(x + (i - 2) * bw, m.values, bw, yerr=s.values, color=COL[t], label=NAME[t], capsize=1.5, error_kw=dict(lw=0.6))
        ax.set_xticks(x); ax.set_xticklabels([ATKN[a] for a in ATK]); ax.set_title(SCN[sc], fontsize=10)
        ax.set_ylim(0, 1.05); ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("TPR (malicious windows detected)")
    axes[-1].legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "tpr_by_attack.pdf")); plt.close(fig)

    lat = pd.read_csv(os.path.join(ROOT, "results", "latency.csv")).replace({"tier": {"cloud_b30": "cloud"}})
    d = lat[(lat.scenario == "medium") & lat.tier.isin(TIERS) & (lat.detected == 1)]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for t in TIERS:
        x = np.sort(d[d.tier == t].latency.values)
        if len(x): ax.step(x, np.arange(1, len(x) + 1) / len(lat[(lat.scenario == "medium") & (lat.tier == t)]), where="post", color=COL[t], label=NAME[t])
    ax.set_xscale("log"); ax.set_xlabel("Time from attack start to first alert (s)"); ax.set_ylabel("Share of attacked devices")
    ax.grid(alpha=0.3); ax.legend(fontsize=8, frameon=False); fig.tight_layout()
    fig.savefig(os.path.join(FIG, "latency_cdf.pdf")); plt.close(fig)

    ps = pd.read_csv(os.path.join(ROOT, "results", "per_seed.csv"))
    O = R["medium"]["overhead_Bps"]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for t in TIERS:
        f1 = ps[(ps.scenario == "medium") & (ps.tier == t)].f1
        ax.errorbar(O[t], f1.mean(), yerr=1.96 * f1.std() / np.sqrt(len(f1)), fmt="o", color=COL[t], capsize=3)
        ax.annotate(NAME[t], (O[t], f1.mean()), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("IDS traffic on the backhaul (B/s, log scale)"); ax.set_ylabel("F1 (medium, test seeds)")
    ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(os.path.join(FIG, "f1_vs_overhead.pdf")); plt.close(fig)


if __name__ == "__main__":
    design_table(); features_table()
    w("table_main.tex", main_table()); w("table_attack.tex", attack_table()); w("table_ops.tex", ops_table())
    w("table_robust.tex", robust_table()); w("table_ablation.tex", ablation_table())
    figures()
    print("generated:", sorted(os.listdir(GEN)), sorted(os.listdir(FIG)))

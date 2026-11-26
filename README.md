# PyCPS-IDS

A Python discrete-event simulator for evaluating **where** intrusion detection should run in a smart-city IoT
network: on the device (edge), at the district gateway (fog), in the cloud, or across tiers (hybrid).

The simulator couples urban physical processes (traffic, ambient light, adaptive street lighting, energy) with
devices, lossy wireless links, finite gateway queues and a lossy backhaul, and records separately what the device,
the gateway and the cloud can each observe. Four attack classes are injected with ground-truth labels at three
intensities, under an explicit threat model: DoS flooding, spoofing (attacker jams the victim and transmits on its
link with continued sequence numbers), replay of a device's own past readings, and false data injection.

Paper: *Observability, Not Placement: A PyCPS-IDS Simulation Study of Edge, Fog, Cloud and Hybrid Intrusion
Detection in Smart-City IoT* (Aljumaily, Abd, Alseelawi). LaTeX source in `paper/`.

**Main findings (10 confirmatory seeds per scenario):** with the same random forest at every tier, fog, cloud and
hybrid detection are equivalent within ±0.02 F1; placement changes backhaul traffic, latency, robustness to backhaul
loss and false alarms, not detection. Flooding is almost always detected; spoofing by a victim-suppressing attacker,
FDI on noisy sensors and replay mostly are not, because no tier observes evidence of them.

## Quick start
```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests          # ~15 s
python3 experiments/simulate_all.py --quick     # small scenario, 40 min runs, development seeds -> results_quick/
python3 experiments/evaluate.py --quick
python3 experiments/stats.py --quick
```
Quick mode writes only to `results_quick/` and never touches `results/`.

## Reproduce the paper (about 45 min on 2 cores, ~1 GB cache)
```bash
python3 experiments/simulate_all.py   # 3 scenarios x (4 train + 2 val + 10 test seeds) + network, noise and attack-free runs
python3 experiments/evaluate.py       # fits every tier, writes results/results.json and results/*.csv
python3 experiments/breakdown.py      # recall by attack x intensity x sensor type -> results/breakdown.json
python3 experiments/stats.py          # paired tests, Holm correction, TOST equivalence -> results/stats.json
cd paper
python3 make_assets.py                # tables and figures from the result files
python3 make_text.py                  # title, abstract and every number-bearing paragraph from the result files
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Seeds and versions
| Seeds | Use |
|---|---|
| 1-4 | training |
| 5-6 | validation (thresholds) |
| 101-110 | development (used while building the pipeline; quick mode) |
| 201-210 | confirmatory test, simulated only after the pipeline was frozen |
| 301-303 | attack-free runs (false alarms per hour) |

`results/` holds the confirmatory results (v2). `results_dev/` (v1) and `results_v0/` (v0) keep the earlier
development results reported in the paper's development-history table.

## Layout
| Path | Contents |
|---|---|
| `pycps_ids/config.py` | every scenario, network, noise and attack parameter |
| `pycps_ids/simulate.py` | physics on a 1 s grid; SimPy devices, links, gateway queues, backhaul; attacks |
| `pycps_ids/features.py` | per-tier feature extraction from each tier's own log; labels |
| `pycps_ids/ids.py` | rules, edge, fog, cloud and hybrid detectors; latency, overhead and compute metrics |
| `experiments/` | simulation plan, evaluation, breakdown and statistics |
| `tests/` | unit tests of the simulator and features |
| `paper/` | LaTeX source and the generators of every table, figure and number |

## Citation
See `CITATION.cff`.

## License
MIT

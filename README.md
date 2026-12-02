# Flow matching for visual world models

Does fine-tuning LeWM with Flow-JEPA improve goal-reaching and state forecasts? This repository contains the poster experiment on **five MMBench2 XL PointMaze layouts**, each in original and video-on-walls appearances, and **two-joint Reacher-hard with the goal marker hidden**. All five model families use training seed 0. The repository includes the archived measurements, poster figures, case definitions and an independent implementation of the training and evaluation workflow.

## Closed-loop success

Every model planned on the same 60 held-out cases per condition using latent-distance CEM. Each maze column combines five layouts, or 300 cases. [Per-layout results and goal progress](results/tables/planning.csv)

| Model | Original mazes | Video-wall mazes | Hidden Reacher |
|---|---:|---:|---:|
| Flow-JEPA | 2/300 (0.7%) | 3/300 (1.0%) | 26/60 (43.3%) |
| LeWM | 209/300 (69.7%) | 18/300 (6.0%) | 1/60 (1.7%) |
| DINO-WM | 124/300 (41.3%) | 95/300 (31.7%) | 49/60 (81.7%) |
| Temporal straightening | 172/300 (57.3%) | 101/300 (33.7%) | 56/60 (93.3%) |
| TD-MPC2 | 103/300 (34.3%) | 95/300 (31.7%) | 38/60 (63.3%) |

Flow-JEPA improved hidden-Reacher success over its epoch-20 LeWM initialization by 25 cases and reached fewer goals on both maze appearances. On the open-loop probes, DINO-WM had the lowest +15 original-maze position error and Reacher fingertip error, TD-MPC2 the lowest wall-maze position error, and TS the lowest Reacher joint-angle error. All Reacher evaluation images hide the marker. DINO-WM, TS and TD-MPC2 trained on the original visible-marker recordings. LeWM and Flow-JEPA trained on hidden-marker recordings. [Probe table](results/tables/state-probes-poster.csv) · [Checkpoint identities and training views](results/tables/checkpoints.csv)

## Use the results

Clone with Git LFS installed to fetch the PNG panels and full-size assets. From the repository root, the report command needs only Python 3.12 or newer.

```bash
git lfs install
git clone https://github.com/yinuoenochwang/flow-matching-wm-project.git
cd flow-matching-wm-project
git lfs pull
python -m poster.report --verify
```

- [22 full-resolution PNG panels](results/panels/) and [440 native tiles](results/native-tiles/) show Flow-JEPA, LeWM, TS, TD-MPC2 and ground truth at 0, 5, 10 and 15 actions. [Image index and checksums](results/tables/panels.csv)
- [Physical-state forecast errors](results/tables/state-probes-per-layout.csv) and [controls](results/tables/state-probes-full.csv) cover all 55 model–condition pairs. [Printable probe table](results/figures/state-probe-table.png)
- [Planning results by case](results/tables/planning-by-case.csv) contain success, executed actions, initial and final distance, and goal progress. The main comparison uses rows with `mode=latent`. The tables also retain historical TD-MPC2 reward and policy objectives.

## Reproduce an experiment

1. [Install the environment and prepare MMBench2 XL](docs/data.md). This covers the pinned source data, frame and action alignment, both maze appearances and the Reacher renderer.
2. [Train or import checkpoints](docs/training.md). The Flow-JEPA command takes its initialization from LeWM trained on the matching task and appearance.
3. [Run planning, state probes or visual forecasts](docs/evaluation.md). Test cases, goal states, planner seeds, readout-fit frame IDs and RGB fingerprints are in [protocol](protocol/).
4. [Cite the model papers and dataset](REFERENCES.md). The [BibTeX file](references.bib) and [software provenance](docs/provenance.md) accompany the results.

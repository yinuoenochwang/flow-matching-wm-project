# Evaluate a frozen world model

The primary measurements are closed-loop planning success and open-loop physical-state prediction error. Both use training seed 0 and the fixed 60-case test bank for each condition. Banks and readout frame indices are committed here, so two models can be compared on identical trials. [Case definitions](../protocol/banks/) · [Readout splits](../protocol/frames/)

## Closed-loop planning

```bash
python -m poster.evaluate plan hidden reacher-hard flow_jepa
python -m poster.evaluate plan hidden reacher-hard lewm
python -m poster.evaluate plan walls og-point-circle tdmpc2
```

The planner receives the current pixels and a saved goal image. Every replan draws 300 candidate sequences, selects 30 elites and runs 30 CEM iterations. The latent objective scores predicted terminal distance to the encoded goal. Lookahead is three model steps (15 recorded actions), execution is one model step (up to five actions), and the recorded-action budget is 100. Success ends a trial early. The maze budget runs from recorded start to final frame. On Reacher the recorded start and goal are 100 actions apart. A change in the simulator state, seed, goal-image pixels or checkpoint changes the meaning of a comparison. The runner checks start and goal pixels against the original archived frames.

| Task | Success | Progress distances |
|---|---|---|
| PointMaze | Agent XY distance to target ≤ 1 native maze unit | Euclidean XY in maze units, which is 20 times the normalized XY distance |
| Two-joint Reacher-hard | Wrapped joint-angle L2 < 0.2 rad **and** fingertip L2 < 0.05 m | Wrapped joint-angle L2 in rad and fingertip distance in cm |

Each case saves the executed action count, success and states at replan boundaries. Progress is 100 × (initial − final distance) / initial distance. Aggregate progress is the median case percentage over initially unsuccessful cases. Closest distance includes the starting state. The planning output goes to `$POSTER_WORK/evaluation/plan/test/<condition>/<task>/<family>/<checkpoint-sha>/`. Re-running the same command reuses complete cases. Add `--split validation` for the frozen validation bank. [CEM implementation](../poster/planning.py) · [Goal-progress implementation](../poster/progress.py) · [Published planning results](../results/tables/planning.csv)

The primary table uses the same latent-distance objective for TD-MPC2 as for the other families. The results also preserve 26 archived TD-MPC2 reward-only or policy/reward/value comparisons; those are supplemental.

## Physical-state probes

```bash
python -m poster.evaluate probe original og-point-arena dino
python -m poster.evaluate probe hidden reacher-hard flow_jepa
```

A separate linear ridge probe is fitted on 2,304 frames for each checkpoint. A disjoint set of 192 validation frames selects the penalty from 0.0001, 0.001, 0.01, 0.1 and 1. Each of the 60 held-out cases contributes four open-loop windows. After 10 recorded actions of context, the model rolls forward under the recorded actions. The 240 windows per condition have forecast origins 10, 35, 60 and 85. The code scores horizons +5, +10 and +15.

- Maze error is Euclidean agent-position error in native maze units. Each layout receives equal weight in the headline results.
- Reacher error is fingertip Euclidean distance in cm and mean absolute wrapped angular error in degrees, averaged over two joints. The linear fingertip readout can predict coordinates outside the physical workspace.
- Controls include the fitting-set mean, encoded future endpoint, unchanged current readout, unchanged true state and the paired alternative maze appearance. Individual model reports include the selected penalty and per-case mean errors. [Probe implementation](../poster/measure.py) · [Means and medians](../results/tables/state-probes-full.csv) · [Per-layout comparisons](../results/tables/state-probes-per-layout.csv)

## Forecast images

```bash
for model in flow_jepa lewm ts tdmpc2; do
  python -m poster.evaluate decode walls og-point-circle "$model"
done
python -m poster.panels walls og-point-circle
```

The two examples per condition are the first two initially unsuccessful test cases in bank order. After the same history, each model forecasts three steps under the same recorded actions. Flow-JEPA uses a single seeded sample. Each frozen model has its own radial-basis kernel ridge RGB readout, trained on the same 2,304 frames. Validation reconstruction at 56 × 56 selects the kernel width from 0.08, 0.3 and 1.2 with a 0.01 ridge penalty. The outputs are 224 × 224. Start shows an observed-latent reconstruction. +5, +10 and +15 show predicted latents. Ground truth shows the recorded RGB at each horizon. Pixel reconstruction quality and world-model accuracy both affect the figure. [Full archived panels](../results/panels/) · [Validation readout scores](../results/tables/pixel-readout-validation.csv)

The decoder saves native tiles under `$POSTER_WORK/evaluation/decode/test/`. The panel command places them side by side under `$POSTER_WORK/panels/`. The original poster PNGs retain their original captions and typography under `results/panels/`.

# Dataset and preparation

The poster used the XL snapshot `nicklashansen/wm-comp-internal-xl` at revision `85a97a03d44f949f9e504ae89d26f310d09dce92`. The public MMBench2 card describes the dataset family. Exact reproduction requires access to the pinned revision or a copy of its original file tree. The repo contains file inventories and checksums, episode and case definitions, readout frame IDs and derived poster figures. Training pixels, raw trajectories, video clips and model weights are external inputs. [MMBench2 dataset card](https://huggingface.co/datasets/nicklashansen/mmbench2) · [XL file inventories](../protocol/download/) · [Dataset paper](https://arxiv.org/abs/2606.27326)

## Set up a checkout

Use Python 3.12 and install a CUDA-compatible PyTorch/torchvision pair for training and planning. Install MuJoCo EGL support for headless rendering. On a cluster, run model, dataset and rendering commands inside a compute allocation. An editable install keeps the bundled protocol files and results next to the package.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[experiment]'
export POSTER_WORK="$PWD/work"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
```

The [recorded dependency versions](environment.json) identify the numerical and rendering stack used by the original campaign. The data reader verifies file sizes and LFS object hashes. If the Hub requires authentication, use an account granted access to this dataset. An existing download can be used offline by passing `--raw-root /path/to/xl/raw`.

## Prepare the six physical tasks

```bash
for task in og-point-arena og-point-bottleneck og-point-circle og-point-maze og-point-spiral reacher-hard; do
  python -m poster.prepare original "$task"
done
python -m poster.prepare videos
for task in og-point-arena og-point-bottleneck og-point-circle og-point-maze og-point-spiral; do
  python -m poster.prepare walls "$task"
done
python -m poster.prepare hidden reacher-hard
```

The original Reacher images are needed to reconstruct the hidden view and to train the three baselines that originally saw the marker. All Reacher planning and probe evaluations use the hidden view. Prepare both maze appearances before running a maze state probe because its controls include the paired alternate appearance.

On disk the portable workflow stores one lossless `uint8` RGB array per episode, plus shared observation/action labels. Allocate roughly 72 GB for one fully prepared 480k-frame appearance at 224 × 224 RGB, and about 0.9 TB for all original and derived images before accounting for the raw download and training checkpoints. The named working directory can be redirected to scratch storage.

| Physical task | Episodes | Recorded frames | Training partitions | Test pool |
|---|---:|---:|---|---:|
| Each of five PointMaze layouts | 4,752 | 479,952 | expert, mixed, zeros, holdout | 396 episodes |
| Two-joint Reacher-hard | 958 | 479,958 | expert, mixed, zeros, holdout | 80 episodes |

The dataset's partition called `holdout` was part of training. Validation uses the four separate `val-*` partitions. The planning comparison uses 60 frozen test cases per condition. Each model sees identical simulator and planner seeds, goal states, and budgets. Case IDs and raw-pixel fingerprints allow independent checks of reconstructed frames. [Episode indices](../protocol/episodes/) · [Case banks](../protocol/banks/) · [Pixel fingerprints](../protocol/pixels/)

## What the renderer changes

- **Original mazes** use recorded MMBench2 XL RGB. Layouts are Arena, Bottleneck, Circle, Maze and Spiral. One recorded action corresponds to four point-maze simulator steps.
- **Video walls** use the same states, actions, camera and episode pairing. The renderer restores the recorded state, obtains a MuJoCo wall-geometry mask, and replaces wall pixels at full opacity. A fixed clip index and phase are saved for each episode. The 100 clips are decoded to RGB, resized to 224 × 224 using bilinear interpolation and indexed by recorded time. The same clip plays during closed-loop planning. [Episode assignments](../protocol/walls/) · [Clip checksums](../protocol/video.json) · [Pinned video source](https://github.com/nicklashansen/dmcontrol-generalization-benchmark/tree/ff9c0aa8d47685ed972414c67f1b7225e37ff85e/src/env/data/video_hard)
- **Hidden Reacher** uses the original camera and hides the target geometry. The offline conversion renders visible and hidden views from the recorded joint state and replaces only pixels affected by the marker. Live planning hides the same geometry. One recorded action corresponds to two simulator steps. [Marker conversion](../poster/marker.py) · [Live environment](../poster/envs.py)

The first label in each recorded episode has a missing incoming action. Row `t+1` stores the action carrying frame `t` to `t+1`. The model consumes five 2-D actions as a 10-D block. The same training-only action mean and standard deviation are used in training, probes and planning. [Normalization records](../protocol/stats/) · [Data preparation](../poster/prepare.py)

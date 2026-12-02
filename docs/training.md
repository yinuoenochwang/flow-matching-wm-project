# Train or import a checkpoint

Every published model–condition pair uses seed 0, batch size 32 and 224 × 224 RGB. Frameskip is five recorded actions. A condition has a single physical task and appearance. The five wall-video checkpoints per family were trained on the matching wall-video datasets. [Checkpoint, epoch and input-view index](../results/tables/checkpoints.csv)

Start with a prepared working directory as described in the [data guide](data.md). Each command below uses one CUDA GPU. Set `POSTER_WORK` to the same directory for preparation, training and evaluation.

```bash
python -m poster.train original og-point-arena lewm
python -m poster.train original og-point-arena flow_jepa
python -m poster.train original og-point-arena tdmpc2
```

For DINO-WM and TS, download the official ViT-S/14 pretrained state once. The constructor checks its SHA-256. The matching DINOv2 backbone source is included. [DINOv2 release](https://github.com/facebookresearch/dinov2)

```bash
mkdir -p "$POSTER_WORK/backbones"
curl -fL https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth -o "$POSTER_WORK/backbones/dinov2_vits14_pretrain.pth"
export POSTER_DINO_WEIGHTS="$POSTER_WORK/backbones/dinov2_vits14_pretrain.pth"
python -m poster.train original og-point-arena dino
python -m poster.train original og-point-arena ts
```

Use `walls og-point-arena` for the corresponding wall-video example and `hidden reacher-hard` for the Reacher condition. The trainer selects visible-marker training data for DINO-WM, TS and TD-MPC2 on Reacher, and hidden-marker training data for LeWM and Flow-JEPA. The output location always identifies the evaluation condition. All 11 legal condition/task keys are listed in the [suite manifest](../protocol/suite.json).

| Family | Epochs | Training objective and settings |
|---|---:|---|
| LeWM | 20 | End-to-end image encoder and action-conditioned latent predictor. Online latent-target MSE plus SIGReg weight 0.09 with 1,024 projections and 17 knots. AdamW learning rate 5e−5 and weight decay 0.001. One 192-dimensional visual token. |
| Flow-JEPA | 20 additional | Initialize the entire visual backbone and projector from the matching epoch-20 LeWM checkpoint. Fresh action embedder and six-block causal velocity predictor. Flow matching predicts three future embeddings, with noisy-current source scale 0.5 and SIGReg weight 0.09. AdamW learning rate 5e−5, weight decay 0.001 and gradient clip 1. Forecasts integrate eight Euler steps. The 20 additional epochs follow the Flow-JEPA paper's Reacher budget. |
| DINO-WM | 20 | Frozen DINOv2 ViT-S/14. Train the action encoder and six-block patch predictor with successor-feature MSE. AdamW learning rate 5e−4. The state readout takes all 196 × 384 features. |
| TS | 20 | Frozen DINOv2 with learned 32-channel patch projection, pooling head, action embedder and predictor. MSE plus 0.1 times the curvature objective. Projector and pooling head use Adam at 1e−5. Predictor and action encoder use AdamW at 5e−4. Microbatches of four accumulate into batch size 32. |
| TD-MPC2 | 50 | Offline goal-conditioned model with convolutional encoder, 512-dimensional SimNorm latent, dynamics, sparse hindsight rewards, policy and five Q heads. Base Adam learning rate 3e−4 and encoder multiplier 0.3. Horizon 3, goal window 100 actions, consistency/reward/value coefficients 20/0.1/0.1, gradient clip 20. [Full configuration](../poster/tdmpc2.yaml) |

A latent training sample consists of frames at 0, 5, 10 and 15 actions and the intervening action blocks. The sampler preserves the archived 25-action window eligibility. TD-MPC2 uses its own hindsight sampler. The loader count can be set with `--workers`. A portable retraining run uses eager PyTorch and epoch checkpoints; the original cluster workers also used CUDA graphs, optimized frame caches and finer-grained recovery. Numerical retraining can vary with kernels and hardware. A local rerun gets its own checkpoint and evaluation fingerprint.

## Use the exact published weights

Weights and optimizer states are external to Git. If you have the original checkpoint from the experiment owners, import it into the portable layout. The importer checks its SHA-256 against the table before copying it. An example for Reacher is below.

```bash
python -m poster.import_checkpoint hidden reacher-hard flow_jepa /path/to/epoch-20.pt
python -m poster.evaluate plan hidden reacher-hard flow_jepa
```

Use a separate `POSTER_WORK` when switching between original and independently trained weights. The model code and training driver are included in this checkout. [Training driver](../poster/train.py) · [Model factories](../poster/models.py) · [Paper references](../REFERENCES.md)

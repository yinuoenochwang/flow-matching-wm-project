# Sources for the poster

The BibTeX entries use the years of the linked arXiv preprints. Model and benchmark papers describe their original methods. The suite settings, figure choices and numerical results are documented by the experiment evidence bundled here.

- **Flow-JEPA velocity model and LeWM initialization.** Yanchen Huo, Ziying Song, Yadan Luo (2026). [Flow-JEPA: Robust Latent Dynamics for JEPA World Models via Flow Matching](https://arxiv.org/abs/2608.29029)
- **LeWM encoder, predictor and regularization.** Lucas Maes, Quentin Le Lidec, Damien Scieur, Yann LeCun, Randall Balestriero (2026). [LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels](https://arxiv.org/abs/2603.19312)
- **Temporal straightening.** Ying Wang et al. (2026). [Temporal Straightening for Latent Planning](https://arxiv.org/abs/2603.12231)
- **TD-MPC2, first arXiv posting in 2023, ICLR 2024.** Nicklas Hansen, Hao Su, Xiaolong Wang (2023). [TD-MPC2: Scalable, Robust World Models for Continuous Control](https://arxiv.org/abs/2310.16828)
- **DINO-WM.** Gaoyue Zhou, Hengkai Pan, Yann LeCun, Lerrel Pinto (2024). [DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning](https://arxiv.org/abs/2411.04983)
- **Pretrained backbone for DINO-WM and TS.** Maxime Oquab et al. (2023). [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193)
- **MMBench2 dataset family.** Nicklas Hansen, Xiaolong Wang (2026). [Hallucination in World Models is Predictable and Preventable](https://arxiv.org/abs/2606.27326)
- **PointMaze task ancestry.** Seohong Park, Kevin Frans, Benjamin Eysenbach, Sergey Levine (2024). [OGBench: Benchmarking Offline Goal-Conditioned RL](https://arxiv.org/abs/2410.20092)
- **Two-joint Reacher task ancestry.** Yuval Tassa et al. (2018). [DeepMind Control Suite](https://arxiv.org/abs/1801.00690)
- **DMControl Generalization Benchmark accompanying the video source.** Nicklas Hansen, Xiaolong Wang (2020). [Generalization in Reinforcement Learning by Soft Data Augmentation](https://arxiv.org/abs/2011.13389)

## Dataset, implementation and figure sources

- The experimental XL dataset is identified in the archived manifests by repository and revision. [XL dataset revision (access may be required)](https://huggingface.co/datasets/nicklashansen/wm-comp-internal-xl/tree/85a97a03d44f949f9e504ae89d26f310d09dce92) · [Public MMBench2 dataset card](https://huggingface.co/datasets/nicklashansen/mmbench2) · [Campaign evidence](protocol/suite.json)
- The wall-video variant uses the DMControl Generalization Benchmark’s hard-video asset collection at its pinned revision. [Asset repository](https://github.com/nicklashansen/dmcontrol-generalization-benchmark/tree/ff9c0aa8d47685ed972414c67f1b7225e37ff85e) · [Local generation notes](docs/data.md)
- Model releases and suite implementation. [Flow-JEPA upstream revision](https://github.com/HuoYanchen/Flow-JEPA/tree/6b6a88b45a93ba1bcb2ce65af6c2003e771fe376) · [LeWM](https://github.com/lucas-maes/le-wm) · [TS](https://github.com/agentic-learning-ai-lab/temporal-straightening) · [TD-MPC2](https://github.com/nicklashansen/tdmpc2) · [Suite repository](https://github.com/agentic-learning-ai-lab/jepa-agent)
- Pixel images and planning numbers are original experimental outputs. [Figure script](poster/evaluate.py) · [Physical-state probe](poster/measure.py) · [Goal progress](poster/progress.py) · [Table verification](poster/report.py) · [Checkpoint identities](results/tables/checkpoints.csv)

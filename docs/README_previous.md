<p align="center"><img src="../docs/banner.svg" alt="Humanoid Thesis Workspace" width="100%"></p>

<p align="center"><img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"> <img src="https://img.shields.io/badge/Isaac%20Lab-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="Isaac Lab"> <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"> <img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker"></p>

<p align="center">
<img src="../docs/media/Humanoid.webp" width="90%" alt="Simulation rollouts: experiments, not finished skills" title="Simulation rollouts: experiments, not finished skills">
<br><sub>Simulation rollouts: experiments, not finished skills</sub></p>

## At a glance

```mermaid
flowchart LR
n0["Language instruction"] --> n2["Policy"]
n1["Robot camera"] --> n2
n2 --> n3["Unitree G1 joints"] --> n4["Isaac Lab simulation"]
n4 -->|reward| n5["PPO training"] --> n2
classDef s fill:#eef2ff,stroke:#6366f1,stroke-width:2px,color:#111827
class n0,n1,n2,n3,n4,n5 s
```

**Language- and vision-conditioned tasks for the Unitree G1 humanoid in Isaac Lab.**

## Main entry points

| File | What |
|---|---|
| `my-humanoid-project/custom_train.py` | training |
| `my-humanoid-project/my_humanoid_project/tasks/g1_vla_vision_cfg.py` | vision task |
| `docs/README.md` | documentation index |

## Quick check before a long run

```bash
NUM_ENVS=16 MAX_ITERS=2 TRAIN_TIMEOUT_MINUTES=20 VLA_CAMERA_HEIGHT=32 VLA_CAMERA_WIDTH=32 bash thesis/scripts/30_vision_vla.sh
```

## Guides

[Start here](../START_HERE.md) · [Final results](../FINAL_RESULTS.md) · [Future work](../FUTURE_WORK.md) · [Remote workflow](../REMOTE_WORKFLOW.md)

---

The earlier, longer notes are kept in [docs/README_original.md](../docs/README_original.md).

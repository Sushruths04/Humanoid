<img src="docs/media/header.webp" width="100%" alt="Humanoid. Walking policies for a simulated Unitree G1.">

This project trains a simulated Unitree G1 humanoid to walk, follow a command, reach a marker and stay upright on rough ground. Thousands of robots practise at the same time.

[Full results](FINAL_RESULTS.md) · [Start here](START_HERE.md) · [What comes next](FUTURE_WORK.md)

## How it works

<img src="docs/media/how-it-works.webp" width="100%" alt="Instruct: A command says where the robot should go. Act: A learned policy moves the joints of the G1. Practise: 8,192 copies train at the same time. Harden: Rough ground and changing weights make it steadier.">

## Results

| Lesson | Outcome |
|---|---|
| Reach a coloured marker | Trained with 8,192 robots at once, about 114,000 steps per second |
| Stay up on rough ground | Lasts 981 of 1,000 steps on average |
| Fine-tune NVIDIA GR00T N1.7 | 10,000 steps completed. [Model](https://huggingface.co/mitvho09/GR00T-Humanoid) |
| See through a camera | The training runs, but only as a short test so far |

The wakeboard film above is an experiment, not a finished skill. Nothing here has run on a real robot.

## Check the setup

This short run needs Isaac Lab and an NVIDIA GPU:

```bash
NUM_ENVS=16 MAX_ITERS=2 TRAIN_TIMEOUT_MINUTES=20 VLA_CAMERA_HEIGHT=32 VLA_CAMERA_WIDTH=32 \
  bash thesis/scripts/30_vision_vla.sh
```

## Where things are

| Path | What is there |
|---|---|
| [`my-humanoid-project/`](my-humanoid-project) | My tasks and training code |
| [`thesis/scripts/`](thesis/scripts) | Every step of the pipeline |
| `IsaacLab/`, `humanoid-gym/` | Third-party code, included for convenience |

<sub><a href="docs/README_previous.md">Earlier version of this page</a></sub>

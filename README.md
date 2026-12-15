# JEPA World Model Control: One-Shot Visual Imitation Learning for Industrial Manipulators

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)

**JEPA World Model Control** is a modular framework for cross-embodiment visual imitation learning on robotic manipulators (such as the Fairino FR10), built on Joint-Embedding Predictive Architectures (JEPA).

Rather than aligning embodiment-specific actions, the framework views demonstrations as implicit future goal specifications. Given a visual demonstration (from humans or other robots), the **Dreamer Predictor** infers embodiment-compatible future latent goals. The robot then executes continuous actions using a **Cross-Entropy Method (CEM) planner** operating within a learned **Action-Conditioned World Model**.

---

## 🏗️ Architecture Overview

```mermaid
graph LR
    subgraph Inputs
        Demo["Source Demonstration (o_s)"]
        Obs["Current Observation (o_t)"]
        Proprio["Robot State (s_t)"]
    end

    subgraph "JEPA Core & World Models"
        Encoder["DINOv2 / DINOv3 / V-JEPA 2 Encoder"]
        WorldModel["Action-Conditioned Predictor (ViT / AdaLN / AC)"]
        Retarget["Latent Patch Attention & Goal Tracker"]
    end

    subgraph "Planner & Grounding"
        CEM["CEM Latent Planner"]
        Grounding["Overhead Visual Grounding"]
    end

    subgraph "Perception & Robot (jepa_control/)"
        Camera["ZED 2 / USB Camera Stream"]
        Driver["Fairino FR10 Driver (RPC / MoveL)"]
        Vis["Dual-Mode Visualizer (GUI / MP4)"]
    end

    Demo & Obs --> Encoder
    Encoder --> Retarget
    Retarget --> CEM
    Proprio & Obs --> WorldModel
    WorldModel <--> CEM
    Camera --> Obs
    Obs --> Grounding
    Grounding --> Driver
    CEM --> Driver
    Driver --> Vis
```

---

## 📁 Repository Structure

```text
jepa-world-model-control/
├── config/
│   ├── deploy_config.yaml         # Full-budget model, checkpoint, and planner settings
│   ├── deploy_config_fast.yaml    # Fast CEM config (3 iters, 32 samples, horizon 2)
│   └── fairino_robot.yaml         # Controller IP, speed limits, and coordinate bounds
├── jepa_control/
│   ├── models/                    # Core JEPA neural networks (V-JEPA, Dreamer, AC-Predictor)
│   ├── planner/                   # CEM optimizer, adaptive goal tracker, latent patch attention
│   │   ├── adaptive_goal.py       # Dynamic latent goal progression
│   │   ├── cem_planner.py         # Cross-Entropy Method planner
│   │   └── latent_patch_attention.py # DINO latent patch attention goal retargeting
│   ├── perception/                # ZED/USB camera streaming, transforms & tabletop grounding
│   │   ├── camera.py              # Native PyZED / OpenCV camera interface
│   │   ├── screwdriver_detector.py # Overhead black-cloth object detection & FR10 XY mapping
│   │   └── transforms.py          # Patch tokenization and ImageNet normalization
│   ├── robot/                     # Fairino FR10 XML-RPC driver with Dry-Run / Mock mode
│   │   ├── base_robot.py          # Abstract robot interface
│   │   └── fairino_driver.py      # Production Fairino RPC driver (anti-crush Z floor)
│   └── pipeline/                  # Closed-loop execution engine & visualizer
│       ├── dino_wm_runner.py      # Meta FAIR DINO-WM / JEPA-WM / V-JEPA-2-AC runner
│       ├── policy_runner.py       # V-JEPA 2.1 Dreamer execution pipeline
│       └── visualizer.py          # Real-time multi-panel HUD & MP4 recorder
├── scripts/
│   ├── run_offline_rollout.py     # Unified policy execution (Mock / Live + ZED + --loop)
│   ├── reset_to_home.py           # Safe MoveL reset to tabletop ready pose
│   ├── record_fairino_episodes.py # Multi-episode FR10 + ZED dataset recorder
│   └── test_fairino_dry_run.py    # Hardware test & mock validation script
├── pyproject.toml
└── requirements.txt
```

---

## 🚀 Installation & Quickstart

### 1. Clone the Repository
```bash
git clone https://github.com/vivek-v-ingle/jepa-world-model-control.git
cd jepa-world-model-control
```

### 2. Environment Setup

#### Option A: Standard Python Virtual Environment (`venv` + `pip`)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

#### Option B: Fast Setup using `uv`
```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e .
```

---

## 💻 Running the Pipeline

### Mode 1: Offline Simulation / Hardware-Free Testing
Test the complete JEPA goal inference and CEM planning pipeline without physical hardware:
```bash
# Test the Fairino driver in simulated dry-run mode
python scripts/test_fairino_dry_run.py --mock

# Run end-to-end latent planning and save execution video
python scripts/run_offline_rollout.py --config config/deploy_config.yaml --max_steps 5 --save_video rollout_demo.mp4
```

---

### Mode 2: Live Fairino Robot + Live ZED Camera (In the Lab)

Connect your workstation to the Fairino controller (`192.168.57.2`) and plug in the ZED Camera:

#### A. Test Live Robot Connection:
```bash
python scripts/test_fairino_dry_run.py --live --ip 192.168.57.2
```

#### B. Run Visual Imitation with Live GUI on Monitor:
```bash
# Optional: use offline external-drive weights bundle (dino_wm, jepa_wm, vjepa2_ac)
source "/media/fr10/Seagate Backup Plus Drive/Vivek/Files for University lab/jepa_lab_bundle/use_bundle_env.sh"

# Benchmark any of the 3 Meta FAIR DROID world models (dino_wm | jepa_wm | vjepa2_ac)
# Use side_bottle_demo.h5 when the ZED 2 is mounted in side-view
python scripts/run_offline_rollout.py \
  --model dino_wm \
  --config config/deploy_config_fast.yaml \
  --ref_episode data/reference/side_bottle_demo.h5 \
  --live \
  --camera zed \
  --visualize \
  --speed 35 \
  --max_steps 30
```

#### C. Run Visual Imitation Headlessly (Over SSH with Video & JSON Logging):
```bash
python scripts/run_offline_rollout.py \
  --model jepa_wm \
  --config config/deploy_config_fast.yaml \
  --ref_episode data/reference/side_bottle_demo.h5 \
  --live \
  --camera zed \
  --log_json artifacts/benchmark_dec2026/jepa_wm.json \
  --save_video artifacts/benchmark_dec2026/jepa_wm.mp4
```

#### D. Supported World Models (`--model`) & Dec 2026 Live FR10 Benchmark
Benchmarked on Fairino FR10 + ZED 2 (`config/deploy_config_fast.yaml`, `cem_steps=3, samples=32, rollout=2`, `30` steps) on branch `jepa_comparision_dec2026`:

| Model (`--model`) | Architecture | Total Time (Side-View) | Mean 1-Step Pred Error ($\|\hat{z}-z\|_1$) | Pure-WM Pred Error (`--pure_wm`) |
| :--- | :--- | :--- | :--- | :--- |
| `dino_wm` | Meta FAIR `dino_wm_droid` (DINOv2 ViT-S/14, 224×224, 6L ViT) | 1m 08s | `1.189450` | `1.110468` (1m 01s) |
| `jepa_wm` | Meta FAIR `jepa_wm_droid` (DINOv3 ViT-L/16 via `timm`, 256×256, 12L AdaLN) | 3m 20s | **`0.162171`** | **`0.165059`** (1m 56s) |
| `vjepa2_ac` | Meta FAIR `vjepa2_ac_droid` (V-JEPA 2 ViT-G/16 1B, 256×256, 24L AC) | 3m 09s | `0.553948` | `0.541844` (2m 51s) |
| `vjepa` | Local V-JEPA 2.1 Dreamer AC | — | — | — |

---

## 📜 License
This project is open-source under the [Apache 2.0 License](LICENSE).

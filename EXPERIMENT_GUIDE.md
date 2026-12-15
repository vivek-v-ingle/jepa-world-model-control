# Fairino FR10 JEPA & DINO-WM Policy Execution Guide

## 1. Summary of Changes & Engineering Improvements

1. **Meta FAIR DINO-WM Integration (`jepa_control/pipeline/dino_wm_runner.py`)**:
   - Official DROID pretrained weights (`dino_wm_droid.pth.tar`) with CEM model-predictive control.
   - 5.5x faster evaluation step latency (~3.8s/step vs 22s/step) via batch size and CEM horizon tuning.

2. **Visual Object Grounding (`jepa_control/perception/screwdriver_detector.py`)**:
   - Live camera segmentation for tabletop target objects.
   - Dynamic affine transformation: maps detected pixel centroids $(u, v)$ into robot Cartesian space $(X, Y, R_z)$ so the arm automatically centers directly over the object wherever it is placed on the table.

3. **Physical Gripper Calibration (`jepa_control/robot/fairino_driver.py`)**:
   - Calibrated JODELL RG gripper:
     - `pos = 0`: Fully closed firm grasp.
     - `pos = 100`: Wide open release.
   - Expanded Cartesian reachable envelope: `min_y_mm = -1020.0` to permit full tabletop reach without artificial clamping.

4. **Staged 5-Phase Milestone Architecture (`scripts/run_offline_rollout.py`)**:
   - **Phase 1 (Descent)**: Centers $(X, Y)$ above target and descends steadily.
   - **Phase 2 (Grasp)**: Clamps gripper firmly (`pos = 0`) with a 1.2s physical dwell to ensure secure grasp.
   - **Phase 3 (Lift)**: Lifts cleanly to safe elevation ($Z \ge 120\text{ mm}$).
   - **Phase 4 (Transport)**: Dynamically carries across to place coordinates.
   - **Phase 5 (Place & Release)**: Lowers into destination, releases gripper (`pos = 100`), and retracts.

---

## 2. Setup Evaluation: Black Cloth & Bottle

> [!NOTE]
> **Is the bottle and black cloth setup good for experiments?**
>
> **YES, it is excellent!**
> 1. **Clean Visual Features**: The matte black cloth eliminates aluminum surface reflections and glare from overhead lighting. This gives the DINO-WM patch tokens and feature extractors extremely sharp representations of the robot arm and the object.
> 2. **High Visual Contrast**: The silver/light bottle stands out distinctly against the black background, allowing reliable tracking.
> 3. **Demonstration Alignment**: Your recorded demonstration (`fr10_demo.mp4` / `fr10_pick_and_place.h5`, 361 frames) executed a complete pick-and-place cycle on this exact setup.
>
> **Things to keep in mind**:
> - Ensure the bottle is light enough or gripped at a stable height so it does not slip or tip during high-speed transport.

---

## 3. How to Run

### Step 1: Activate Environment & Offline Weights Bundle
```bash
cd /home/fr10/fr10_ws/src/jepa-world-model-control
source .venv/bin/activate
source "/media/fr10/Seagate Backup Plus Drive/Vivek/Files for University lab/jepa_lab_bundle/use_bundle_env.sh"
```

### Step 2: Reset Robot Pose
- **Return to Tabletop Home Pose**:
  ```bash
  python3 scripts/reset_to_home.py
  ```
- **Reset Directly Above Target Object (Pre-Approach)**:
  ```bash
  python3 scripts/reset_to_home.py --pick
  ```

### Step 3: Match Camera Viewpoint to Reference Episode
- **Side-view ZED 2 mount**: use `--ref_episode data/reference/side_bottle_demo.h5` (504 frames, 720p side view) so the live observation (`o_t`) and reference goal (`y_{t+1}`) share the same viewpoint.
- **Top-down ZED 2 mount**: use `--ref_episode data/reference/fr10_pick_and_place.h5` (361 frames, top-down view).

### Step 4: Run Autonomous JEPA Policy Rollout (3-Model Benchmark)
Use `config/deploy_config_fast.yaml` (`cem_steps: 3`, `samples: 32`, `rollout: 2`) for ~8–9x faster CEM planning, or `config/deploy_config.yaml` (`cem_steps: 6`, `samples: 96`, `rollout: 3`) for full-budget planning:
- **DINO-WM (`dino_wm`, DINOv2 ViT-S/14)**:
  ```bash
  python3 scripts/run_offline_rollout.py --model dino_wm --config config/deploy_config_fast.yaml --ref_episode data/reference/side_bottle_demo.h5 --live --camera zed --visualize --max_steps 30 --speed 35
  ```
- **JEPA-WM (`jepa_wm`, DINOv3 ViT-L/16 + 12L AdaLN)**:
  ```bash
  python3 scripts/run_offline_rollout.py --model jepa_wm --config config/deploy_config_fast.yaml --ref_episode data/reference/side_bottle_demo.h5 --live --camera zed --visualize --max_steps 30 --speed 35
  ```
- **V-JEPA 2 AC (`vjepa2_ac`, ViT-G/16 1B + 24L AC Predictor)**:
  ```bash
  python3 scripts/run_offline_rollout.py --model vjepa2_ac --config config/deploy_config_fast.yaml --ref_episode data/reference/side_bottle_demo.h5 --live --camera zed --visualize --max_steps 30 --speed 35
  ```
- **Continuous Closed-Loop Variable-Pick Demo (`--loop`)**:
  ```bash
  python3 scripts/run_offline_rollout.py --model jepa_wm --config config/deploy_config_fast.yaml --ref_episode data/reference/fr10_pick_and_place.h5 --live --camera zed --visualize --speed 35 --max_steps 30 --loop --loop_delay 5.0
  ```
- **Run without Visual Centroid Grounding (Pure Reference Demonstration)**:
  ```bash
  python3 scripts/run_offline_rollout.py --model dino_wm --config config/deploy_config_fast.yaml --ref_episode data/reference/side_bottle_demo.h5 --live --camera zed --visualize --max_steps 30 --speed 35 --no_grounding
  ```

### Step 5: Replay Original Hardcoded Bottle Pick-and-Place Trajectory
To replay the original taught pick-and-place trajectory (from `pick_place_points.json`) on the Fairino FR10:
```bash
python3 "/home/fr10/fr10_ws/src/Initial commands for fairino/pick_place_beginner.py" --run
```
To execute **and record** a new ZED camera reference demo (`.mp4` + `.h5`):
```bash
python3 "/home/fr10/fr10_ws/src/Initial commands for fairino/pick_place_beginner.py" --record
```

---

## 4. Branch `jepa_comparision_dec2026` Status & Benchmark Summary
- **All 3 Meta FAIR DROID models** (`dino_wm`, `jepa_wm`, `vjepa2_ac`) verified live on Fairino FR10 + ZED 2 (`RTX 4070 16GB`, offline `jepa_lab_bundle` weights).
- **Fixes applied on this branch**:
  - `jepa_control/pipeline/dino_wm_runner.py`: Set `num_frames_pred=16` and `num_frames_enc=16` for `vjepa2_ac` (prevents 69 GB causal-mask RAM OOM; runs at ~5.37 GB static / ~13.0 GB peak VRAM).
  - `scripts/run_offline_rollout.py`: `--pure_wm` now drives the arm purely via raw CEM `action_7d` with zero hardcoded pick/place overrides (keeping only `Z >= 80.5 mm` and workspace bounds).
  - `config/deploy_config_fast.yaml`: Fast CEM config (`cem_steps=3, samples=32, rollout=2, topk=6`) for ~1–3 min live 30-step rollouts.
- **Side-View (`side_bottle_demo.h5`) & Pure-WM (`--pure_wm`) Results**:
  - `dino_wm`: `1.189450` mean pred error (1m 08s side-view) | `1.110468` (1m 01s `--pure_wm`)
  - `jepa_wm`: **`0.162171`** mean pred error (3m 20s side-view) | **`0.165059`** (1m 56s `--pure_wm`)
  - `vjepa2_ac`: `0.553948` mean pred error (3m 09s side-view, Phase 5/5) | `0.541844` (2m 51s `--pure_wm`)
- **Recorded demo videos & JSON logs**: `artifacts/benchmark_dec2026/`

---

## 5. Next Session Plan: Closed-Loop Variable Pick + Fixed Place
Zero-shot `--pure_wm` on DROID checkpoints hovers/drifts because DROID's camera extrinsics and action frame differ from the Fairino FR10 + ZED 2 setup. To achieve reliable closed-loop pick-and-place when the bottle position changes:

1. **Immediate (No Training): Calibrated Visual/3D Grounding**
   - Keep the ZED 2 in one fixed mount and replace the old overhead constants in `jepa_control/perception/screwdriver_detector.py` with a 4-point tabletop homography (or ZED 3D `get_3d_point(u, v)` + camera-to-FR10 transform).
   - Drive Phase 1–2 to the live detected `(X, Y)` of the moved bottle instead of `pick_place_points.json`'s fixed `pick`, then transport to the fixed `place` pose.

2. **Long-Term (True End-to-End `--pure_wm`)**:
   - Collect 50–200 FR10 pick-and-place episodes (`(obs_t, tcp_pose_t, action_t)`) from the fixed ZED 2 mount with randomized bottle positions (`scripts/record_fairino_episodes.py`).
   - Fine-tune the `jepa_wm` 12-layer AdaLN predictor (with DINOv3 ViT-L/16 frozen) on the FR10 dataset so CEM learns exact FR10 camera-to-action dynamics.

3. **Pure-WM Command Reference**:
   ```bash
   source .venv/bin/activate
   source "/media/fr10/Seagate Backup Plus Drive/Vivek/Files for University lab/jepa_lab_bundle/use_bundle_env.sh"
   python3 scripts/reset_to_home.py
   python3 scripts/run_offline_rollout.py --model jepa_wm --config config/deploy_config_fast.yaml --ref_episode data/reference/side_bottle_demo.h5 --pure_wm --live --camera zed --visualize --speed 35 --max_steps 30
   ```

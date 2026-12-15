#!/usr/bin/env python3
"""
Calibrate 4x4 rigid transform T_base_cam from ZED 2 camera frame (mm) to Fairino FR10 base frame (mm).
Moves the arm to 5 spread-out 3D poses over the tabletop; at each pose, click the gripper tip
(or a held marker) in the ZED window to pair XYZ_cam with the live FR10 TCP pose.
Saves config/zed_extrinsics.yaml for automatic 3D grounding in screwdriver_detector.py.
"""
import argparse
import logging
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jepa_control.perception.camera import ZEDCamera
from jepa_control.perception.screwdriver_detector import _sample_xyz_median
from jepa_control.robot.fairino_driver import FairinoDriver

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")
logger = logging.getLogger("CalibrateZED")

DEFAULT_CALIB_POSES = [
    [-320.0, -820.0, 170.0, -178.83, -3.37, 81.05],
    [-820.0, -320.0, 170.0, -178.83, -3.37, 81.05],
    [-460.0, -680.0, 170.0, -178.83, -3.37, 81.05],
    [-700.0, -450.0, 170.0, -178.83, -3.37, 81.05],
    [-580.0, -580.0, 260.0, -178.83, -3.37, 81.05],
]


def solve_rigid_kabsch(pts_cam: np.ndarray, pts_base: np.ndarray) -> Tuple[np.ndarray, float]:
    """Solve R, t minimizing ||R @ p_cam + t - p_base|| via SVD (Kabsch)."""
    c_cam = pts_cam.mean(axis=0)
    c_base = pts_base.mean(axis=0)
    H = (pts_cam - c_cam).T @ (pts_base - c_base)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = c_base - R @ c_cam
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    pred = (R @ pts_cam.T).T + t
    rms = float(np.sqrt(np.mean(np.sum((pred - pts_base) ** 2, axis=1))))
    return T, rms


def click_point(rgb: np.ndarray, xyz_map: np.ndarray, label: str) -> Tuple[float, float, np.ndarray]:
    """Display frame and wait for user to left-click a valid 3D point."""
    clicked: List[Tuple[int, int]] = []
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    vis = bgr.copy()
    cv2.putText(vis, f"{label} - Click gripper tip (valid 3D), 'q' to abort", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked.append((x, y))

    win = "ZED 3D Extrinsic Calibration"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        cv2.imshow(win, vis)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            cv2.destroyWindow(win)
            raise KeyboardInterrupt("Aborted by user.")
        if clicked:
            u, v = clicked.pop()
            pt_cam = _sample_xyz_median(xyz_map, u, v, radius=6)
            if pt_cam is not None:
                cv2.circle(vis, (u, v), 6, (0, 255, 255), -1)
                cv2.imshow(win, vis)
                cv2.waitKey(300)
                return float(u), float(v), pt_cam
            logger.warning(f"No valid ZED depth at ({u}, {v}); please click again.")


def main():
    parser = argparse.ArgumentParser(description="Calibrate ZED 2 3D extrinsics to Fairino FR10 base")
    parser.add_argument("--ip", type=str, default="192.168.57.2", help="Fairino controller IP")
    parser.add_argument("--speed", type=float, default=20.0, help="MoveL speed percent")
    parser.add_argument("--out", type=str, default=str(ROOT / "config" / "zed_extrinsics.yaml"))
    args = parser.parse_args()

    cam = ZEDCamera(resolution="HD720", fps=30)
    driver = FairinoDriver(controller_ip=args.ip, mock=False)
    if not driver.connect():
        cam.release()
        raise RuntimeError("Failed to connect to Fairino FR10.")

    driver.set_gripper(1.0)
    time.sleep(0.5)

    pts_cam: List[np.ndarray] = []
    pts_base: List[np.ndarray] = []

    try:
        for idx, pose in enumerate(DEFAULT_CALIB_POSES):
            target = np.array(pose, dtype=np.float32)
            logger.info(f"[{idx+1}/{len(DEFAULT_CALIB_POSES)}] Moving to {target[:3].tolist()}...")
            driver._move_linear(target, speed=args.speed, timeout_sec=15.0)
            time.sleep(0.5)
            tcp = driver.get_tcp_pose()[:3].astype(np.float64)

            ret, rgb, xyz_map = cam.read_with_xyz()
            if not ret or rgb is None or xyz_map is None:
                raise RuntimeError("Failed to read ZED frame + XYZ point cloud.")

            u, v, pt_cam = click_point(rgb, xyz_map, f"Pose {idx+1}/{len(DEFAULT_CALIB_POSES)}")
            logger.info(f"Paired (u={u:.0f}, v={v:.0f}) XYZ_cam={np.round(pt_cam, 1)} <-> TCP={np.round(tcp, 1)}")
            pts_cam.append(pt_cam)
            pts_base.append(tcp)
    finally:
        cv2.destroyAllWindows()
        cam.release()
        driver.close()

    T_base_cam, rms = solve_rigid_kabsch(np.array(pts_cam), np.array(pts_base))
    logger.info(f"✅ Calibration solved! RMS residual: {rms:.2f} mm")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "T_base_cam": T_base_cam.tolist(),
        "rms_mm": rms,
        "num_points": len(pts_cam),
    }
    out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    logger.info(f"Saved extrinsics to {out_path}")


if __name__ == "__main__":
    main()

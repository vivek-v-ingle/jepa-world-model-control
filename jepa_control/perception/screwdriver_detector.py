"""
Screwdriver visual detector and tabletop grounding module.
Uses the overhead ZED camera stream to detect the live position of the screwdriver
and computes Cartesian approach offsets relative to the reference demonstration.
"""

from __future__ import annotations
import logging
from pathlib import Path
from typing import Optional, Tuple, Dict
import numpy as np
import cv2
import yaml

logger = logging.getLogger(__name__)

# Nominal demonstration coordinates (from reference frame 0 in fr10_pick_and_place.h5)
NOMINAL_U0 = 696.4  # Pixel X in 1280x720 ZED frame (demo screwdriver handle centroid)
NOMINAL_V0 = 296.5  # Pixel Y in 1280x720 ZED frame (demo screwdriver handle centroid)
NOMINAL_ROBOT_X0 = -241.55  # mm in robot base frame
NOMINAL_ROBOT_Y0 = -797.98  # mm in robot base frame
NOMINAL_RZ0 = 0.58

# Calibrated overhead ZED 2 anchor on matte black cloth (from pick_place_points.json & fr10_pick_and_place.h5)
# Point 1 (pick): (u=487.3, v=376.4) -> (-245.69, -899.88) mm
# Point 2 (place): (u=880.7, v=385.4) -> (-947.79, -233.09) mm
LIVE_U0 = 487.3
LIVE_V0 = 376.4
LIVE_ROBOT_X0 = -245.69
LIVE_ROBOT_Y0 = -899.88
LIVE_RZ0 = 81.05
DEFAULT_APPROACH_Z = 140.0   # mm above tabletop

# Orthonormal image-to-base axes derived from (pick -> place) vector:
# dP = (-702.10, +666.79) mm over dUV = (+393.4, +9.0) px -> scale = 2.4606 mm/px
_PX_TO_MM = 2.4606
_U_AXIS_XY = (-0.7086, 0.7056)   # +u direction in FR10 (X, Y)
_V_AXIS_XY = (0.7056, 0.7086)    # +v direction in FR10 (X, Y) (downward toward robot base)


def detect_screwdriver(
    image_rgb: np.ndarray,
    table_roi: Tuple[int, int, int, int] = (440, 125, 930, 400),
) -> Optional[Tuple[float, float, float, float]]:
    """
    Detect the target object (silver bottle or colored tool) on the matte black tabletop cloth.
    
    Args:
        image_rgb: [H=720, W=1280, 3] RGB image from ZED camera.
        table_roi: (min_x, min_y, max_x, max_y) bounding box of the black cloth region.
        
    Returns:
        (center_u, center_v, width, height) in image pixel coordinates, or None if not found.
    """
    if image_rgb is None or image_rgb.size == 0:
        return None

    min_x, min_y, max_x, max_y = table_roi
    h, w, _ = image_rgb.shape

    # Clamp ROI to image dimensions
    min_x = max(0, min_x)
    min_y = max(0, min_y)
    max_x = min(w, max_x)
    max_y = min(h, max_y)

    roi = image_rgb[min_y:max_y, min_x:max_x]

    # Segment either bright silver/white objects (gray > 65) or saturated colored objects (sat > 50)
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    candidate_mask = ((gray > 65) | ((sat > 50) & (val > 50))).astype(np.uint8)

    # Clean noise with morphological opening and closing
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(candidate_mask, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned)

    best_candidate = None
    best_area = 0

    # Look for candidates matching bottle/tool footprint (200 to 8000 pixels)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        cw = stats[i, cv2.CC_STAT_WIDTH]
        ch = stats[i, cv2.CC_STAT_HEIGHT]

        if 200 < area < 8000 and area > best_area:
            best_area = area
            local_cx, local_cy = centroids[i]
            best_candidate = (
                float(local_cx + min_x),
                float(local_cy + min_y),
                float(cw),
                float(ch),
            )

    return best_candidate


_EXTRINSICS_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "zed_extrinsics.yaml"


def _sample_xyz_median(
    xyz_map: np.ndarray,
    u: float,
    v: float,
    radius: int = 6,
    prefer_nearest: bool = False,
) -> Optional[np.ndarray]:
    """Return median valid (X, Y, Z) mm from a small patch around (u, v).
    When prefer_nearest=True, uses the nearest 25% depth pixels so a thin bottle cap
    doesn't get averaged/overridden by the deeper tabletop behind it.
    """
    h, w = xyz_map.shape[:2]
    ui, vi = int(round(u)), int(round(v))
    y0, y1 = max(0, vi - radius), min(h, vi + radius + 1)
    x0, x1 = max(0, ui - radius), min(w, ui + radius + 1)
    patch = xyz_map[y0:y1, x0:x1].reshape(-1, 3)
    valid = np.isfinite(patch).all(axis=1) & (np.abs(patch[:, 2]) > 50.0)
    if int(valid.sum()) < 3:
        return None
    pts = patch[valid]
    if prefer_nearest and len(pts) >= 4:
        z_thresh = np.percentile(pts[:, 2], 25)
        near_pts = pts[pts[:, 2] <= z_thresh]
        if len(near_pts) >= 2:
            pts = near_pts
    return np.median(pts, axis=0).astype(np.float64)


def _load_extrinsics_matrix() -> Optional[np.ndarray]:
    """Load 4x4 T_base_cam matrix from config/zed_extrinsics.yaml if present."""
    if not _EXTRINSICS_PATH.exists():
        return None
    try:
        data = yaml.safe_load(_EXTRINSICS_PATH.read_text(encoding="utf-8"))
        mat = np.array(data["T_base_cam"], dtype=np.float64)
        if mat.shape == (4, 4):
            return mat
    except Exception as exc:
        logger.warning(f"[GROUNDING] Failed to load {_EXTRINSICS_PATH}: {exc}")
    return None


def compute_grounded_pick_pose(
    image_rgb: np.ndarray,
    nominal_x: float = NOMINAL_ROBOT_X0,
    nominal_y: float = NOMINAL_ROBOT_Y0,
    z_height: float = DEFAULT_APPROACH_Z,
    xyz_map: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[Tuple[float, float]]]:
    """
    Computes the 6D Cartesian pre-approach waypoint based on live visual detection.
    Uses ZED 3D point cloud + config/zed_extrinsics.yaml when available, falling back
    to the 2D overhead pixel-to-base mapping otherwise.
    """
    det = detect_screwdriver(image_rgb)
    
    if det is None:
        logger.warning("[GROUNDING] Target object not visually segmented. Using nominal pick pose.")
        return np.array([nominal_x, nominal_y, z_height, -178.83, -3.37, LIVE_RZ0], dtype=np.float32), None

    cu, cv, cw, ch = det
    logger.info(f"[GROUNDING] Target object detected at U={cu:.1f}, V={cv:.1f} (size={cw:.0f}x{ch:.0f} px)")

    # Prefer true 3D ZED stereo grounding when calibrated extrinsics exist
    T_base_cam = _load_extrinsics_matrix()
    if xyz_map is not None and T_base_cam is not None:
        pt_cam = _sample_xyz_median(xyz_map, cu, cv, radius=5, prefer_nearest=True)
        if pt_cam is not None:
            pt_base = (T_base_cam @ np.append(pt_cam, 1.0))[:3]
            gx = float(np.clip(pt_base[0], -1000.0, -200.0))
            gy = float(np.clip(pt_base[1], -1000.0, -150.0))
            logger.info(
                f"[GROUNDING 3D] ZED XYZ_cam=({pt_cam[0]:.1f}, {pt_cam[1]:.1f}, {pt_cam[2]:.1f})mm -> "
                f"Base=({gx:.1f}, {gy:.1f}, {pt_base[2]:.1f})mm"
            )
            pose = np.array([gx, gy, z_height, -178.83, -3.37, LIVE_RZ0], dtype=np.float32)
            return pose, (cu, cv)
        logger.warning("[GROUNDING 3D] Invalid/NaN ZED depth at target pixel; falling back to 2D mapping.")

    # Compute pixel delta from verified live anchor position (pick)
    du = cu - LIVE_U0
    dv = cv - LIVE_V0

    delta_x = _PX_TO_MM * (du * _U_AXIS_XY[0] + dv * _V_AXIS_XY[0])
    delta_y = _PX_TO_MM * (du * _U_AXIS_XY[1] + dv * _V_AXIS_XY[1])

    grounded_x = float(LIVE_ROBOT_X0 + delta_x)
    grounded_y = float(LIVE_ROBOT_Y0 + delta_y)
    grounded_rz = float(LIVE_RZ0)

    # Safe physical bounds within reachable tabletop envelope
    grounded_x = float(np.clip(grounded_x, -1000.0, -200.0))
    grounded_y = float(np.clip(grounded_y, -1000.0, -150.0))

    logger.info(
        f"[GROUNDING] Visual offset from anchor: dU={du:.1f}px, dV={dv:.1f}px -> "
        f"Grounded Approach Waypoint: X={grounded_x:.1f}, Y={grounded_y:.1f}, Z={z_height:.1f}mm, Rz={grounded_rz:.1f}°"
    )

    pose = np.array([grounded_x, grounded_y, z_height, -178.83, -3.37, grounded_rz], dtype=np.float32)
    return pose, (cu, cv)


"""
Multi-stage projection pipeline for 4D hypercube visualization.

Pipeline stages:
  1. Canonical 4D vertices (N, 4)
  2. 4D Rotation: V_4d_rot = V_canonical @ R_4d.T
  3. 4D-to-3D Projection (Perspective or Orthographic): V_3d (N, 3)
  4. 3D Camera Transformation (Orbit Yaw/Pitch and Translation): V_cam (N, 3)
  5. 3D-to-2D Screen Projection (Perspective or Orthographic): V_2d (N, 2)
  6. Viewport Screen Mapping: (u, v) in pixels

Camera & Coordinate Conventions:
- 4D space: (x, y, z, w). Camera sits along positive w-axis at (0, 0, 0, d4),
  looking towards the origin (0, 0, 0, 0).
  Perspective factor: factor4 = d4 / (d4 - w).
  For canonical vertices in [-1, 1]^4, ||v||_4 = 2, so |w| <= 2 under any orthogonal rotation.
  When d4 > 2.0, the denominator (d4 - w) is strictly positive (d4 - w >= d4 - 2 > 0).
- 3D space: (x3, y3, z3).
  Camera orbits around origin with yaw (around Y-axis) and pitch (around X-axis).
  In camera view space, positive Z points towards the observer, negative Z points into scene.
  Camera position sits at distance d3 from origin.
- 2D screen: Origin at center of window (cx, cy).
  u = cx + x_screen * zoom
  v = cy - y_screen * zoom  (Y inverted for standard screen coordinates where +Y is down).
"""

from typing import Tuple, Optional, List
import numpy as np

from config import NEAR_CLIP_4D, NEAR_CLIP_3D, EPSILON


# ==============================================================================
# 4D to 3D Projection
# ==============================================================================

def project_4d_to_3d_perspective(
    v_4d: np.ndarray,
    d4: float,
    near_clip: float = NEAR_CLIP_4D
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Perspective projection from 4D Euclidean space to 3D space.

    Formula:
      factor4 = d4 / (d4 - w)
      x3 = x * factor4
      y3 = y * factor4
      z3 = z * factor4

    Parameters:
        v_4d: Array of shape (N, 4) containing 4D coordinates [x, y, z, w].
        d4: Camera distance along positive w-axis (must be > 2.0 for standard tesseract).
        near_clip: Minimum allowable denominator (d4 - w) to prevent singularity.

    Returns:
        v_3d: Array of shape (N, 3) containing 3D coordinates [x3, y3, z3].
              Invalid/clipped vertices are set to NaN.
        valid_mask: Boolean array of shape (N,) indicating which vertices projected safely.
    """
    n = len(v_4d)
    v_3d = np.full((n, 3), np.nan, dtype=np.float64)
    valid_mask = np.zeros(n, dtype=bool)

    # Denominator: d4 - w
    w = v_4d[:, 3]
    denom = d4 - w

    # A vertex is valid if denominator is greater than near_clip (strictly in front of camera)
    safe = denom > near_clip
    valid_mask[safe] = True

    factor = np.zeros(n, dtype=np.float64)
    factor[safe] = d4 / denom[safe]

    v_3d[safe, 0] = v_4d[safe, 0] * factor[safe]
    v_3d[safe, 1] = v_4d[safe, 1] * factor[safe]
    v_3d[safe, 2] = v_4d[safe, 2] * factor[safe]

    return v_3d, valid_mask


def project_4d_to_3d_orthographic(v_4d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Orthographic projection from 4D to 3D: retains x, y, z and discards w.

    Parameters:
        v_4d: Array of shape (N, 4)

    Returns:
        v_3d: Array of shape (N, 3)
        valid_mask: Array of shape (N,) - all True for finite inputs
    """
    valid_mask = np.all(np.isfinite(v_4d), axis=1)
    v_3d = np.full((len(v_4d), 3), np.nan, dtype=np.float64)
    v_3d[valid_mask] = v_4d[valid_mask, :3]
    return v_3d, valid_mask


def project_4d_to_3d(
    v_4d: np.ndarray,
    perspective: bool = True,
    d4: float = 3.2,
    near_clip: float = NEAR_CLIP_4D
) -> Tuple[np.ndarray, np.ndarray]:
    """Dispatch to perspective or orthographic 4D-to-3D projection."""
    if perspective:
        return project_4d_to_3d_perspective(v_4d, d4, near_clip)
    else:
        return project_4d_to_3d_orthographic(v_4d)


# ==============================================================================
# 3D Camera Transformation & 3D to 2D Projection
# ==============================================================================

def create_3d_orbit_matrix(yaw: float, pitch: float) -> np.ndarray:
    """
    Construct a 3x3 rotation matrix for an orbit camera.
    Yaw: rotation around Y-axis.
    Pitch: rotation around X-axis.
    """
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)

    # R_yaw: rotation about Y
    R_yaw = np.array([
        [cy, 0, sy],
        [0, 1, 0],
        [-sy, 0, cy]
    ], dtype=np.float64)

    # R_pitch: rotation about X
    R_pitch = np.array([
        [1, 0, 0],
        [0, cp, -sp],
        [0, sp, cp]
    ], dtype=np.float64)

    # Combined camera view rotation: R_pitch @ R_yaw
    return R_pitch @ R_yaw


def transform_3d_camera(
    v_3d: np.ndarray,
    yaw: float,
    pitch: float,
    d3: float
) -> np.ndarray:
    """
    Transform 3D world coordinates to camera eye coordinates.
    Camera is positioned at distance d3 along viewing axis.
    v_cam = (R_cam @ v_3d.T).T, with camera placed at (0, 0, d3).
    """
    R_cam = create_3d_orbit_matrix(yaw, pitch)
    v_cam = v_3d @ R_cam.T
    return v_cam


def project_3d_to_screen(
    v_3d: np.ndarray,
    viewport_width: int,
    viewport_height: int,
    perspective: bool = True,
    d3: float = 4.5,
    zoom: float = 260.0,
    yaw: float = 0.0,
    pitch: float = 0.0,
    near_clip: float = NEAR_CLIP_3D
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Complete 3D camera transformation and projection to 2D screen coordinates.

    Parameters:
        v_3d: Array of shape (N, 3) in world 3D space.
        viewport_width: Screen width in pixels.
        viewport_height: Screen height in pixels.
        perspective: If True, uses 3D perspective projection; if False, orthographic.
        d3: Camera distance from origin along viewing direction.
        zoom: Scale factor (pixels per world unit).
        yaw: Horizontal camera orbit angle (radians).
        pitch: Vertical camera orbit angle (radians).
        near_clip: Distance safety margin in front of camera.

    Returns:
        screen_coords: Array of shape (N, 2) with (u, v) pixel coordinates.
                       Invalid/clipped points are set to NaN.
        valid_mask: Boolean array of shape (N,) indicating which vertices are visible.
        depth_coords: Array of shape (N,) containing camera-space depth (for depth-cues/z-sorting).
    """
    n = len(v_3d)
    screen_coords = np.full((n, 2), np.nan, dtype=np.float64)
    valid_mask = np.zeros(n, dtype=bool)
    depth_coords = np.zeros(n, dtype=np.float64)

    # Check for NaN in input (e.g., from clipped 4D stage)
    input_valid = np.all(np.isfinite(v_3d), axis=1)
    if not np.any(input_valid):
        return screen_coords, valid_mask, depth_coords

    # Transform 3D coordinates by camera orientation
    v_cam = np.zeros_like(v_3d)
    v_cam[input_valid] = transform_3d_camera(v_3d[input_valid], yaw, pitch, d3)

    cx = viewport_width / 2.0
    cy = viewport_height / 2.0

    if perspective:
        # Camera is placed at z = +d3 looking down toward origin (0, 0, 0)
        # Point depth relative to camera: z_rel = d3 - z_cam
        z_cam = v_cam[:, 2]
        denom = d3 - z_cam
        safe = input_valid & (denom > near_clip)
        valid_mask[safe] = True

        factor = np.zeros(n, dtype=np.float64)
        factor[safe] = d3 / denom[safe]

        # Normalized projected coordinates
        x_proj = v_cam[safe, 0] * factor[safe]
        y_proj = v_cam[safe, 1] * factor[safe]

        screen_coords[safe, 0] = cx + x_proj * zoom
        screen_coords[safe, 1] = cy - y_proj * zoom
        depth_coords[safe] = z_cam[safe]
    else:
        # Orthographic projection: parallel rays
        safe = input_valid
        valid_mask[safe] = True

        screen_coords[safe, 0] = cx + v_cam[safe, 0] * zoom
        screen_coords[safe, 1] = cy - v_cam[safe, 1] * zoom
        depth_coords[safe] = v_cam[safe, 2]

    return screen_coords, valid_mask, depth_coords


# ==============================================================================
# Full Pipeline Runner
# ==============================================================================

class TesseractProjectionPipeline:
    """
    Manages the complete 4D -> 3D -> 2D transformation pipeline cleanly.
    """

    def __init__(self, d4: float = 3.2, d3: float = 4.5, zoom: float = 175.0):
        self.d4 = d4
        self.d3 = d3
        self.zoom = zoom
        self.perspective_4d = True
        self.perspective_3d = True
        self.yaw = 0.35
        self.pitch = 0.25
        self.auto_fit_viewport = True

    def process(
        self,
        v_canonical: np.ndarray,
        R_4d: np.ndarray,
        width: int,
        height: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Execute all stages:
          1. 4D Rotation: v_4d = v_canonical @ R_4d.T
          2. 4D->3D Projection: v_3d, mask_4d
          3. 3D->2D Screen: v_screen, mask_screen, depths
          4. Safe Viewport Fitting: isotropic scale around center maintaining margins

        Returns:
            v_4d: Rotated 4D vertices (16, 4)
            v_3d: Projected 3D vertices (16, 3)
            v_screen: Projected 2D screen coordinates (16, 2)
            valid_mask: Boolean mask of visible vertices (16,)
            depths: Camera-space depths (16,)
        """
        # 1. 4D Rotation
        v_4d = v_canonical @ R_4d.T

        # 2. 4D -> 3D
        v_3d, mask_4d = project_4d_to_3d(
            v_4d,
            perspective=self.perspective_4d,
            d4=self.d4
        )

        # 3. 3D -> 2D Screen
        v_screen, mask_screen, depths = project_3d_to_screen(
            v_3d,
            viewport_width=width,
            viewport_height=height,
            perspective=self.perspective_3d,
            d3=self.d3,
            zoom=self.zoom,
            yaw=self.yaw,
            pitch=self.pitch
        )

        final_valid = mask_4d & mask_screen

        # 4. Safe Viewport Fitting (Section 6: Keep tesseract fully inside viewport)
        if self.auto_fit_viewport and np.any(final_valid):
            cx = width / 2.0
            cy = height / 2.0
            dx = v_screen[final_valid, 0] - cx
            dy = v_screen[final_valid, 1] - cy
            max_dx = np.max(np.abs(dx))
            max_dy = np.max(np.abs(dy))

            # Maintain a safe 15% margin from viewport boundaries
            avail_w = max(40.0, (width / 2.0) * 0.82)
            avail_h = max(40.0, (height / 2.0) * 0.82)

            if max_dx > avail_w or max_dy > avail_h:
                fit_scale = min(avail_w / max(max_dx, 1e-4), avail_h / max(max_dy, 1e-4))
                # Smooth isotropic scaling preserving aspect ratio
                v_screen[final_valid, 0] = cx + dx * fit_scale
                v_screen[final_valid, 1] = cy + dy * fit_scale

        return v_4d, v_3d, v_screen, final_valid, depths

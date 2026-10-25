"""
Genuine four-dimensional rotation matrices, composition, and verification.

In 4D Euclidean space R^4, rotations occur in 2D coordinate planes spanned by pairs
of the standard basis vectors {e_x, e_y, e_z, e_w}.
There are exactly binom(4, 2) = 6 independent coordinate-plane rotations:
  1. XY  (indices 0, 1)
  2. XZ  (indices 0, 2)
  3. XW  (indices 0, 3) - genuinely rotates between 3D space and the 4th dimension
  4. YZ  (indices 1, 2)
  5. YW  (indices 1, 3) - rotates between Y and W
  6. ZW  (indices 2, 3) - rotates between Z and W

Coordinate transformation convention:
For rotation in plane (i, j) by angle theta:
    x_i' =  x_i * cos(theta) - x_j * sin(theta)
    x_j' =  x_i * sin(theta) + x_j * cos(theta)
    x_k' =  x_k  (for k != i and k != j)

When acting on column vectors: v' = R @ v.
When acting on N x 4 row vectors V: V' = V @ R.T.
"""

from typing import Dict, Tuple, List, Optional
import numpy as np

# Plane to coordinate indices (0: x, 1: y, 2: z, 3: w)
PLANE_INDICES: Dict[str, Tuple[int, int]] = {
    "XY": (0, 1),
    "XZ": (0, 2),
    "XW": (0, 3),
    "YZ": (1, 2),
    "YW": (1, 3),
    "ZW": (2, 3),
}

ROTATION_PLANES: Tuple[str, ...] = tuple(PLANE_INDICES.keys())

# Standard ordered composition list
DEFAULT_PLANE_ORDER: List[str] = ["XY", "XZ", "XW", "YZ", "YW", "ZW"]


def rotation_matrix_plane(plane: str, theta: float) -> np.ndarray:
    """
    Generate the 4x4 rotation matrix for rotation by angle theta (radians)
    in the specified coordinate plane.

    Parameters:
        plane: One of 'XY', 'XZ', 'XW', 'YZ', 'YW', 'ZW'
        theta: Angle in radians

    Returns:
        4x4 float64 numpy array representing the orthogonal rotation matrix R.
    """
    if plane not in PLANE_INDICES:
        raise ValueError(f"Unknown rotation plane '{plane}'. Must be one of {list(PLANE_INDICES.keys())}")

    i, j = PLANE_INDICES[plane]
    c = np.cos(theta)
    s = np.sin(theta)

    # 4x4 Identity matrix
    R = np.eye(4, dtype=np.float64)

    # Rotation sub-matrix in the (i, j) subspace
    R[i, i] = c
    R[i, j] = -s
    R[j, i] = s
    R[j, j] = c

    return R


def rotation_xy(theta: float) -> np.ndarray:
    """Rotation in the XY plane."""
    return rotation_matrix_plane("XY", theta)


def rotation_xz(theta: float) -> np.ndarray:
    """Rotation in the XZ plane."""
    return rotation_matrix_plane("XZ", theta)


def rotation_xw(theta: float) -> np.ndarray:
    """Rotation in the XW plane (involves 4th dimension)."""
    return rotation_matrix_plane("XW", theta)


def rotation_yz(theta: float) -> np.ndarray:
    """Rotation in the YZ plane."""
    return rotation_matrix_plane("YZ", theta)


def rotation_yw(theta: float) -> np.ndarray:
    """Rotation in the YW plane (involves 4th dimension)."""
    return rotation_matrix_plane("YW", theta)


def rotation_zw(theta: float) -> np.ndarray:
    """Rotation in the ZW plane (involves 4th dimension)."""
    return rotation_matrix_plane("ZW", theta)


def compose_rotations(
    angles: Dict[str, float],
    active_planes: Optional[Dict[str, bool]] = None,
    order: Optional[List[str]] = None
) -> np.ndarray:
    """
    Compose rotations across multiple planes into a single total 4x4 rotation matrix.

    Composition convention:
    R_total = R_n @ ... @ R_2 @ R_1
    Applied to column vectors: v' = R_total @ v
    Applied to row matrix V (shape N x 4): V' = V @ R_total.T

    Parameters:
        angles: Dict mapping plane name ('XY', etc.) to angle in radians.
        active_planes: Dict mapping plane name to bool. If None, all planes with non-zero angles are active.
        order: List specifying the sequence in which rotation matrices are multiplied.
               Defaults to ['XY', 'XZ', 'XW', 'YZ', 'YW', 'ZW'].

    Returns:
        4x4 orthogonal rotation matrix R_total.
    """
    if order is None:
        order = DEFAULT_PLANE_ORDER

    R_total = np.eye(4, dtype=np.float64)

    for plane in order:
        if active_planes is not None and not active_planes.get(plane, False):
            continue
        theta = angles.get(plane, 0.0)
        if abs(theta) > 1e-9:
            R_plane = rotation_matrix_plane(plane, theta)
            # Matrix multiplication: R_total = R_plane @ R_total
            R_total = R_plane @ R_total

    return R_total


def apply_rotation(vertices: np.ndarray, R: np.ndarray) -> np.ndarray:
    """
    Transform vertices using rotation matrix R.
    Vertices array has shape (N, 4) with row vectors.

    V_transformed = V @ R.T
    """
    if R.shape != (4, 4):
        raise ValueError(f"Rotation matrix must be 4x4, got {R.shape}")
    if vertices.shape[1] != 4:
        raise ValueError(f"Vertices must have shape (N, 4), got {vertices.shape}")

    return vertices @ R.T


# ==============================================================================
# Mathematical Validation Functions
# ==============================================================================

def is_orthogonal(R: np.ndarray, tol: float = 1e-6) -> bool:
    """
    Check if R is orthogonal: R.T @ R == I within numerical tolerance.
    """
    I = np.eye(4, dtype=np.float64)
    diff = np.abs(R.T @ R - I)
    return bool(np.all(diff < tol))


def has_unit_determinant(R: np.ndarray, tol: float = 1e-6) -> bool:
    """
    Check if det(R) == +1 (special orthogonal group SO(4)).
    """
    det = np.linalg.det(R)
    return bool(abs(det - 1.0) < tol)


def is_valid_rotation(R: np.ndarray, tol: float = 1e-6) -> bool:
    """
    Comprehensive verification that R in SO(4):
      - 4x4 shape
      - All entries are finite (no NaN, Inf)
      - Orthogonal (R.T @ R = I)
      - Determinant == +1
    """
    if R.shape != (4, 4):
        return False
    if not np.all(np.isfinite(R)):
        return False
    return is_orthogonal(R, tol) and has_unit_determinant(R, tol)


def verify_length_preservation(vertices: np.ndarray, R: np.ndarray, tol: float = 1e-6) -> bool:
    """
    Verify that 4D Euclidean norm of every vertex is preserved:
    ||v'|| == ||v||.
    """
    v_rot = apply_rotation(vertices, R)
    orig_norms = np.linalg.norm(vertices, axis=1)
    rot_norms = np.linalg.norm(v_rot, axis=1)
    diffs = np.abs(orig_norms - rot_norms)
    return bool(np.all(diffs < tol))


def verify_distance_preservation(vertices: np.ndarray, R: np.ndarray, tol: float = 1e-6) -> bool:
    """
    Verify that pairwise Euclidean distances between all vertex pairs are preserved:
    ||u' - v'|| == ||u - v||.
    """
    v_rot = apply_rotation(vertices, R)
    n = len(vertices)
    for i in range(n):
        for j in range(i + 1, n):
            d_orig = np.linalg.norm(vertices[i] - vertices[j])
            d_rot = np.linalg.norm(v_rot[i] - v_rot[j])
            if abs(d_orig - d_rot) >= tol:
                return False
    return True

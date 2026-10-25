"""
Automated unit tests for 4D rotation matrices and SO(4) mathematical group properties.
"""

import unittest
import numpy as np
import math
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from geometry import generate_canonical_vertices
from rotations import (
    rotation_matrix_plane, compose_rotations, apply_rotation,
    is_orthogonal, has_unit_determinant, is_valid_rotation,
    verify_length_preservation, verify_distance_preservation,
    PLANE_INDICES, ROTATION_PLANES
)


class TestTesseractRotations(unittest.TestCase):
    """Verifies that all 6 4D rotation matrices strictly satisfy SO(4) properties."""

    def setUp(self):
        self.vertices = generate_canonical_vertices()
        self.test_angles = [0.0, math.pi / 6, math.pi / 4, math.pi / 2, 1.234, math.pi, 2 * math.pi]

    def test_all_six_planes_exist(self):
        """Verify the 6 independent 4D coordinate planes."""
        self.assertEqual(len(PLANE_INDICES), 6)
        for plane in ["XY", "XZ", "XW", "YZ", "YW", "ZW"]:
            self.assertIn(plane, PLANE_INDICES)

    def test_rotation_matrix_dimensions_and_finiteness(self):
        """Matrix must be 4x4 and contain strictly finite entries."""
        for plane in PLANE_INDICES:
            for theta in self.test_angles:
                R = rotation_matrix_plane(plane, theta)
                self.assertEqual(R.shape, (4, 4))
                self.assertTrue(np.all(np.isfinite(R)))

    def test_orthogonality(self):
        """R.T @ R == I for all planes and angles."""
        for plane in PLANE_INDICES:
            for theta in self.test_angles:
                R = rotation_matrix_plane(plane, theta)
                self.assertTrue(is_orthogonal(R), f"Failed orthogonality for {plane} at {theta}")

    def test_unit_determinant(self):
        """det(R) == +1.0 for all planes and angles."""
        for plane in PLANE_INDICES:
            for theta in self.test_angles:
                R = rotation_matrix_plane(plane, theta)
                self.assertTrue(has_unit_determinant(R), f"Failed unit determinant for {plane} at {theta}")

    def test_length_preservation(self):
        """4D Euclidean norm ||R v|| == ||v|| is preserved."""
        for plane in PLANE_INDICES:
            for theta in self.test_angles:
                R = rotation_matrix_plane(plane, theta)
                self.assertTrue(verify_length_preservation(self.vertices, R))

    def test_pairwise_distance_preservation(self):
        """Pairwise distances ||R u - R v|| == ||u - v|| are preserved."""
        for plane in PLANE_INDICES:
            for theta in self.test_angles:
                R = rotation_matrix_plane(plane, theta)
                self.assertTrue(verify_distance_preservation(self.vertices, R))

    def test_inverse_rotation(self):
        """R(theta) @ R(-theta) == I."""
        for plane in PLANE_INDICES:
            for theta in [0.35, 1.0, math.pi / 3]:
                R_pos = rotation_matrix_plane(plane, theta)
                R_neg = rotation_matrix_plane(plane, -theta)
                prod = R_pos @ R_neg
                I = np.eye(4)
                np.testing.assert_allclose(prod, I, atol=1e-7)

    def test_full_turn(self):
        """R(2*pi) == I."""
        for plane in PLANE_INDICES:
            R_full = rotation_matrix_plane(plane, 2.0 * math.pi)
            I = np.eye(4)
            np.testing.assert_allclose(R_full, I, atol=1e-7)

    def test_simultaneous_multi_plane_composition(self):
        """Composed rotation matrix must also be strictly in SO(4)."""
        angles = {
            "XY": 0.4,
            "XZ": 0.2,
            "XW": 0.9,
            "YZ": 0.5,
            "YW": 0.1,
            "ZW": 0.7,
        }
        R_composed = compose_rotations(angles)
        self.assertTrue(is_valid_rotation(R_composed))
        self.assertTrue(verify_length_preservation(self.vertices, R_composed))
        self.assertTrue(verify_distance_preservation(self.vertices, R_composed))


if __name__ == '__main__':
    unittest.main()

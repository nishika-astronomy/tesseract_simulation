"""
Automated unit tests for 4D-to-3D and 3D-to-2D projection stages.
"""

import unittest
import numpy as np
import math
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from geometry import generate_canonical_vertices
from rotations import rotation_xw
from projection import (
    project_4d_to_3d_perspective,
    project_4d_to_3d_orthographic,
    project_3d_to_screen,
    TesseractProjectionPipeline
)


class TestTesseractProjection(unittest.TestCase):
    """Verifies mathematical correctness and numerical safety of projection stages."""

    def setUp(self):
        self.vertices = generate_canonical_vertices()

    def test_4d_perspective_equation_exact(self):
        """
        Verify exact formula:
        factor4 = d4 / (d4 - w)
        x3 = x * factor4, y3 = y * factor4, z3 = z * factor4
        """
        d4 = 3.5
        v_test = np.array([
            [1.0, 1.0, 1.0, 1.0],
            [1.0, -1.0, 1.0, -1.0],
            [0.5, 0.0, -0.5, 0.0],
        ], dtype=np.float64)

        v_3d, valid = project_4d_to_3d_perspective(v_test, d4=d4)

        for i in range(len(v_test)):
            self.assertTrue(valid[i])
            w = v_test[i, 3]
            expected_factor = d4 / (d4 - w)
            expected_3d = v_test[i, :3] * expected_factor
            np.testing.assert_allclose(v_3d[i], expected_3d, atol=1e-7)

    def test_4d_orthographic_discards_w(self):
        """Orthographic projection retains x, y, z and drops w."""
        v_test = np.array([
            [1.0, 2.0, 3.0, 4.0],
            [-1.0, -2.0, -3.0, -4.0]
        ], dtype=np.float64)
        v_3d, valid = project_4d_to_3d_orthographic(v_test)
        self.assertTrue(np.all(valid))
        np.testing.assert_allclose(v_3d, v_test[:, :3], atol=1e-7)

    def test_camera_safety_with_canonical_tesseract(self):
        """
        For canonical vertices rotated by any angle in XW,
        norm is 2, so |w| <= 2.
        For any d4 >= 2.25, all vertices must project with strictly positive denominators.
        """
        for theta in np.linspace(0, 2 * math.pi, 36):
            R = rotation_xw(theta)
            v_rot = self.vertices @ R.T
            # Verify |w| <= 2
            self.assertTrue(np.all(np.abs(v_rot[:, 3]) <= 2.0 + 1e-6))

            v_3d, valid = project_4d_to_3d_perspective(v_rot, d4=2.5)
            self.assertTrue(np.all(valid), f"Unsafe projection at theta={theta}")
            self.assertTrue(np.all(np.isfinite(v_3d)))

    def test_clipping_behind_or_at_camera(self):
        """Points with w >= d4 must be cleanly flagged as invalid without exception."""
        d4 = 3.0
        v_dangerous = np.array([
            [1.0, 1.0, 1.0, 3.0],   # exactly at camera (w = d4)
            [1.0, 1.0, 1.0, 4.0],   # behind camera (w > d4)
            [1.0, 1.0, 1.0, 2.9],   # inside near clip margin
            [1.0, 1.0, 1.0, 0.0],   # safe point
        ], dtype=np.float64)

        v_3d, valid = project_4d_to_3d_perspective(v_dangerous, d4=d4, near_clip=0.25)
        self.assertFalse(valid[0], "Singularity point at camera must be marked invalid")
        self.assertFalse(valid[1], "Point behind camera must be marked invalid")
        self.assertFalse(valid[2], "Point inside near clip margin must be marked invalid")
        self.assertTrue(valid[3], "Safe point must be valid")

    def test_3d_screen_projection_bounds(self):
        """Verify 3D projection produces finite coordinates centered in viewport."""
        pipeline = TesseractProjectionPipeline(d4=3.5, d3=4.5, zoom=260.0)
        R_eye = np.eye(4)
        _, v_3d, screen_coords, valid, _ = pipeline.process(
            self.vertices, R_eye, width=1000, height=800
        )
        self.assertTrue(np.all(valid))
        self.assertTrue(np.all(np.isfinite(screen_coords)))

        # Center of viewport is (500, 400). Centroid of projected vertices should be near center
        centroid = np.mean(screen_coords, axis=0)
        self.assertAlmostEqual(centroid[0], 500.0, delta=20.0)
        self.assertAlmostEqual(centroid[1], 400.0, delta=20.0)


if __name__ == '__main__':
    unittest.main()

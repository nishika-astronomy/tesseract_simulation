"""
Automated mathematical and diagnostic tests for the classic nested-cube size exchange.

Verifies:
  1. Both tracked cubic cells (Cell A: w=-1 and Cell B: w=+1) undergo continuous 4D rotation.
  2. The projected size metric sqrt(width * height) and mean projected edge length are tracked.
  3. Cell A appears larger than Cell B at certain phases, and Cell B appears larger than Cell A
     at other phases of the continuous 4D rotation in XW.
  4. Apparent size reversal occurs purely from 4D rotation and perspective projection without
     any manual scaling or tricks.
"""

import unittest
import numpy as np
import math
import sys
import os
from typing import List, Dict, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from geometry import TesseractGeometry
from rotations import rotation_xw, compose_rotations
from projection import TesseractProjectionPipeline


def run_size_exchange_diagnostic(
    d4: float = 3.2,
    d3: float = 4.5,
    zoom: float = 260.0,
    angular_step_deg: float = 2.0
) -> Dict[str, object]:
    """
    Diagnostic function that samples the full 360-degree rotation cycle in XW plane.
    Measures projected bounding box sizes, mean edge lengths, and detects size crossings.

    Returns diagnostic dictionary containing:
      - 'samples': list of sample dicts
      - 'cell_a_larger_count': int
      - 'cell_b_larger_count': int
      - 'crossing_angles_deg': list of float
      - 'max_ratio_b_over_a': float
      - 'max_ratio_a_over_b': float
      - 'exchange_verified': bool
    """
    geom = TesseractGeometry()
    pipeline = TesseractProjectionPipeline(d4=d4, d3=d3, zoom=zoom)

    # Use standard screen dimensions for metric calculation
    width = 1100
    height = 800

    angles_deg = np.arange(0.0, 360.0, angular_step_deg)
    samples: List[Dict[str, object]] = []

    cell_a_larger_count = 0
    cell_b_larger_count = 0
    crossing_angles_deg: List[float] = []

    prev_larger: str = ""

    for deg in angles_deg:
        rad = math.radians(deg)
        R_4d = rotation_xw(rad)

        _, _, screen_coords, valid, _ = pipeline.process(
            geom.vertices, R_4d, width, height
        )

        # Check all vertices of Cell A and B are valid
        valid_a = [i for i in geom.cell_a_indices if valid[i]]
        valid_b = [i for i in geom.cell_b_indices if valid[i]]

        if len(valid_a) < 8 or len(valid_b) < 8:
            continue

        coords_a = screen_coords[geom.cell_a_indices]
        coords_b = screen_coords[geom.cell_b_indices]

        # Bounding box metric: sqrt(w * h)
        w_a = float(np.max(coords_a[:, 0]) - np.min(coords_a[:, 0]))
        h_a = float(np.max(coords_a[:, 1]) - np.min(coords_a[:, 1]))
        size_a = math.sqrt(w_a * h_a)

        w_b = float(np.max(coords_b[:, 0]) - np.min(coords_b[:, 0]))
        h_b = float(np.max(coords_b[:, 1]) - np.min(coords_b[:, 1]))
        size_b = math.sqrt(w_b * h_b)

        # Edge lengths
        edges_a_len = [float(np.linalg.norm(screen_coords[u] - screen_coords[v])) for u, v in geom.cell_a_edges]
        edges_b_len = [float(np.linalg.norm(screen_coords[u] - screen_coords[v])) for u, v in geom.cell_b_edges]
        mean_edge_a = float(np.mean(edges_a_len))
        mean_edge_b = float(np.mean(edges_b_len))

        # Determine larger
        if size_a > size_b + 0.5:
            current_larger = "Cell_A"
            cell_a_larger_count += 1
        elif size_b > size_a + 0.5:
            current_larger = "Cell_B"
            cell_b_larger_count += 1
        else:
            current_larger = "Equal"

        # Detect crossing
        if prev_larger in ("Cell_A", "Cell_B") and current_larger in ("Cell_A", "Cell_B"):
            if prev_larger != current_larger:
                crossing_angles_deg.append(deg)

        prev_larger = current_larger

        samples.append({
            'angle_deg': deg,
            'size_a': size_a,
            'size_b': size_b,
            'mean_edge_a': mean_edge_a,
            'mean_edge_b': mean_edge_b,
            'ratio_b_over_a': size_b / max(size_a, 1e-4),
            'larger': current_larger
        })

    max_b_over_a = max(s['ratio_b_over_a'] for s in samples) if samples else 0.0
    max_a_over_b = max(1.0 / max(s['ratio_b_over_a'], 1e-4) for s in samples) if samples else 0.0

    # The exchange is verified if both cells take turns being significantly larger,
    # and at least two crossings occur during the full 360-degree cycle
    exchange_verified = (
        cell_a_larger_count > 10 and
        cell_b_larger_count > 10 and
        len(crossing_angles_deg) >= 2 and
        max_b_over_a > 1.25 and
        max_a_over_b > 1.25
    )

    return {
        'samples': samples,
        'cell_a_larger_count': cell_a_larger_count,
        'cell_b_larger_count': cell_b_larger_count,
        'crossing_angles_deg': crossing_angles_deg,
        'max_ratio_b_over_a': max_b_over_a,
        'max_ratio_a_over_b': max_a_over_b,
        'exchange_verified': exchange_verified
    }


class TestSizeExchange(unittest.TestCase):
    """Automated test suite verifying the apparent size exchange under 4D rotation."""

    def test_size_exchange_in_xw_rotation(self):
        """
        Verify the classic size exchange between Cell A (w=-1) and Cell B (w=+1)
        under pure XW rotation.
        """
        results = run_size_exchange_diagnostic(d4=3.2, angular_step_deg=2.0)

        # 1. Must have valid samples
        self.assertGreater(len(results['samples']), 100)

        # 2. Cell B must be strictly larger than Cell A for multiple angles (near theta = 0)
        self.assertGreater(results['cell_b_larger_count'], 10, "Cell B was not observed larger than Cell A")

        # 3. Cell A must be strictly larger than Cell B for multiple angles (near theta = 180)
        self.assertGreater(results['cell_a_larger_count'], 10, "Cell A was not observed larger than Cell B")

        # 4. At least 2 size crossings must be detected
        self.assertGreaterEqual(
            len(results['crossing_angles_deg']), 2,
            f"Expected at least 2 size crossings, found {results['crossing_angles_deg']}"
        )

        # 5. Significant expansion/contraction ratio (e.g. > 1.3x)
        self.assertGreater(results['max_ratio_b_over_a'], 1.3)
        self.assertGreater(results['max_ratio_a_over_b'], 1.3)

        # 6. Overall exchange verified flag
        self.assertTrue(results['exchange_verified'])

    def test_initial_state_cell_b_larger(self):
        """
        At theta = 0 in canonical orientation:
        Cell B has w = +1 -> factor4 = d4 / (d4 - 1)
        Cell A has w = -1 -> factor4 = d4 / (d4 + 1)
        Therefore, Cell B's projected size must be strictly larger than Cell A's.
        With d4=3: factor_b = 3/2 = 1.5, factor_a = 3/4 = 0.75.
        Under 3D orthographic projection, ratio is exactly 2.0.
        Under 3D perspective projection, ratio is further amplified (> 2.0).
        """
        geom = TesseractGeometry()
        pipeline = TesseractProjectionPipeline(d4=3.0, d3=4.5, zoom=260.0)
        pipeline.perspective_3d = False  # Pure 4D perspective without 3D perspective distortion
        R = np.eye(4)

        _, _, screen_coords, valid, _ = pipeline.process(geom.vertices, R, 1100, 800)

        coords_a = screen_coords[geom.cell_a_indices]
        coords_b = screen_coords[geom.cell_b_indices]

        size_a = math.sqrt(
            (np.max(coords_a[:, 0]) - np.min(coords_a[:, 0])) *
            (np.max(coords_a[:, 1]) - np.min(coords_a[:, 1]))
        )
        size_b = math.sqrt(
            (np.max(coords_b[:, 0]) - np.min(coords_b[:, 0])) *
            (np.max(coords_b[:, 1]) - np.min(coords_b[:, 1]))
        )

        ratio = size_b / size_a
        self.assertAlmostEqual(ratio, 2.0, delta=0.01)
        self.assertGreater(size_b, size_a)

    def test_half_turn_cell_a_larger(self):
        """
        At theta = pi (180 deg) in XW rotation:
        Cell A's vertices now have w = +1 -> factor4 = d4 / (d4 - 1)
        Cell B's vertices now have w = -1 -> factor4 = d4 / (d4 + 1)
        Therefore, Cell A's projected size must be strictly larger than Cell B's.
        """
        geom = TesseractGeometry()
        pipeline = TesseractProjectionPipeline(d4=3.0, d3=4.5, zoom=260.0)
        pipeline.perspective_3d = False
        R = rotation_xw(math.pi)

        _, _, screen_coords, valid, _ = pipeline.process(geom.vertices, R, 1100, 800)

        coords_a = screen_coords[geom.cell_a_indices]
        coords_b = screen_coords[geom.cell_b_indices]

        size_a = math.sqrt(
            (np.max(coords_a[:, 0]) - np.min(coords_a[:, 0])) *
            (np.max(coords_a[:, 1]) - np.min(coords_a[:, 1]))
        )
        size_b = math.sqrt(
            (np.max(coords_b[:, 0]) - np.min(coords_b[:, 0])) *
            (np.max(coords_b[:, 1]) - np.min(coords_b[:, 1]))
        )

        ratio = size_a / size_b
        self.assertAlmostEqual(ratio, 2.0, delta=0.01)
        self.assertGreater(size_a, size_b)


if __name__ == '__main__':
    unittest.main()

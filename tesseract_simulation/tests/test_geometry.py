"""
Automated unit tests for canonical 4D hypercube geometry and connectivity invariants.
"""

import unittest
import numpy as np
import sys
import os

# Add parent directory to path so tests can run from anywhere
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from geometry import (
    TesseractGeometry, generate_canonical_vertices, generate_edges,
    generate_square_faces, identify_cubic_cells,
    NUM_VERTICES, NUM_EDGES, NUM_FACES, NUM_CELLS, CANONICAL_EDGE_LENGTH
)


class TestTesseractGeometry(unittest.TestCase):
    """Verifies all mathematical invariants of canonical [-1, +1]^4 tesseract."""

    def setUp(self):
        self.geom = TesseractGeometry()

    def test_vertex_count_and_uniqueness(self):
        """Verify exactly 16 unique vertices in {-1, 1}^4."""
        verts = self.geom.vertices
        self.assertEqual(len(verts), 16)
        self.assertEqual(verts.shape, (16, 4))

        # Check uniqueness
        unique_verts = np.unique(verts, axis=0)
        self.assertEqual(len(unique_verts), 16)

        # Check coordinates are in {-1.0, 1.0}
        for v in verts:
            for c in v:
                self.assertIn(c, [-1.0, 1.0])

    def test_edge_count_and_uniqueness(self):
        """Verify exactly 32 unique undirected edges."""
        edges = self.geom.edges
        self.assertEqual(len(edges), 32)
        unique_edges = set((min(u, v), max(u, v)) for u, v in edges)
        self.assertEqual(len(unique_edges), 32)

    def test_hamming_distance_connectivity(self):
        """Verify edges connect vertices with Hamming distance == 1."""
        for u, v in self.geom.edges:
            v_u = self.geom.vertices[u]
            v_v = self.geom.vertices[v]
            diff = np.abs(v_u - v_v)
            differing_coords = np.sum(diff > 1e-5)
            self.assertEqual(differing_coords, 1, f"Edge ({u}, {v}) does not differ in exactly 1 coordinate")

    def test_four_incident_edges_per_vertex(self):
        """In a 4-cube, every vertex has degree exactly 4."""
        degrees = [0] * NUM_VERTICES
        for u, v in self.geom.edges:
            degrees[u] += 1
            degrees[v] += 1

        for idx, deg in enumerate(degrees):
            self.assertEqual(deg, 4, f"Vertex {idx} has degree {deg}, expected 4")

    def test_canonical_edge_lengths(self):
        """Canonical edge length in [-1, 1]^4 is exactly 2.0."""
        for u, v in self.geom.edges:
            p1 = self.geom.vertices[u]
            p2 = self.geom.vertices[v]
            dist = np.linalg.norm(p1 - p2)
            self.assertAlmostEqual(dist, CANONICAL_EDGE_LENGTH, places=6)

    def test_square_faces_count(self):
        """Verify exactly 24 square 2D faces."""
        faces = self.geom.faces
        self.assertEqual(len(faces), 24)
        for face in faces:
            self.assertEqual(len(face), 4)

    def test_eight_cubic_cells(self):
        """Verify exactly 8 cubic boundary cells, each with 8 vertices and 12 edges."""
        cells = self.geom.cells
        self.assertEqual(len(cells), 8)
        for name, data in cells.items():
            verts = data['vertex_indices']
            edges = data['edges']
            self.assertEqual(len(verts), 8, f"Cell {name} has {len(verts)} vertices, expected 8")
            self.assertEqual(len(edges), 12, f"Cell {name} has {len(edges)} edges, expected 12")

    def test_tracked_cells_and_connecting_edges_partition(self):
        """
        Tracked Cell A (w=-1) and Cell B (w=+1) must partition the 32 edges:
        12 (Cell A) + 12 (Cell B) + 8 (connecting) = 32 edges.
        """
        self.assertEqual(len(self.geom.cell_a_edges), 12)
        self.assertEqual(len(self.geom.cell_b_edges), 12)
        self.assertEqual(len(self.geom.connecting_edges), 8)

        all_tracked_edges = set(self.geom.cell_a_edges) | set(self.geom.cell_b_edges) | set(self.geom.connecting_edges)
        all_geom_edges = set(self.geom.edges)
        self.assertEqual(all_tracked_edges, all_geom_edges)

    def test_vertex_immutability(self):
        """Canonical vertices array must be write-protected."""
        with self.assertRaises(ValueError):
            self.geom.vertices[0, 0] = 999.0


if __name__ == '__main__':
    unittest.main()

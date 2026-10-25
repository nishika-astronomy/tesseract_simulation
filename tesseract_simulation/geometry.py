"""
Mathematical definition of the 4-dimensional hypercube (tesseract).

Provides canonical vertices in [-1, +1]^4, algorithmic edge generation via
Hamming distance, cubic cell identification, square face detection,
and invariant validation.
"""

from typing import List, Tuple, Dict, Set
import numpy as np

# Canonical constants
NUM_VERTICES: int = 16
NUM_EDGES: int = 32
NUM_FACES: int = 24
NUM_CELLS: int = 8
CANONICAL_EDGE_LENGTH: float = 2.0


def generate_canonical_vertices() -> np.ndarray:
    """
    Generate all 16 canonical vertices of the 4D hypercube [-1, +1]^4.
    Returned as an immutable float64 array of shape (16, 4).
    Ordering: standard binary/sign progression with x, y, z, w.
    """
    coords = [-1.0, 1.0]
    vertices = []
    # Loop w, z, y, x so binary order is consistent
    for w in coords:
        for z in coords:
            for y in coords:
                for x in coords:
                    vertices.append([x, y, z, w])

    v_arr = np.array(vertices, dtype=np.float64)
    v_arr.flags.writeable = False  # Ensure canonical vertices remain immutable
    return v_arr


def generate_edges(vertices: np.ndarray) -> List[Tuple[int, int]]:
    """
    Generate the 32 unique undirected edges algorithmically.
    Two vertices are connected if and only if their coordinates differ
    in exactly one coordinate (Hamming distance == 1).
    """
    edges: List[Tuple[int, int]] = []
    n = len(vertices)

    for i in range(n):
        for j in range(i + 1, n):
            # Coordinates differ in sign: count how many coordinates differ
            diff = np.abs(vertices[i] - vertices[j])
            # For coordinates in {-1, 1}, diff is 2 where they differ, 0 where equal
            differing_coords = np.sum(diff > 1e-5)
            if differing_coords == 1:
                edges.append((i, j))

    return edges


def generate_square_faces(vertices: np.ndarray, edges: List[Tuple[int, int]]) -> List[Tuple[int, int, int, int]]:
    """
    Identify all 24 2D square faces of the tesseract.
    A square face is formed by 4 vertices where 2 coordinates are fixed
    and 2 coordinates vary over {-1, 1}^2.
    """
    faces: List[Tuple[int, int, int, int]] = []
    # For each pair of coordinates (fixed_c1, fixed_c2)
    # and each value pair in {-1, 1}^2
    coords = [-1.0, 1.0]
    for c1 in range(4):
        for c2 in range(c1 + 1, 4):
            for v1 in coords:
                for v2 in coords:
                    face_verts = []
                    for idx, v in enumerate(vertices):
                        if abs(v[c1] - v1) < 1e-5 and abs(v[c2] - v2) < 1e-5:
                            face_verts.append(idx)
                    if len(face_verts) == 4:
                        faces.append(tuple(sorted(face_verts)))  # type: ignore

    # Deduplicate
    unique_faces = list(set(faces))
    return sorted(unique_faces)


def identify_cubic_cells(vertices: np.ndarray) -> Dict[str, Dict[str, object]]:
    """
    Identify the 8 boundary cubic cells of the tesseract.
    Each cell corresponds to fixing one of the 4 coordinates to -1 or +1,
    while the remaining 3 coordinates freely take values in {-1, 1}.

    Returns a dictionary mapping cell names (e.g., 'w=-1', 'w=+1') to:
        - 'coord_index': int (0 for x, 1 for y, 2 for z, 3 for w)
        - 'value': float (-1.0 or +1.0)
        - 'vertex_indices': List[int] (8 vertex indices)
        - 'edges': List[Tuple[int, int]] (12 internal edges)
    """
    axis_names = ['x', 'y', 'z', 'w']
    cells: Dict[str, Dict[str, object]] = {}

    for axis_idx, axis in enumerate(axis_names):
        for val in [-1.0, 1.0]:
            label = f"{axis}={'+1' if val > 0 else '-1'}"
            cell_verts = [
                idx for idx, v in enumerate(vertices)
                if abs(v[axis_idx] - val) < 1e-5
            ]
            vert_set = set(cell_verts)

            # Find the 12 internal edges of this cube
            cell_edges = []
            for i in cell_verts:
                for j in cell_verts:
                    if i < j:
                        diff = np.abs(vertices[i] - vertices[j])
                        if np.sum(diff > 1e-5) == 1:
                            cell_edges.append((i, j))

            cells[label] = {
                'axis': axis,
                'coord_index': axis_idx,
                'value': val,
                'vertex_indices': sorted(cell_verts),
                'edges': cell_edges,
            }

    return cells


class TesseractGeometry:
    """
    Encapsulates the canonical, immutable geometry of the 4D hypercube.
    Provides verified vertex, edge, face, and cell connectivity.
    """

    def __init__(self):
        self.vertices = generate_canonical_vertices()
        self.edges = generate_edges(self.vertices)
        self.faces = generate_square_faces(self.vertices, self.edges)
        self.cells = identify_cubic_cells(self.vertices)

        # Tracked cells for nested-cube perspective demonstration:
        # Cell A: w = -1 (inner/outer depending on rotation)
        # Cell B: w = +1
        self.cell_a_label = "w=-1"
        self.cell_b_label = "w=+1"
        self.cell_a_indices: List[int] = self.cells[self.cell_a_label]['vertex_indices']  # type: ignore
        self.cell_b_indices: List[int] = self.cells[self.cell_b_label]['vertex_indices']  # type: ignore

        self.cell_a_edges: List[Tuple[int, int]] = self.cells[self.cell_a_label]['edges']  # type: ignore
        self.cell_b_edges: List[Tuple[int, int]] = self.cells[self.cell_b_label]['edges']  # type: ignore

        # The 8 connecting edges between Cell A and Cell B:
        # These connect corresponding vertices with same (x, y, z) but w=-1 and w=+1
        cell_a_set = set(self.cell_a_indices)
        cell_b_set = set(self.cell_b_indices)
        self.connecting_edges: List[Tuple[int, int]] = [
            (u, v) for (u, v) in self.edges
            if (u in cell_a_set and v in cell_b_set) or (v in cell_a_set and u in cell_b_set)
        ]

        # Verify invariants on construction
        self.validate_invariants()

    def validate_invariants(self) -> bool:
        """
        Verify all mathematical invariants of the canonical tesseract.
        Raises AssertionError if any invariant fails.
        """
        assert len(self.vertices) == NUM_VERTICES, f"Expected {NUM_VERTICES} vertices, got {len(self.vertices)}"
        assert len(self.edges) == NUM_EDGES, f"Expected {NUM_EDGES} edges, got {len(self.edges)}"
        assert len(self.faces) == NUM_FACES, f"Expected {NUM_FACES} faces, got {len(self.faces)}"
        assert len(self.cells) == NUM_CELLS, f"Expected {NUM_CELLS} cells, got {len(self.cells)}"

        # 4 incident edges per vertex
        for v_idx in range(NUM_VERTICES):
            incident = [e for e in self.edges if e[0] == v_idx or e[1] == v_idx]
            assert len(incident) == 4, f"Vertex {v_idx} has {len(incident)} incident edges, expected 4"

        # Canonical edge lengths == 2.0
        for u, v in self.edges:
            length = np.linalg.norm(self.vertices[u] - self.vertices[v])
            assert abs(length - CANONICAL_EDGE_LENGTH) < 1e-7, (
                f"Edge ({u}, {v}) length {length} != {CANONICAL_EDGE_LENGTH}"
            )

        # 8 cubic cells each have 8 vertices and 12 edges
        for name, cell_data in self.cells.items():
            verts = cell_data['vertex_indices']
            edges = cell_data['edges']
            assert len(verts) == 8, f"Cell {name} has {len(verts)} vertices, expected 8"
            assert len(edges) == 12, f"Cell {name} has {len(edges)} edges, expected 12"

        # Tracked cells A and B + connecting edges partition the 32 edges exactly:
        # 12 (Cell A) + 12 (Cell B) + 8 (connecting) = 32 edges
        assert len(self.cell_a_edges) == 12, "Cell A must have 12 edges"
        assert len(self.cell_b_edges) == 12, "Cell B must have 12 edges"
        assert len(self.connecting_edges) == 8, "Connecting edges must be exactly 8"

        return True

    def get_edge_classification(self, u: int, v: int) -> str:
        """
        Classify an edge for color-coding:
        'cell_a': internal to Cell A
        'cell_b': internal to Cell B
        'connecting': connects Cell A and Cell B
        'other': any other edge
        """
        edge_pair = (min(u, v), max(u, v))
        if edge_pair in self.cell_a_edges:
            return 'cell_a'
        if edge_pair in self.cell_b_edges:
            return 'cell_b'
        if edge_pair in self.connecting_edges:
            return 'connecting'
        return 'other'

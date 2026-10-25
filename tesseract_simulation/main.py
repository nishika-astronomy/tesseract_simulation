"""
Main application entry point for the Tesseract 4D Hypercube Simulation.

Coordinates:
  - Pygame display and clock initialization
  - Variable delta-time animation loop
  - Continuous 4D rotation matrix compilation
  - Mathematical 4D -> 3D -> 2D projection pipeline
  - Real-time size-exchange metric telemetry
  - Rendering and user input management
"""

import sys
import os

# Ensure simulation directory is in python search path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

import math
import time
import numpy as np
import pygame

from config import (
    SimulationConfig, DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT,
    TARGET_FPS, WINDOW_TITLE
)
from geometry import TesseractGeometry
from rotations import compose_rotations
from projection import TesseractProjectionPipeline
from renderer import TesseractRenderer
from controls import InputController


def compute_cell_projected_size(
    cell_indices: list,
    screen_coords: np.ndarray,
    valid_mask: np.ndarray,
    cell_edges: list
) -> dict:
    """
    Compute apparent projected size metrics for a cell:
      - Bounding box width = max(x) - min(x)
      - Bounding box height = max(y) - min(y)
      - Geometric size = sqrt(width * height)
      - Mean projected edge length of the 12 internal edges
    """
    valid_cell_indices = [idx for idx in cell_indices if valid_mask[idx]]
    if len(valid_cell_indices) < 2:
        return {
            'width': 0.0,
            'height': 0.0,
            'size': 0.0,
            'mean_edge_len': 0.0,
            'valid_count': len(valid_cell_indices)
        }

    coords = screen_coords[valid_cell_indices]
    min_x = np.min(coords[:, 0])
    max_x = np.max(coords[:, 0])
    min_y = np.min(coords[:, 1])
    max_y = np.max(coords[:, 1])

    width = max(0.0, float(max_x - min_x))
    height = max(0.0, float(max_y - min_y))
    size = math.sqrt(width * height)

    # Edge length metrics
    edge_lengths = []
    for u, v in cell_edges:
        if valid_mask[u] and valid_mask[v]:
            p1 = screen_coords[u]
            p2 = screen_coords[v]
            edge_lengths.append(float(np.linalg.norm(p1 - p2)))

    mean_edge_len = float(np.mean(edge_lengths)) if edge_lengths else 0.0

    return {
        'width': width,
        'height': height,
        'size': size,
        'mean_edge_len': mean_edge_len,
        'valid_count': len(valid_cell_indices)
    }


def run_simulation():
    """Initialize and run the native Pygame desktop simulation."""
    pygame.init()
    pygame.display.set_caption(WINDOW_TITLE)

    width = DEFAULT_WINDOW_WIDTH
    height = DEFAULT_WINDOW_HEIGHT
    screen = pygame.display.set_mode((width, height), pygame.RESIZABLE | pygame.DOUBLEBUF)

    clock = pygame.time.Clock()

    # 1. Instantiate Canonical Geometry (immutable)
    geometry = TesseractGeometry()

    # 2. Instantiate Config, Pipeline, Renderer, Controller
    config = SimulationConfig()
    pipeline = TesseractProjectionPipeline(d4=config.d4, d3=config.d3, zoom=config.zoom)
    renderer = TesseractRenderer(geometry, width=width, height=height)
    controller = InputController(config, renderer)

    running = True
    prev_time = time.perf_counter()

    while running:
        # Time management
        current_time = time.perf_counter()
        dt = current_time - prev_time
        prev_time = current_time

        # Clamp dt to avoid huge jumps if window dragged or minimized
        dt = min(dt, 0.1)

        # Event handling
        for event in pygame.event.get():
            if event.type == pygame.VIDEORESIZE:
                width, height = event.w, event.h
                screen = pygame.display.set_mode((width, height), pygame.RESIZABLE | pygame.DOUBLEBUF)
                renderer.resize(width, height)
            else:
                if not controller.handle_event(event):
                    running = False

        if not running:
            break

        # Animation state update
        if not config.is_paused and config.auto_rotate:
            for plane, is_active in config.active_planes.items():
                if is_active:
                    speed = config.plane_speeds.get(plane, 0.5) * config.speed_multiplier
                    config.angles[plane] = (config.angles[plane] + speed * dt) % (2.0 * math.pi)

        # Starfield particle update
        if config.show_stars:
            renderer.starfield.update(dt)

        # Update projection pipeline parameters from config
        pipeline.d4 = config.d4
        pipeline.d3 = config.d3
        pipeline.zoom = config.zoom
        pipeline.perspective_4d = config.perspective_4d
        pipeline.perspective_3d = config.perspective_3d
        pipeline.yaw = config.cam_yaw
        pipeline.pitch = config.cam_pitch
        pipeline.auto_fit_viewport = getattr(config, 'auto_fit_viewport', True)

        # Construct total 4D rotation matrix for this frame
        R_4d = compose_rotations(config.angles, config.active_planes)

        # Run complete 4D -> 3D -> 2D projection pipeline
        v_4d, v_3d, screen_coords, valid_mask, depths = pipeline.process(
            geometry.vertices,
            R_4d,
            width,
            height
        )

        # Compute Size Exchange Telemetry
        metrics_a = compute_cell_projected_size(
            geometry.cell_a_indices, screen_coords, valid_mask, geometry.cell_a_edges
        )
        metrics_b = compute_cell_projected_size(
            geometry.cell_b_indices, screen_coords, valid_mask, geometry.cell_b_edges
        )

        size_a = metrics_a['size']
        size_b = metrics_b['size']
        if abs(size_a - size_b) < 1.0:
            larger_cell = "Equal / Crossing"
        elif size_a > size_b:
            ratio = size_a / max(size_b, 1e-4)
            larger_cell = f"Cell A Cyan ({ratio:.2f}x)"
        else:
            ratio = size_b / max(size_a, 1e-4)
            larger_cell = f"Cell B Magenta ({ratio:.2f}x)"

        metrics = {
            'size_a': size_a,
            'size_b': size_b,
            'mean_edge_a': metrics_a['mean_edge_len'],
            'mean_edge_b': metrics_b['mean_edge_len'],
            'larger_cell': larger_cell
        }

        # Render frame
        renderer.render(
            screen,
            screen_coords,
            valid_mask,
            depths,
            v_4d,
            config,
            clock.get_fps(),
            metrics
        )

        # Draw UI overlay buttons
        controller.draw_ui(screen)

        pygame.display.flip()
        clock.tick(TARGET_FPS)

    pygame.quit()


if __name__ == "__main__":
    run_simulation()

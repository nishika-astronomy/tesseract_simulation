"""
Cosmic visual effects: starfield background, bounded motion trails, and glow shaders.
"""

from typing import List, Tuple, Deque, Optional
from collections import deque
import random
import math
import numpy as np


class Starfield:
    """
    Renders a sparse, subtle cosmic starfield background (50 stars)
    with low alpha to maintain focus on the 4D geometry.
    """

    def __init__(self, count: int = 50, width: int = 1100, height: int = 800):
        self.width = width
        self.height = height
        self.stars: List[dict] = []
        random.seed(42)  # Deterministic seed for reproducible aesthetic background
        for _ in range(count):
            self.stars.append({
                'x': random.uniform(0, width),
                'y': random.uniform(0, height),
                'size': 1,
                'base_alpha': random.randint(20, 70),  # Subtle, non-intrusive
                'twinkle_speed': random.uniform(0.6, 1.8),
                'phase': random.uniform(0, 2 * math.pi),
                'color_tint': random.choice([
                    (140, 160, 210), # cool muted blue
                    (180, 190, 220), # soft white
                ])
            })

    def resize(self, width: int, height: int):
        scale_x = width / max(self.width, 1)
        scale_y = height / max(self.height, 1)
        self.width = width
        self.height = height
        for s in self.stars:
            s['x'] = (s['x'] * scale_x) % width
            s['y'] = (s['y'] * scale_y) % height

    def update(self, dt: float):
        for s in self.stars:
            s['phase'] += s['twinkle_speed'] * dt

    def draw(self, surface):
        """Draw stars on a Pygame surface."""
        import pygame
        for s in self.stars:
            brightness = (math.sin(s['phase']) + 1.0) / 2.0  # [0, 1]
            alpha = int(s['base_alpha'] * (0.6 + 0.4 * brightness))
            r, g, b = s['color_tint']
            color = (
                min(255, int(r * alpha / 255)),
                min(255, int(g * alpha / 255)),
                min(255, int(b * alpha / 255))
            )
            x, y = int(s['x']), int(s['y'])
            if s['size'] == 1:
                surface.set_at((x, y), color)
            else:
                pygame.draw.circle(surface, color, (x, y), 1)


class MotionTrails:
    """
    Maintains a strictly bounded buffer of recent wireframe positions
    to render motion trails that illustrate 4D rotation trajectories without
    obscuring the primary current-frame geometry.
    """

    def __init__(self, max_length: int = 4):
        self.max_length = max_length
        # Deque of tuples: (screen_coords_copy, valid_mask_copy)
        self.history: Deque[Tuple[np.ndarray, np.ndarray]] = deque(maxlen=max_length)

    def add_frame(self, screen_coords: np.ndarray, valid_mask: np.ndarray):
        """Append a copy of current screen coordinates."""
        self.history.append((screen_coords.copy(), valid_mask.copy()))

    def clear(self):
        """Clear all historical frames immediately (e.g. upon reset)."""
        self.history.clear()

    def set_max_length(self, length: int):
        self.max_length = max(1, min(length, 16))
        new_deque = deque(self.history, maxlen=self.max_length)
        self.history = new_deque

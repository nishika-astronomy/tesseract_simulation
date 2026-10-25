"""
Configuration and constants for the 4D Tesseract simulation.
"""

from dataclasses import dataclass, field
from typing import Tuple, Dict

# Screen and display defaults
DEFAULT_WINDOW_WIDTH: int = 1100
DEFAULT_WINDOW_HEIGHT: int = 800
TARGET_FPS: int = 60
WINDOW_TITLE: str = "Tesseract 4D Hypercube Simulation"

# Color palette: Permanent, scientifically consistent palette
COLOR_BG: Tuple[int, int, int] = (6, 8, 20)             # Deep navy/black void
COLOR_STARS: Tuple[int, int, int] = (140, 160, 200)     # Subtle, sparse starlight
COLOR_GRID: Tuple[int, int, int] = (16, 22, 38)         # Subtle spatial grid

# Tesseract components (Permanent color identities)
COLOR_CELL_A: Tuple[int, int, int] = (53, 232, 242)     # Cyan #35E8F2 (Tracked cell w = -1)
COLOR_CELL_B: Tuple[int, int, int] = (232, 74, 255)    # Magenta #E84AFF (Tracked cell w = +1)
COLOR_CONNECTING: Tuple[int, int, int] = (102, 139, 255) # Blue #668BFF (Connecting edges)
COLOR_NEUTRAL_EDGE: Tuple[int, int, int] = (102, 139, 255) # Blue #668BFF
COLOR_VERTEX: Tuple[int, int, int] = (255, 255, 255)    # Crisp white vertex centers
COLOR_VERTEX_GLOW: Tuple[int, int, int] = (53, 232, 242) # Subtle cyan halo

# UI & HUD (White & muted grey interface text)
COLOR_UI_BG: Tuple[int, int, int, int] = (8, 12, 24, 210) # Translucent panel
COLOR_UI_BORDER: Tuple[int, int, int] = (35, 50, 85)
COLOR_UI_TEXT: Tuple[int, int, int] = (240, 245, 255)   # White
COLOR_UI_ACCENT: Tuple[int, int, int] = (53, 232, 242)  # Cyan #35E8F2
COLOR_UI_MUTED: Tuple[int, int, int] = (140, 160, 185)  # Muted grey

# Projection defaults
D4_DEFAULT: float = 3.2
D4_MIN: float = 2.25
D4_MAX: float = 8.0

D3_DEFAULT: float = 4.5
D3_MIN: float = 2.0
D3_MAX: float = 12.0

# Viewport-safe zoom (fits comfortably within window without clipping)
ZOOM_DEFAULT: float = 175.0
ZOOM_MIN: float = 80.0
ZOOM_MAX: float = 450.0

NEAR_CLIP_4D: float = 0.25
NEAR_CLIP_3D: float = 0.25

# Numerical precision tolerance
EPSILON: float = 1e-7

# Canonical tesseract scale
CANONICAL_SCALE: float = 1.0  # Vertices in [-1, 1]^4, edge length = 2.0

# 4D coordinate planes
ROTATION_PLANES = ("XY", "XZ", "XW", "YZ", "YW", "ZW")

@dataclass
class SimulationConfig:
    """Dynamic simulation state and user preferences."""
    # Animation
    is_paused: bool = False
    auto_rotate: bool = True
    speed_multiplier: float = 1.0

    # Rotation velocities (radians per second)
    # Default: controlled, steady rotation in XW for clear inner/outer cube size exchange
    plane_speeds: Dict[str, float] = field(default_factory=lambda: {
        "XY": 0.0,
        "XZ": 0.0,
        "XW": 0.45,    # Smooth, steady primary 4D rotation
        "YZ": 0.0,     # Kept at 0.0 by default to prevent chaotic tumbling
        "YW": 0.0,
        "ZW": 0.0,
    })

    # Active rotation planes toggle (Primary XW active by default)
    active_planes: Dict[str, bool] = field(default_factory=lambda: {
        "XY": False,
        "XZ": False,
        "XW": True,
        "YZ": False,
        "YW": False,
        "ZW": False,
    })

    # Current rotation angles (accumulated in radians)
    angles: Dict[str, float] = field(default_factory=lambda: {
        plane: 0.0 for plane in ROTATION_PLANES
    })

    # Projection settings
    perspective_4d: bool = True
    d4: float = D4_DEFAULT
    perspective_3d: bool = True
    d3: float = D3_DEFAULT
    zoom: float = ZOOM_DEFAULT
    auto_fit_viewport: bool = True

    # 3D Orbit Camera angles (radians)
    cam_yaw: float = 0.35
    cam_pitch: float = 0.25

    # Visual toggles (Clean, uncluttered defaults)
    show_glow: bool = True
    show_vertices: bool = True
    show_stars: bool = True
    show_trails: bool = False   # Disabled by default per Section 5
    show_hud: bool = True
    show_advanced: bool = False # Collapsible advanced controls per Section 7

    # Trail length (bounded)
    trail_length: int = 4

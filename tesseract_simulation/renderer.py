"""
Pygame-based scientific visualization renderer for the 4D Tesseract.

Features:
  - Antialiased wireframe rendering with depth cues
  - Distinct color-coding for tracked cubic Cell A (cyan), Cell B (violet),
    and connecting edges (electric blue)
  - Restrained, lightweight multi-pass glow effect without per-frame heavy blur
  - Antialiased vertex markers with glowing halos
  - Bounded motion trails
  - Scientific telemetry HUD overlay with real-time size metrics
"""

from typing import Tuple, List, Optional
import math
import numpy as np
import pygame

from config import (
    COLOR_BG, COLOR_CELL_A, COLOR_CELL_B, COLOR_CONNECTING,
    COLOR_NEUTRAL_EDGE, COLOR_VERTEX, COLOR_VERTEX_GLOW,
    COLOR_UI_BG, COLOR_UI_BORDER, COLOR_UI_TEXT, COLOR_UI_ACCENT,
    COLOR_UI_MUTED
)
from geometry import TesseractGeometry
from effects import Starfield, MotionTrails


class TesseractRenderer:
    """
    Renders 4D tesseract projections to a Pygame screen surface.
    """

    def __init__(self, geometry: TesseractGeometry, width: int = 1100, height: int = 800):
        self.geometry = geometry
        self.width = width
        self.height = height
        self.starfield = Starfield(count=140, width=width, height=height)
        self.trails = MotionTrails(max_length=6)

        # Pre-initialize fonts
        pygame.font.init()
        self.font_main = pygame.font.SysFont("Consolas, Courier, monospace", 13)
        self.font_title = pygame.font.SysFont("Consolas, Courier, monospace", 16, bold=True)
        self.font_header = pygame.font.SysFont("Consolas, Courier, monospace", 12)

        # Alpha overlay surface for glow and HUD
        self.glow_surface = pygame.Surface((width, height), pygame.SRCALPHA)

    def resize(self, width: int, height: int):
        self.width = max(width, 400)
        self.height = max(height, 300)
        self.starfield.resize(self.width, self.height)
        self.glow_surface = pygame.Surface((self.width, self.height), pygame.SRCALPHA)

    def get_edge_color(self, u: int, v: int) -> Tuple[int, int, int]:
        """Determine base RGB color based on cell classification."""
        classification = self.geometry.get_edge_classification(u, v)
        if classification == 'cell_a':
            return COLOR_CELL_A
        elif classification == 'cell_b':
            return COLOR_CELL_B
        elif classification == 'connecting':
            return COLOR_CONNECTING
        else:
            return COLOR_NEUTRAL_EDGE

    def render(
        self,
        surface: pygame.Surface,
        screen_coords: np.ndarray,
        valid_mask: np.ndarray,
        depths: np.ndarray,
        v_4d: np.ndarray,
        config,
        fps: float,
        metrics: Optional[dict] = None
    ):
        """
        Main render entrypoint.
        """
        # 1. Clear background
        surface.fill(COLOR_BG)

        # 2. Draw subtle starfield background
        if config.show_stars:
            self.starfield.draw(surface)

        # Only clear glow surface once per frame if glow or trails are enabled
        needs_glow_surface = config.show_glow or config.show_trails
        if needs_glow_surface:
            self.glow_surface.fill((0, 0, 0, 0))

        # 3. Motion trails (if enabled)
        if config.show_trails:
            self.trails.add_frame(screen_coords, valid_mask)
            self._render_trails(surface)

        # 4. Render Wireframe Edges
        self._render_edges(surface, screen_coords, valid_mask, depths, config.show_glow)

        # 5. Render Vertices
        if config.show_vertices:
            self._render_vertices(surface, screen_coords, valid_mask, depths, config.show_glow)

        # Blit combined glow/trails surface once
        if needs_glow_surface:
            surface.blit(self.glow_surface, (0, 0))

        # 6. Render HUD Overlay
        if config.show_hud:
            self._render_hud(surface, config, fps, metrics)

    def _render_trails(self, surface: pygame.Surface):
        """Render subtle, short fading motion trail frames (bounded to 4 frames max)."""
        trail_frames = list(self.trails.history)
        num_frames = len(trail_frames)
        if num_frames <= 1:
            return

        for f_idx, (t_coords, t_mask) in enumerate(trail_frames[:-1]):
            fade_factor = (f_idx + 1) / (num_frames + 1)
            alpha = int(22 * fade_factor)
            if alpha < 4:
                continue

            for u, v in self.geometry.edges:
                if t_mask[u] and t_mask[v]:
                    p1 = (int(t_coords[u, 0]), int(t_coords[u, 1]))
                    p2 = (int(t_coords[v, 0]), int(t_coords[v, 1]))
                    base_color = self.get_edge_color(u, v)
                    trail_color = (
                        base_color[0],
                        base_color[1],
                        base_color[2],
                        alpha
                    )
                    pygame.draw.line(self.glow_surface, trail_color, p1, p2, 1)

    def _render_edges(
        self,
        surface: pygame.Surface,
        screen_coords: np.ndarray,
        valid_mask: np.ndarray,
        depths: np.ndarray,
        show_glow: bool
    ):
        """
        Draw 32 tesseract edges with exact, permanent color identities.
        Colors are never modulated by depth, angle, or lighting.
        """
        edge_data = []
        for u, v in self.geometry.edges:
            if valid_mask[u] and valid_mask[v]:
                p1 = (screen_coords[u, 0], screen_coords[u, 1])
                p2 = (screen_coords[v, 0], screen_coords[v, 1])
                # Bounds check inside window
                if (0 <= p1[0] < self.width or 0 <= p2[0] < self.width) and \
                   (0 <= p1[1] < self.height or 0 <= p2[1] < self.height):
                    avg_depth = (depths[u] + depths[v]) / 2.0
                    edge_data.append((avg_depth, u, v, p1, p2))

        # Sort back-to-front
        edge_data.sort(key=lambda item: item[0])

        # 1. Subtle Glow Pass (preserves exact edge color identity)
        if show_glow and len(edge_data) > 0:
            for _, u, v, p1, p2 in edge_data:
                base_color = self.get_edge_color(u, v)
                # Soft outer glow line (thickness 3, low alpha 24)
                glow_color = (base_color[0], base_color[1], base_color[2], 24)
                ip1 = (int(round(p1[0])), int(round(p1[1])))
                ip2 = (int(round(p2[0])), int(round(p2[1])))
                pygame.draw.line(self.glow_surface, glow_color, ip1, ip2, 3)

        # 2. Crisp Core Lines Pass (Exact permanent color, no depth dimming)
        for _, u, v, p1, p2 in edge_data:
            base_color = self.get_edge_color(u, v)
            classification = self.geometry.get_edge_classification(u, v)

            # Smooth antialiased line
            pygame.draw.aaline(surface, base_color, p1, p2, 1)

            # Core line: Cell A (#35E8F2), Cell B (#E84AFF), and connecting edges (#668BFF)
            ip1 = (int(round(p1[0])), int(round(p1[1])))
            ip2 = (int(round(p2[0])), int(round(p2[1])))
            if classification in ('cell_a', 'cell_b'):
                pygame.draw.line(surface, base_color, ip1, ip2, 2)
            elif classification == 'connecting':
                pygame.draw.line(surface, base_color, ip1, ip2, 2)
            else:
                pygame.draw.line(surface, base_color, ip1, ip2, 1)

    def _render_vertices(
        self,
        surface: pygame.Surface,
        screen_coords: np.ndarray,
        valid_mask: np.ndarray,
        depths: np.ndarray,
        show_glow: bool
    ):
        """Draw 16 vertices with permanent color identity halo and crisp white center."""
        for i in range(len(screen_coords)):
            if not valid_mask[i]:
                continue
            x, y = screen_coords[i, 0], screen_coords[i, 1]
            if not (0 <= x < self.width and 0 <= y < self.height):
                continue

            ix, iy = int(round(x)), int(round(y))

            # Determine halo color based on original cell identity
            if i in self.geometry.cell_a_indices:
                halo_color = (COLOR_CELL_A[0], COLOR_CELL_A[1], COLOR_CELL_A[2], 40)
            elif i in self.geometry.cell_b_indices:
                halo_color = (COLOR_CELL_B[0], COLOR_CELL_B[1], COLOR_CELL_B[2], 40)
            else:
                halo_color = (COLOR_CONNECTING[0], COLOR_CONNECTING[1], COLOR_CONNECTING[2], 30)

            # Subtle glow halo
            if show_glow:
                pygame.draw.circle(self.glow_surface, halo_color, (ix, iy), 4)

            # Crisp center point
            pygame.draw.circle(surface, COLOR_VERTEX, (ix, iy), 2)

    def _render_hud(self, surface: pygame.Surface, config, fps: float, metrics: Optional[dict]):
        """
        Section 7: Compact HUD containing:
          - FPS
          - Active rotation plane(s) & angular velocity
          - 4D projection mode & d4 distance
          - 3D camera distance d3
          - Nested-cube apparent outer/inner telemetry
        """
        show_adv = getattr(config, 'show_advanced', False)
        panel_w = 260
        panel_h = 230 if show_adv else 155
        panel_x = 16
        panel_y = 16

        # Draw translucent panel background
        panel_surf = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
        panel_surf.fill(COLOR_UI_BG)
        pygame.draw.rect(panel_surf, COLOR_UI_BORDER, (0, 0, panel_w, panel_h), 1, border_radius=6)
        surface.blit(panel_surf, (panel_x, panel_y))

        # Determine active plane string & velocity
        active_list = [p for p in ["XY", "XZ", "XW", "YZ", "YW", "ZW"] if config.active_planes.get(p, False)]
        if not active_list:
            planes_text = "None (Paused)"
            speed_text = "0.00 rad/s"
        else:
            planes_text = " ".join(active_list)
            # Principal plane speed
            main_plane = active_list[0]
            spd = config.plane_speeds.get(main_plane, 0.45) * config.speed_multiplier
            speed_text = f"{spd:.2f} rad/s"

        lines = [
            ("4D TESSERACT HUD", COLOR_UI_ACCENT, self.font_title),
            (f"FPS: {fps:4.1f}  |  Speed: {config.speed_multiplier:.1f}x", COLOR_UI_TEXT, self.font_main),
            (f"Plane: [{planes_text}] ({speed_text})", COLOR_UI_TEXT, self.font_main),
            (f"4D Proj: {'PERSP' if config.perspective_4d else 'ORTHO'} (d4 = {config.d4:.2f})", COLOR_UI_ACCENT, self.font_main),
            (f"3D Camera: d3 = {config.d3:.2f} (zoom {int(config.zoom)})", COLOR_UI_MUTED, self.font_main),
        ]

        if metrics:
            larger = metrics.get('larger_cell', 'N/A')
            lines.append((f"Outer: {larger}", COLOR_UI_ACCENT, self.font_main))

        if show_adv and metrics:
            lines.append(("-" * 28, COLOR_UI_MUTED, self.font_header))
            size_a = metrics.get('size_a', 0.0)
            size_b = metrics.get('size_b', 0.0)
            lines.append((f"Cell A (Cyan):    {size_a:5.1f} px", COLOR_CELL_A, self.font_header))
            lines.append((f"Cell B (Magenta): {size_b:5.1f} px", COLOR_CELL_B, self.font_header))
            lines.append((f"Camera Yaw: {math.degrees(config.cam_yaw):.0f}°  Pitch: {math.degrees(config.cam_pitch):.0f}°", COLOR_UI_MUTED, self.font_header))

        cur_y = panel_y + 10
        for text, color, font in lines:
            txt_surf = font.render(text, True, color)
            surface.blit(txt_surf, (panel_x + 10, cur_y))
            cur_y += 18

        # Draw clean bottom legend
        self._render_legend(surface)

    def _render_legend(self, surface: pygame.Surface):
        """Render permanent color legend and basic controls reminder."""
        legend_w = 400
        legend_h = 60
        legend_x = self.width - legend_w - 16
        legend_y = self.height - legend_h - 16

        panel_surf = pygame.Surface((legend_w, legend_h), pygame.SRCALPHA)
        panel_surf.fill(COLOR_UI_BG)
        pygame.draw.rect(panel_surf, COLOR_UI_BORDER, (0, 0, legend_w, legend_h), 1, border_radius=6)
        surface.blit(panel_surf, (legend_x, legend_y))

        # Color badges: Cyan #35E8F2, Magenta #E84AFF, Blue #668BFF
        pygame.draw.line(surface, COLOR_CELL_A, (legend_x + 12, legend_y + 16), (legend_x + 30, legend_y + 16), 2)
        txt_a = self.font_header.render("Cell A (w=-1)", True, COLOR_CELL_A)
        surface.blit(txt_a, (legend_x + 35, legend_y + 10))

        pygame.draw.line(surface, COLOR_CELL_B, (legend_x + 140, legend_y + 16), (legend_x + 158, legend_y + 16), 2)
        txt_b = self.font_header.render("Cell B (w=+1)", True, COLOR_CELL_B)
        surface.blit(txt_b, (legend_x + 163, legend_y + 10))

        pygame.draw.line(surface, COLOR_CONNECTING, (legend_x + 270, legend_y + 16), (legend_x + 288, legend_y + 16), 2)
        txt_conn = self.font_header.render("Connecting", True, COLOR_CONNECTING)
        surface.blit(txt_conn, (legend_x + 293, legend_y + 10))

        # Keyboard shortcuts hint
        shortcuts = "SPACE: Pause | R: Reset All | 1-6: Planes | Mouse: Orbit/Zoom"
        txt_short = self.font_header.render(shortcuts, True, COLOR_UI_MUTED)
        surface.blit(txt_short, (legend_x + 12, legend_y + 36))

"""
Interactive controls, event processing, and UI button handling for Pygame.
"""

from typing import List, Tuple, Callable, Optional
import pygame

from config import (
    SimulationConfig, ROTATION_PLANES,
    D4_MIN, D4_MAX, D3_MIN, D3_MAX, ZOOM_MIN, ZOOM_MAX,
    COLOR_UI_BG, COLOR_UI_BORDER, COLOR_UI_TEXT, COLOR_UI_ACCENT, COLOR_UI_MUTED
)


class UIButton:
    """Clickable UI button."""

    def __init__(self, rect: Tuple[int, int, int, int], label: str, action: Callable[[], None], is_active: Optional[Callable[[], bool]] = None):
        self.rect = pygame.Rect(rect)
        self.label = label
        self.action = action
        self.is_active = is_active
        self.hovered = False

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEMOTION:
            self.hovered = self.rect.collidepoint(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.action()
                return True
        return False

    def draw(self, surface: pygame.Surface, font: pygame.font.Font):
        active = self.is_active() if self.is_active else False

        # Background color
        if active:
            bg_color = (0, 100, 140, 220)
            border_color = (0, 240, 255)
            text_color = (255, 255, 255)
        elif self.hovered:
            bg_color = (30, 45, 80, 220)
            border_color = (80, 140, 220)
            text_color = (240, 245, 255)
        else:
            bg_color = (15, 22, 40, 190)
            border_color = (40, 60, 95)
            text_color = (180, 200, 230)

        # Draw button
        btn_surf = pygame.Surface((self.rect.width, self.rect.height), pygame.SRCALPHA)
        btn_surf.fill(bg_color)
        pygame.draw.rect(btn_surf, border_color, (0, 0, self.rect.width, self.rect.height), 1, border_radius=3)
        surface.blit(btn_surf, (self.rect.x, self.rect.y))

        # Draw label
        txt_surf = font.render(self.label, True, text_color)
        tx = self.rect.x + (self.rect.width - txt_surf.get_width()) // 2
        ty = self.rect.y + (self.rect.height - txt_surf.get_height()) // 2
        surface.blit(txt_surf, (tx, ty))


class InputController:
    """
    Handles user interaction via keyboard, mouse orbiting, zooming, and on-screen controls.
    """

    def __init__(self, config: SimulationConfig, renderer):
        self.config = config
        self.renderer = renderer
        self.mouse_dragging = False
        self.last_mouse_pos = (0, 0)

        # Initialize UI buttons
        pygame.font.init()
        self.btn_font = pygame.font.SysFont("Consolas, Courier, monospace", 11, bold=True)
        self.buttons: List[UIButton] = []
        self._setup_buttons()

    def _setup_buttons(self):
        """Construct interactive top toolbar buttons with clean spacing."""
        self.buttons.clear()
        bx = 280
        by = 16
        bh = 26
        gap = 5

        # 1. Play / Pause
        self.buttons.append(UIButton(
            (bx, by, 62, bh),
            "Pause",
            self.toggle_pause,
            lambda: self.config.is_paused
        ))
        bx += 62 + gap

        # 2. Complete Reset
        self.buttons.append(UIButton(
            (bx, by, 72, bh),
            "Reset All",
            self.reset_all
        ))
        bx += 72 + gap

        # 3. Rotation Speed cycle (0.5x -> 1.0x -> 1.5x -> 2.0x)
        self.buttons.append(UIButton(
            (bx, by, 62, bh),
            f"Spd:{self.config.speed_multiplier:.1f}x",
            self.cycle_speed
        ))
        bx += 62 + gap + 4

        # 4. 4D Planes toggles (XY, XZ, XW, YZ, YW, ZW)
        for plane in ROTATION_PLANES:
            p = plane
            self.buttons.append(UIButton(
                (bx, by, 38, bh),
                p,
                lambda pl=p: self.toggle_plane(pl),
                lambda pl=p: self.config.active_planes.get(pl, False)
            ))
            bx += 38 + gap

        bx += 6

        # 5. 4D Projection toggle
        self.buttons.append(UIButton(
            (bx, by, 70, bh),
            "4D Mode",
            self.toggle_4d_projection,
            lambda: self.config.perspective_4d
        ))
        bx += 70 + gap

        # 6. Glow toggle
        self.buttons.append(UIButton(
            (bx, by, 50, bh),
            "Glow",
            self.toggle_glow,
            lambda: self.config.show_glow
        ))
        bx += 50 + gap

        # 7. Trails toggle (Disabled by default)
        self.buttons.append(UIButton(
            (bx, by, 52, bh),
            "Trails",
            self.toggle_trails,
            lambda: self.config.show_trails
        ))
        bx += 52 + gap

        # 8. Collapsible Advanced Controls toggle
        self.buttons.append(UIButton(
            (bx, by, 74, bh),
            "Advanced",
            self.toggle_advanced,
            lambda: self.config.show_advanced
        ))

        # Advanced Row (if enabled)
        if self.config.show_advanced:
            abx = 280
            aby = by + bh + 6
            # d4 controls
            self.buttons.append(UIButton((abx, aby, 60, bh), "d4 -0.2", lambda: self.adjust_d4(-0.2)))
            abx += 60 + gap
            self.buttons.append(UIButton((abx, aby, 60, bh), "d4 +0.2", lambda: self.adjust_d4(0.2)))
            abx += 60 + gap + 4
            # d3 controls
            self.buttons.append(UIButton((abx, aby, 60, bh), "d3 -0.5", lambda: self.adjust_d3(-0.5)))
            abx += 60 + gap
            self.buttons.append(UIButton((abx, aby, 60, bh), "d3 +0.5", lambda: self.adjust_d3(0.5)))
            abx += 60 + gap + 4
            # Zoom controls
            self.buttons.append(UIButton((abx, aby, 62, bh), "Zoom -", lambda: self.adjust_zoom(0.85)))
            abx += 62 + gap
            self.buttons.append(UIButton((abx, aby, 62, bh), "Zoom +", lambda: self.adjust_zoom(1.15)))
            abx += 62 + gap + 4
            # 3D Mode toggle
            self.buttons.append(UIButton(
                (abx, aby, 72, bh),
                "3D Mode",
                self.toggle_3d_projection,
                lambda: self.config.perspective_3d
            ))

    def toggle_pause(self):
        self.config.is_paused = not self.config.is_paused

    def cycle_speed(self):
        speeds = [0.5, 1.0, 1.5, 2.0]
        cur = self.config.speed_multiplier
        next_idx = 0
        for i, s in enumerate(speeds):
            if abs(cur - s) < 0.1:
                next_idx = (i + 1) % len(speeds)
                break
        self.config.speed_multiplier = speeds[next_idx]
        self._setup_buttons()

    def reset_all(self):
        """Section 8: Complete reset of orientation, speeds, camera, zoom, visual settings, and trails."""
        for plane in ROTATION_PLANES:
            self.config.angles[plane] = 0.0

        self.config.plane_speeds = {
            "XY": 0.0,
            "XZ": 0.0,
            "XW": 0.45,
            "YZ": 0.0,
            "YW": 0.0,
            "ZW": 0.0,
        }

        self.config.active_planes = {
            "XY": False,
            "XZ": False,
            "XW": True,
            "YZ": False,
            "YW": False,
            "ZW": False,
        }

        self.config.cam_yaw = 0.35
        self.config.cam_pitch = 0.25
        self.config.d4 = 3.2
        self.config.d3 = 4.5
        self.config.zoom = 175.0
        self.config.speed_multiplier = 1.0

        self.config.perspective_4d = True
        self.config.perspective_3d = True
        self.config.show_glow = True
        self.config.show_vertices = True
        self.config.show_stars = True
        self.config.show_trails = False
        self.config.is_paused = False

        self.renderer.trails.clear()
        self._setup_buttons()

    def reset_camera(self):
        self.config.cam_yaw = 0.35
        self.config.cam_pitch = 0.25
        self.config.d3 = 4.5
        self.config.zoom = 175.0

    def toggle_plane(self, plane: str):
        self.config.active_planes[plane] = not self.config.active_planes.get(plane, False)

    def toggle_4d_projection(self):
        self.config.perspective_4d = not self.config.perspective_4d

    def toggle_3d_projection(self):
        self.config.perspective_3d = not self.config.perspective_3d

    def toggle_glow(self):
        self.config.show_glow = not self.config.show_glow

    def toggle_trails(self):
        self.config.show_trails = not self.config.show_trails
        self.renderer.trails.clear()

    def toggle_advanced(self):
        self.config.show_advanced = not self.config.show_advanced
        self._setup_buttons()

    def adjust_d4(self, delta: float):
        self.config.d4 = max(D4_MIN, min(D4_MAX, self.config.d4 + delta))

    def adjust_d3(self, delta: float):
        self.config.d3 = max(D3_MIN, min(D3_MAX, self.config.d3 + delta))

    def adjust_zoom(self, factor: float):
        self.config.zoom = max(ZOOM_MIN, min(ZOOM_MAX, self.config.zoom * factor))

    def handle_event(self, event: pygame.event.Event) -> bool:
        """
        Process a single Pygame event.
        Returns True if application should continue running, False if quit requested.
        """
        # Pass to UI buttons first
        for btn in self.buttons:
            if btn.handle_event(event):
                return True

        if event.type == pygame.QUIT:
            return False

        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return False
            elif event.key == pygame.K_SPACE:
                self.toggle_pause()
            elif event.key == pygame.K_r:
                self.reset_all()
            elif event.key == pygame.K_c:
                self.reset_camera()
            elif event.key == pygame.K_a:
                self.config.auto_rotate = not self.config.auto_rotate
            elif event.key == pygame.K_g:
                self.toggle_glow()
            elif event.key == pygame.K_v:
                self.config.show_vertices = not self.config.show_vertices
            elif event.key == pygame.K_p:
                self.config.show_stars = not self.config.show_stars
            elif event.key == pygame.K_t:
                self.toggle_trails()
            elif event.key == pygame.K_h:
                self.config.show_hud = not self.config.show_hud
            # Planes shortcuts: 1-6
            elif event.key == pygame.K_1:
                self.toggle_plane("XY")
            elif event.key == pygame.K_2:
                self.toggle_plane("XZ")
            elif event.key == pygame.K_3:
                self.toggle_plane("XW")
            elif event.key == pygame.K_4:
                self.toggle_plane("YZ")
            elif event.key == pygame.K_5:
                self.toggle_plane("YW")
            elif event.key == pygame.K_6:
                self.toggle_plane("ZW")
            # 4D camera distance adjustment
            elif event.key in (pygame.K_EQUALS, pygame.K_PLUS):
                self.adjust_d4(0.2)
            elif event.key in (pygame.K_MINUS, pygame.K_UNDERSCORE):
                self.adjust_d4(-0.2)
            # Speed adjustment: [ / ]
            elif event.key == pygame.K_LEFTBRACKET:
                self.config.speed_multiplier = max(0.2, self.config.speed_multiplier - 0.2)
                self._setup_buttons()
            elif event.key == pygame.K_RIGHTBRACKET:
                self.config.speed_multiplier = min(3.0, self.config.speed_multiplier + 0.2)
                self._setup_buttons()

        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:  # Left click drag start
                self.mouse_dragging = True
                self.last_mouse_pos = event.pos
            elif event.button == 4:  # Wheel up (zoom in)
                self.adjust_zoom(1.08)
            elif event.button == 5:  # Wheel down (zoom out)
                self.adjust_zoom(1.0 / 1.08)

        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:
                self.mouse_dragging = False

        elif event.type == pygame.MOUSEMOTION:
            if self.mouse_dragging:
                dx = event.pos[0] - self.last_mouse_pos[0]
                dy = event.pos[1] - self.last_mouse_pos[1]
                # Orbit camera sensitivity
                self.config.cam_yaw += dx * 0.008
                self.config.cam_pitch += dy * 0.008
                # Clamp pitch to prevent camera flipping
                self.config.cam_pitch = max(-1.45, min(1.45, self.config.cam_pitch))
                self.last_mouse_pos = event.pos

        return True

    def draw_ui(self, surface: pygame.Surface):
        """Draw toolbar buttons onto screen surface."""
        for btn in self.buttons:
            btn.draw(surface, self.btn_font)

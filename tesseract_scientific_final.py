"""
TESSERACT // 4D EXPLORATION INSTRUMENT
Single-file interactive mathematical visualisation.

Install: python -m pip install pygame numpy
Run:     python tesseract_scientific_final.py

Mouse: drag the main view to orbit; click a vertex to inspect it;
       use the sidebar switches and sliders.
Keys:   SPACE pause, R reset, 1-6 toggle XY/XZ/XW/YZ/YW/ZW,
        A auto-rotation, G grid, V vertex labels, H help, O rotation order,
        O switches between forward and reverse composition order; ESC quit.

Projection singularities are not clamped: points at/behind the viewpoint
are omitted. Edges crossing the projection boundary are currently omitted
rather than clipped, so this remains a visualisation rather than a full
projective-geometry renderer. The tesseract is mathematical, not physical.
"""

import math
import sys
from itertools import product

import numpy as np
import pygame


SIZE = (1280, 820)
FPS = 60
BG = (7, 10, 20)
PANEL = (12, 17, 31)
PANEL2 = (17, 24, 42)
BORDER = (35, 47, 69)
TEXT = (225, 234, 247)
MUTED = (125, 143, 168)
ACCENT = (106, 190, 255)
GOOD = (107, 226, 190)
AXIS_COLOURS = (
    (85, 205, 255), (164, 139, 255),
    (95, 225, 190), (255, 135, 190)
)
PLANES = ("XY", "XZ", "XW", "YZ", "YW", "ZW")
PLANE_AXES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
DEFAULT_RATES = dict(XY=.25, XZ=.18, XW=.55, YZ=.12, YW=.20, ZW=.15)


def make_geometry():
    vertices = np.array(list(product((-1., 1.), repeat=4)))
    edges = [(i, j) for i in range(16) for j in range(i + 1, 16)
             if np.count_nonzero(vertices[i] != vertices[j]) == 1]
    return vertices, edges


def rotation4(a, b, angle):
    m = np.eye(4)
    c, s = math.cos(angle), math.sin(angle)
    m[a, a] = m[b, b] = c
    m[a, b], m[b, a] = -s, s
    return m


def rotate4(vertices, angles, order=PLANES):
    """Apply plane rotations in the specified order (order matters in 4D)."""
    axis_by_name = dict(zip(PLANES, PLANE_AXES))
    out = vertices.copy()
    for name in order:
        a, b = axis_by_name[name]
        if abs(angles[name]) > 1e-12:
            out = out @ rotation4(a, b, angles[name]).T
    return out


def project4(points, distance, epsilon=1e-5):
    """Exact perspective map to w=0; points at/behind the eye are invalid.

    No denominator clamping is used. Invalid points are marked NaN so the
    renderer can omit them rather than silently changing the projection.
    """
    denominator = distance - points[:, 3]
    valid = denominator > epsilon
    factor = np.full(len(points), np.nan)
    factor[valid] = distance / denominator[valid]
    projected = np.full((len(points), 3), np.nan)
    projected[valid] = points[valid, :3] * factor[valid, None]
    return projected, valid, factor


def camera_matrix(yaw, pitch):
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    yaw_m = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    pitch_m = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return pitch_m @ yaw_m


def project3(points, width, height, distance, scale, epsilon=1e-5):
    """Exact 3D perspective projection; points behind the camera are omitted."""
    denominator = distance - points[:, 2]
    valid = np.isfinite(denominator) & (denominator > epsilon)
    factor = np.full(len(points), np.nan)
    factor[valid] = distance / denominator[valid]
    xy = np.full((len(points), 2), np.nan)
    xy[valid, 0] = width * .5 + points[valid, 0] * factor[valid] * scale
    xy[valid, 1] = height * .5 - points[valid, 1] * factor[valid] * scale
    return xy, points[:, 2], valid, factor


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def draw_text(surface, font, value, pos, colour=TEXT):
    surface.blit(font.render(str(value), True, colour), pos)


def panel_rect(surface, rect, colour, radius=8, border=None):
    pygame.draw.rect(surface, colour, rect, border_radius=radius)
    if border:
        pygame.draw.rect(surface, border, rect, 1, border_radius=radius)


def draw_toggle(surface, font, label, state, rect, number=None):
    colour = (25, 48, 67) if state else PANEL2
    panel_rect(surface, rect, colour, 7, ACCENT if state else BORDER)
    x, y, w, h = rect
    prefix = f"{number}  " if number is not None else ""
    draw_text(surface, font, prefix + label, (x + 9, y + 7),
              TEXT if state else MUTED)
    pygame.draw.circle(surface, GOOD if state else (69, 81, 101),
                       (x + w - 13, y + h // 2), 4)


def draw_slider(surface, font, label, value, low, high, rect, suffix=""):
    x, y, w, _ = rect
    draw_text(surface, font, label, (x, y), TEXT)
    value_label = font.render(f"{value:.2f}{suffix}", True, ACCENT)
    surface.blit(value_label, (x + w - value_label.get_width(), y))
    track = pygame.Rect(x, y + 27, w, 5)
    pygame.draw.rect(surface, (40, 52, 73), track, border_radius=3)
    ratio = clamp((value - low) / (high - low), 0, 1)
    pygame.draw.rect(surface, ACCENT,
                     (x, y + 27, max(4, int(w * ratio)), 5), border_radius=3)
    pygame.draw.circle(surface, TEXT, (int(x + w * ratio), y + 29), 6)
    return track


class Tesseract:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("TESSERACT // 4D Exploration Instrument")
        self.screen = pygame.display.set_mode(SIZE, pygame.RESIZABLE)
        self.clock = pygame.time.Clock()
        self.title_font = pygame.font.SysFont("consolas", 22, bold=True)
        self.font = pygame.font.SysFont("consolas", 14)
        self.small = pygame.font.SysFont("consolas", 11)
        self.vertices, self.edges = make_geometry()
        self.reset()
        self.grid = True
        self.labels = False
        self.help = True
        self.selected = None
        self.drag_view = False
        self.drag_slider = None
        self.sliders = {}
        self.toggles = {}
        self.buttons = {}
        self.running = True

    def reset(self):
        self.angles = {p: 0.0 for p in PLANES}
        self.rates = DEFAULT_RATES.copy()
        self.enabled = {p: p in ("XW", "YZ") for p in PLANES}
        self.auto = True
        self.paused = False
        self.yaw, self.pitch = -.55, .28
        self.zoom, self.d4, self.d3 = 1.0, 3.8, 6.0
        self.reverse_order = False

    def view(self):
        w, h = self.screen.get_size()
        side = min(350, max(300, int(w * .28)))
        return pygame.Rect(0, 0, w - side, h)

    def sidebar(self):
        w, h = self.screen.get_size()
        v = self.view()
        return pygame.Rect(v.width, 0, w - v.width, h)

    def projection(self):
        view = self.view()
        order = tuple(reversed(PLANES)) if self.reverse_order else PLANES
        rotated = rotate4(self.vertices, self.angles, order)
        p3, valid4, factor4 = project4(rotated, self.d4)
        p3 = p3 @ camera_matrix(self.yaw, self.pitch).T
        scale = min(view.width, view.height) * .29 * self.zoom
        p2, depth, valid3, factor3 = project3(
            p3, view.width, view.height, self.d3, scale)
        p2[valid3, 1] -= 12
        valid = valid4 & valid3
        return rotated, p3, p2, depth, valid, factor4, factor3

    def draw_scene(self):
        view = self.view()
        self.screen.fill(BG)
        if self.grid:
            for x in range(0, view.width, 40):
                pygame.draw.line(self.screen, (17, 25, 41), (x, 0),
                                 (x, view.height), 1)
            for y in range(0, view.height, 40):
                pygame.draw.line(self.screen, (17, 25, 41), (0, y),
                                 (view.width, y), 1)
        cx, cy = view.width // 2, view.height // 2
        for r in (80, 150, 220):
            pygame.draw.circle(self.screen, (19, 29, 47), (cx, cy), r, 1)

        raw, p3, p2, depth, valid, factor4, factor3 = self.projection()
        ordered = sorted(self.edges,
                         key=lambda e: (depth[e[0]] + depth[e[1]]) * .5,
                         reverse=True)
        for i, j in ordered:
            # Do not draw a projected edge through a perspective singularity.
            if not (valid[i] and valid[j]):
                continue
            axis = int(np.flatnonzero(self.vertices[i] != self.vertices[j])[0])
            d = clamp(((depth[i] + depth[j]) * .5 + 2) / 5, 0, 1)
            base = AXIS_COLOURS[axis]
            colour = tuple(int(BG[k] * (.12 + .62*d) +
                               base[k] * (1-(.12+.62*d))) for k in range(3))
            pygame.draw.line(self.screen, colour,
                             tuple(np.round(p2[i]).astype(int)),
                             tuple(np.round(p2[j]).astype(int)),
                             2 if d < .65 else 1)

        for i, point in enumerate(p2):
            if not valid[i] or not np.all(np.isfinite(point)):
                continue
            pos = tuple(np.round(point).astype(int))
            if i == self.selected:
                pygame.draw.circle(self.screen, ACCENT, pos, 11, 2)
            pygame.draw.circle(self.screen, TEXT, pos,
                               5 if i == self.selected else 3)
            if self.labels:
                draw_text(self.screen, self.small, f"V{i:02d}",
                          (pos[0] + 7, pos[1] - 8), MUTED)

        draw_text(self.screen, self.title_font, "TESSERACT", (24, 19))
        order_label = "REVERSE" if self.reverse_order else "STANDARD"
        draw_text(self.screen, self.small,
                  f"4D GEOMETRY / {order_label} ROTATION ORDER", (26, 49), MUTED)
        state = "PAUSED" if self.paused else "LIVE"
        pygame.draw.circle(self.screen, (255, 190, 105) if self.paused else GOOD,
                           (view.width - 75, 30), 4)
        draw_text(self.screen, self.small, state, (view.width - 62, 23),
                  (255, 190, 105) if self.paused else GOOD)

        fy = self.screen.get_height() - 48
        pygame.draw.line(self.screen, BORDER, (20, fy), (view.width - 20, fy))
        draw_text(self.screen, self.small, "16 VERTICES   32 EDGES   4 DIMENSIONS",
                  (24, fy + 14), MUTED)
        draw_text(self.screen, self.small, "DRAG TO ORBIT / CLICK VERTEX TO INSPECT",
                  (view.width - 335, fy + 14), MUTED)

        # Numerical checks: orthogonality and preservation of all pairwise distances.
        q = rotate4(np.eye(4), self.angles,
                    tuple(reversed(PLANES)) if self.reverse_order else PLANES)
        orth_error = float(np.max(np.abs(q.T @ q - np.eye(4))))
        original_lengths = np.array([np.linalg.norm(self.vertices[i] - self.vertices[j])
                                     for i, j in self.edges])
        rotated_lengths = np.array([np.linalg.norm(raw[i] - raw[j])
                                    for i, j in self.edges])
        length_error = float(np.max(np.abs(original_lengths - rotated_lengths)))
        panel_y = 78
        panel_rect(self.screen, pygame.Rect(20, panel_y, 300, 58), PANEL2, 8, BORDER)
        draw_text(self.screen, self.small, "NUMERICAL VALIDATION", (32, panel_y + 8), ACCENT)
        draw_text(self.screen, self.small, f"max |R^T R - I|  {orth_error:.2e}",
                  (32, panel_y + 25), GOOD if orth_error < 1e-10 else (255, 190, 105))
        draw_text(self.screen, self.small, f"max edge-length error  {length_error:.2e}",
                  (32, panel_y + 40), GOOD if length_error < 1e-10 else (255, 190, 105))

        if self.selected is not None:
            x, y = 24, self.screen.get_height() - 150
            panel_rect(self.screen, pygame.Rect(x, y, 310, 86), PANEL2, 8, BORDER)
            c = raw[self.selected]
            p = p3[self.selected]
            draw_text(self.screen, self.font, f"VERTEX V{self.selected:02d}",
                      (x + 12, y + 8), ACCENT)
            draw_text(self.screen, self.small,
                      f"4D  ({c[0]:+.3f}, {c[1]:+.3f}, {c[2]:+.3f}, {c[3]:+.3f})",
                      (x + 12, y + 29))
            if valid[self.selected]:
                draw_text(self.screen, self.small,
                          f"3D  ({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f})",
                          (x + 12, y + 46))
                draw_text(self.screen, self.small,
                          f"4D projection factor  {factor4[self.selected]:.4f}",
                          (x + 12, y + 63), MUTED)
            else:
                draw_text(self.screen, self.small,
                          "Outside the visible 4D projection half-space",
                          (x + 12, y + 48), (255, 190, 105))

    def draw_sidebar(self):
        side = self.sidebar()
        pygame.draw.rect(self.screen, PANEL, side)
        pygame.draw.line(self.screen, BORDER, (side.x, 0), (side.x, side.height))
        x, width, y = side.x + 20, side.width - 40, 18
        draw_text(self.screen, self.title_font, "CONTROL DECK", (x, y))
        y += 37
        draw_text(self.screen, self.small, "ROTATION PLANES", (x, y), MUTED)
        y += 22
        self.toggles, self.sliders, self.buttons = {}, {}, {}
        cell = (width - 8) // 2
        for i, name in enumerate(PLANES):
            rect = pygame.Rect(x + (i % 2) * (cell + 8),
                               y + (i // 2) * 35, cell, 29)
            self.toggles[name] = rect
            draw_toggle(self.screen, self.font, name, self.enabled[name],
                        rect, i + 1)
        y += 3 * 35 + 10
        pygame.draw.line(self.screen, BORDER, (x, y), (x + width, y))
        y += 12
        draw_text(self.screen, self.small, "ROTATION VELOCITY", (x, y), MUTED)
        y += 23
        # Two-column rate controls keep the complete deck visible at 820 px.
        half = (width - 10) // 2
        for row in range(3):
            for col in range(2):
                name = PLANES[row * 2 + col]
                rect = (x + col * (half + 10), y, half, 36)
                self.sliders["rate_" + name] = draw_slider(
                    self.screen, self.font, name, self.rates[name],
                    -1.5, 1.5, rect, " rad/s")
            y += 43
        pygame.draw.line(self.screen, BORDER, (x, y), (x + width, y))
        y += 12
        draw_text(self.screen, self.small, "PROJECTION & VIEW", (x, y), MUTED)
        y += 23
        settings = (
            ("zoom", "Camera zoom", self.zoom, .55, 1.7),
            ("d4", "4D projection distance", self.d4, 2.4, 7.0),
            ("d3", "3D camera distance", self.d3, 3.5, 9.0),
        )
        for key, label, value, lo, hi in settings:
            self.sliders[key] = draw_slider(
                self.screen, self.font, label, value, lo, hi,
                (x, y, width, 36))
            y += 44
        pygame.draw.line(self.screen, BORDER, (x, y), (x + width, y))
        y += 12
        draw_text(self.screen, self.small, "DISPLAY", (x, y), MUTED)
        y += 22
        states = (("auto", "AUTO ROTATION", self.auto),
                  ("grid", "REFERENCE GRID", self.grid),
                  ("labels", "VERTEX LABELS", self.labels),
                  ("help", "HELP / CONTROLS", self.help))
        for key, label, state in states:
            rect = pygame.Rect(x, y, width, 27)
            self.buttons[key] = rect
            draw_toggle(self.screen, self.font, label, state, rect)
            y += 32
        if self.help:
            y += 3
            draw_text(self.screen, self.small, "SPACE pause | R reset | 1-6 planes | O order",
                      (x, y), TEXT)
            draw_text(self.screen, self.small, "A auto | G grid | V labels | ESC quit",
                      (x, y + 17), TEXT)

    def draw(self):
        self.draw_scene()
        self.draw_sidebar()
        pygame.display.flip()

    def slider_set(self, key, mouse_x):
        track = self.sliders.get(key)
        if track is None:
            return
        t = clamp((mouse_x - track.x) / max(1, track.width), 0, 1)
        if key.startswith("rate_"):
            self.rates[key[5:]] = -1.5 + 3 * t
        elif key == "zoom":
            self.zoom = .55 + 1.15 * t
        elif key == "d4":
            self.d4 = 2.4 + 4.6 * t
        elif key == "d3":
            self.d3 = 3.5 + 5.5 * t

    def mouse_down(self, pos):
        for name, rect in self.toggles.items():
            if rect.collidepoint(pos):
                self.enabled[name] = not self.enabled[name]
                return
        for key, rect in self.buttons.items():
            if rect.collidepoint(pos):
                if key == "auto": self.auto = not self.auto
                elif key == "grid": self.grid = not self.grid
                elif key == "labels": self.labels = not self.labels
                elif key == "help": self.help = not self.help
                return
        for key, track in self.sliders.items():
            if track.inflate(12, 26).collidepoint(pos):
                self.drag_slider = key
                self.slider_set(key, pos[0])
                return
        if self.view().collidepoint(pos):
            _, _, points, _, valid, _, _ = self.projection()
            dist = np.full(16, np.inf)
            dist[valid] = np.linalg.norm(points[valid] - np.array(pos), axis=1)
            nearest = int(np.argmin(dist))
            if dist[nearest] < 14:
                self.selected = nearest
            else:
                self.selected = None
                self.drag_view = True

    def key_down(self, key):
        if key == pygame.K_ESCAPE: self.running = False
        elif key == pygame.K_SPACE: self.paused = not self.paused
        elif key == pygame.K_r:
            self.reset()
        elif key == pygame.K_a: self.auto = not self.auto
        elif key == pygame.K_g: self.grid = not self.grid
        elif key == pygame.K_v: self.labels = not self.labels
        elif key == pygame.K_h: self.help = not self.help
        elif key == pygame.K_o: self.reverse_order = not self.reverse_order
        elif pygame.K_1 <= key <= pygame.K_6:
            name = PLANES[key - pygame.K_1]
            self.enabled[name] = not self.enabled[name]

    def events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.VIDEORESIZE:
                self.screen = pygame.display.set_mode(
                    (max(900, event.w), max(650, event.h)), pygame.RESIZABLE)
            elif event.type == pygame.KEYDOWN:
                self.key_down(event.key)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                self.mouse_down(event.pos)
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                self.drag_view = False
                self.drag_slider = None
            elif event.type == pygame.MOUSEMOTION:
                if self.drag_slider:
                    self.slider_set(self.drag_slider, event.pos[0])
                elif self.drag_view:
                    dx, dy = event.rel
                    self.yaw += dx * .008
                    self.pitch = clamp(self.pitch + dy * .008, -1.35, 1.35)

    def update(self, dt):
        if self.auto and not self.paused:
            for name in PLANES:
                if self.enabled[name]:
                    self.angles[name] += self.rates[name] * dt

    def run(self):
        while self.running:
            dt = min(self.clock.tick(FPS) / 1000, .05)
            self.events()
            self.update(dt)
            self.draw()
        pygame.quit()
        sys.exit()


if __name__ == "__main__":
    Tesseract().run()

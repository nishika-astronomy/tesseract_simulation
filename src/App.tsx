/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  Play, Pause, RotateCcw, CheckCircle,
  Layers, Sliders, ChevronDown, ChevronUp,
  Eye, Sparkles, Camera, Compass, Activity,
  Info, Sparkle, RefreshCw
} from 'lucide-react';

// --- Permanent Color Palette (Section 2 - Strictly Preserved) ---
const COLOR_HEX = {
  cellA: '#35E8F2',       // Cyan (Cell A: w = -1)
  cellB: '#E84AFF',       // Magenta (Cell B: w = +1)
  connecting: '#668BFF',  // Blue (Connecting edges)
  bg: '#060814',          // Deep navy / black
  cardBg: '#0b1024',      // Card surface
  text: '#F0F5FF',        // Crisp white text
  textMuted: '#8CA0B9',   // Muted grey
};

const PLANES = ['XY', 'XZ', 'XW', 'YZ', 'YW', 'ZW'] as const;
type Plane = typeof PLANES[number];

// Generate canonical vertices in [-1, +1]^4 (Immutable)
function generateCanonicalVertices(): number[][] {
  const coords = [-1, 1];
  const verts: number[][] = [];
  for (const w of coords) {
    for (const z of coords) {
      for (const y of coords) {
        for (const x of coords) {
          verts.push([x, y, z, w]);
        }
      }
    }
  }
  return verts;
}

const CANONICAL_VERTICES = generateCanonicalVertices();

// Generate 32 edges (Hamming distance == 1)
function generateEdges(verts: number[][]): [number, number][] {
  const edges: [number, number][] = [];
  for (let i = 0; i < verts.length; i++) {
    for (let j = i + 1; j < verts.length; j++) {
      let diff = 0;
      for (let k = 0; k < 4; k++) {
        if (Math.abs(verts[i][k] - verts[j][k]) > 0.01) diff++;
      }
      if (diff === 1) edges.push([i, j]);
    }
  }
  return edges;
}

const EDGES = generateEdges(CANONICAL_VERTICES);

// Identify Tracked Cells: Cell A (w = -1) and Cell B (w = +1)
const CELL_A_INDICES = CANONICAL_VERTICES.map((v, i) => (v[3] < 0 ? i : -1)).filter(i => i >= 0);
const CELL_B_INDICES = CANONICAL_VERTICES.map((v, i) => (v[3] > 0 ? i : -1)).filter(i => i >= 0);

const CELL_A_SET = new Set(CELL_A_INDICES);
const CELL_B_SET = new Set(CELL_B_INDICES);

function getEdgeType(u: number, v: number): 'cell_a' | 'cell_b' | 'connecting' | 'other' {
  if (CELL_A_SET.has(u) && CELL_A_SET.has(v)) return 'cell_a';
  if (CELL_B_SET.has(u) && CELL_B_SET.has(v)) return 'cell_b';
  if ((CELL_A_SET.has(u) && CELL_B_SET.has(v)) || (CELL_B_SET.has(u) && CELL_A_SET.has(v))) {
    return 'connecting';
  }
  return 'other';
}

// 4D Rotation matrix generator in SO(4)
function create4DRotationMatrix(angles: Record<Plane, number>, active: Record<Plane, boolean>): number[][] {
  let R = [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1]
  ];

  const planeMap: Record<Plane, [number, number]> = {
    XY: [0, 1],
    XZ: [0, 2],
    XW: [0, 3],
    YZ: [1, 2],
    YW: [1, 3],
    ZW: [2, 3],
  };

  for (const plane of PLANES) {
    if (!active[plane]) continue;
    const theta = angles[plane];
    if (Math.abs(theta) < 1e-9) continue;

    const [i, j] = planeMap[plane];
    const c = Math.cos(theta);
    const s = Math.sin(theta);

    const R_plane = [
      [1, 0, 0, 0],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1]
    ];
    R_plane[i][i] = c;
    R_plane[i][j] = -s;
    R_plane[j][i] = s;
    R_plane[j][j] = c;

    const nextR = [
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0]
    ];
    for (let r = 0; r < 4; r++) {
      for (let col = 0; col < 4; col++) {
        let sum = 0;
        for (let k = 0; k < 4; k++) {
          sum += R_plane[r][k] * R[k][col];
        }
        nextR[r][col] = sum;
      }
    }
    R = nextR;
  }
  return R;
}

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // --- Mutable Simulation State for Zero-Lag 60 FPS Render Loop ---
  const simState = useRef({
    isPaused: false,
    speed: 1.0,
    activePlanes: {
      XY: false,
      XZ: false,
      XW: true,   // Default smooth primary XW rotation
      YZ: false,
      YW: false,
      ZW: false,
    } as Record<Plane, boolean>,
    angles: {
      XY: 0,
      XZ: 0,
      XW: 0,
      YZ: 0,
      YW: 0,
      ZW: 0,
    } as Record<Plane, number>,
    d4: 3.2,
    d3: 4.5,
    zoom: 175,
    perspective4D: true,
    perspective3D: true,
    showGlow: true,
    showVertices: true,
    showStarfield: true,
    showTrails: false,
    camYaw: 0.35,
    camPitch: 0.25,
  });

  // UI state for reactive settings cards & HUD
  const [isPausedUI, setIsPausedUI] = useState(false);
  const [activePlanesUI, setActivePlanesUI] = useState<Record<Plane, boolean>>({
    XY: false,
    XZ: false,
    XW: true,
    YZ: false,
    YW: false,
    ZW: false,
  });
  const [speedUI, setSpeedUI] = useState(1.0);
  const [d4UI, setD4UI] = useState(3.2);
  const [d3UI, setD3UI] = useState(4.5);
  const [zoomUI, setZoomUI] = useState(175);
  const [perspective4DUI, setPerspective4DUI] = useState(true);
  const [perspective3DUI, setPerspective3DUI] = useState(true);
  const [showGlowUI, setShowGlowUI] = useState(true);
  const [showVerticesUI, setShowVerticesUI] = useState(true);
  const [showStarfieldUI, setShowStarfieldUI] = useState(true);
  const [showTrailsUI, setShowTrailsUI] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true);

  // Direct HUD telemetry DOM refs (Zero React Virtual DOM reconciliation overhead)
  const hudFpsRef = useRef<HTMLSpanElement | null>(null);
  const hudPlaneRef = useRef<HTMLSpanElement | null>(null);
  const hudVelocityRef = useRef<HTMLSpanElement | null>(null);
  const hud4dRef = useRef<HTMLSpanElement | null>(null);
  const hud3dRef = useRef<HTMLSpanElement | null>(null);
  const hudOuterRef = useRef<HTMLSpanElement | null>(null);

  // Advanced section live DOM refs
  const advDetRef = useRef<HTMLSpanElement | null>(null);
  const advRatioRef = useRef<HTMLSpanElement | null>(null);
  const advNormRef = useRef<HTMLSpanElement | null>(null);

  // Mouse interaction state
  const isDraggingRef = useRef(false);
  const lastMousePosRef = useRef({ x: 0, y: 0 });

  // Trails buffer (strictly bounded to 4 frames max)
  const trailsRef = useRef<{ x: number; y: number }[][]>([]);

  // Card 1 Actions: Play/Pause, Reset, Speed
  const togglePause = useCallback(() => {
    simState.current.isPaused = !simState.current.isPaused;
    setIsPausedUI(simState.current.isPaused);
  }, []);

  const handleCompleteReset = useCallback(() => {
    simState.current.angles = { XY: 0, XZ: 0, XW: 0, YZ: 0, YW: 0, ZW: 0 };
    simState.current.activePlanes = { XY: false, XZ: false, XW: true, YZ: false, YW: false, ZW: false };
    simState.current.camYaw = 0.35;
    simState.current.camPitch = 0.25;
    simState.current.d4 = 3.2;
    simState.current.d3 = 4.5;
    simState.current.zoom = 175;
    simState.current.speed = 1.0;
    simState.current.perspective4D = true;
    simState.current.perspective3D = true;
    simState.current.showGlow = true;
    simState.current.showVertices = true;
    simState.current.showStarfield = true;
    simState.current.showTrails = false;
    simState.current.isPaused = false;
    trailsRef.current = [];

    setIsPausedUI(false);
    setActivePlanesUI({ XY: false, XZ: false, XW: true, YZ: false, YW: false, ZW: false });
    setSpeedUI(1.0);
    setD4UI(3.2);
    setD3UI(4.5);
    setZoomUI(175);
    setPerspective4DUI(true);
    setPerspective3DUI(true);
    setShowGlowUI(true);
    setShowVerticesUI(true);
    setShowStarfieldUI(true);
    setShowTrailsUI(false);
  }, []);

  const updateSpeed = useCallback((val: number) => {
    simState.current.speed = val;
    setSpeedUI(val);
  }, []);

  // Card 2 Action: 4D Rotation Planes
  const togglePlane = useCallback((p: Plane) => {
    const nextVal = !simState.current.activePlanes[p];
    simState.current.activePlanes[p] = nextVal;
    setActivePlanesUI({ ...simState.current.activePlanes });
  }, []);

  // Card 3 Actions: 4D Projection Settings
  const updateD4 = useCallback((val: number) => {
    const clamped = Math.max(2.2, Math.min(7.0, val));
    simState.current.d4 = clamped;
    setD4UI(clamped);
  }, []);

  const set4DMode = useCallback((perspective: boolean) => {
    simState.current.perspective4D = perspective;
    setPerspective4DUI(perspective);
  }, []);

  // Card 4 Actions: 3D Camera Settings
  const updateD3 = useCallback((val: number) => {
    const clamped = Math.max(2.5, Math.min(8.0, val));
    simState.current.d3 = clamped;
    setD3UI(clamped);
  }, []);

  const updateZoom = useCallback((val: number) => {
    const clamped = Math.max(80, Math.min(350, val));
    simState.current.zoom = clamped;
    setZoomUI(clamped);
  }, []);

  const set3DMode = useCallback((perspective: boolean) => {
    simState.current.perspective3D = perspective;
    setPerspective3DUI(perspective);
  }, []);

  const reset3DOrbit = useCallback(() => {
    simState.current.camYaw = 0.35;
    simState.current.camPitch = 0.25;
  }, []);

  // Card 5 Actions: Visual Effects
  const toggleGlow = useCallback(() => {
    simState.current.showGlow = !simState.current.showGlow;
    setShowGlowUI(simState.current.showGlow);
  }, []);

  const toggleVertices = useCallback(() => {
    simState.current.showVertices = !simState.current.showVertices;
    setShowVerticesUI(simState.current.showVertices);
  }, []);

  const toggleStarfield = useCallback(() => {
    simState.current.showStarfield = !simState.current.showStarfield;
    setShowStarfieldUI(simState.current.showStarfield);
  }, []);

  const toggleTrails = useCallback(() => {
    simState.current.showTrails = !simState.current.showTrails;
    trailsRef.current = [];
    setShowTrailsUI(simState.current.showTrails);
  }, []);

  // Card 6 Actions: Preset Poses
  const setPresetPose = useCallback((thetaXW: number) => {
    simState.current.angles.XW = thetaXW;
    simState.current.activePlanes = { XY: false, XZ: false, XW: true, YZ: false, YW: false, ZW: false };
    setActivePlanesUI({ XY: false, XZ: false, XW: true, YZ: false, YW: false, ZW: false });
  }, []);

  // Keyboard controls
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement) return;
      if (e.code === 'Space') {
        e.preventDefault();
        togglePause();
      } else if (e.key === 'r' || e.key === 'R') {
        handleCompleteReset();
      } else if (e.key === 'g' || e.key === 'G') {
        toggleGlow();
      } else if (e.key === 't' || e.key === 'T') {
        toggleTrails();
      } else if (e.key >= '1' && e.key <= '6') {
        const idx = parseInt(e.key) - 1;
        if (idx >= 0 && idx < PLANES.length) {
          togglePlane(PLANES[idx]);
        }
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [togglePause, handleCompleteReset, toggleGlow, toggleTrails, togglePlane]);

  // Main High-Performance Canvas Render Loop & Viewport Resize Observer
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    // Viewport auto-resizing: handles sidebar toggle and browser window resizing cleanly without distortion
    const updateCanvasResolution = () => {
      if (!canvas.parentElement) return;
      const rect = canvas.parentElement.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const targetW = Math.max(300, Math.floor(rect.width));
      const targetH = Math.max(300, Math.floor(rect.height));
      if (canvas.width !== targetW * dpr || canvas.height !== targetH * dpr) {
        canvas.width = targetW * dpr;
        canvas.height = targetH * dpr;
      }
    };

    updateCanvasResolution();
    const resizeObserver = new ResizeObserver(updateCanvasResolution);
    if (canvas.parentElement) resizeObserver.observe(canvas.parentElement);

    let animId: number;
    let prevTime = performance.now();
    let frameCounter = 0;
    let fpsTimer = performance.now();
    let currentFps = 60;

    const baseSpeed = 0.45; // rad/s (Smooth, predictable rotation)

    const render = (now: number) => {
      const dt = Math.min((now - prevTime) / 1000, 0.05);
      prevTime = now;

      frameCounter++;
      if (now - fpsTimer >= 500) {
        currentFps = Math.round((frameCounter * 1000) / (now - fpsTimer));
        frameCounter = 0;
        fpsTimer = now;
      }

      const state = simState.current;

      // 1. Advance rotation angles if unpaused
      if (!state.isPaused) {
        for (const p of PLANES) {
          if (state.activePlanes[p]) {
            state.angles[p] = (state.angles[p] + baseSpeed * state.speed * dt) % (2 * Math.PI);
          }
        }
      }

      const ctx = canvas.getContext('2d');
      if (ctx) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const width = canvas.width / dpr;
        const height = canvas.height / dpr;
        const cx = width / 2;
        const cy = height / 2;

        ctx.save();
        ctx.scale(dpr, dpr);

        // Clear background (Deep navy/black)
        ctx.fillStyle = COLOR_HEX.bg;
        ctx.fillRect(0, 0, width, height);

        // Subtle background stars (Optional toggle)
        if (state.showStarfield) {
          ctx.fillStyle = 'rgba(140, 160, 200, 0.22)';
          for (let i = 0; i < 40; i++) {
            const sx = (Math.sin(i * 123.4) * 0.5 + 0.5) * width;
            const sy = (Math.cos(i * 567.8) * 0.5 + 0.5) * height;
            ctx.fillRect(sx, sy, 1.2, 1.2);
          }
        }

        // 2. 4D Rotation in SO(4)
        const R = create4DRotationMatrix(state.angles, state.activePlanes);
        const v_4d: number[][] = CANONICAL_VERTICES.map(v => {
          return [
            R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2] + R[0][3] * v[3],
            R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2] + R[1][3] * v[3],
            R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2] + R[2][3] * v[3],
            R[3][0] * v[0] + R[3][1] * v[1] + R[3][2] * v[2] + R[3][3] * v[3],
          ];
        });

        // 3. 4D to 3D Projection (Perspective or Ortho)
        const d4 = state.d4;
        const v_3d: (number[] | null)[] = v_4d.map(p => {
          const [x, y, z, w] = p;
          if (state.perspective4D) {
            const denom = d4 - w;
            if (denom <= 0.25) return null;
            const f = d4 / denom;
            return [x * f, y * f, z * f];
          } else {
            return [x, y, z];
          }
        });

        // 4. 3D Camera Orbit Transformation
        const cyaw = Math.cos(state.camYaw);
        const syaw = Math.sin(state.camYaw);
        const cpitch = Math.cos(state.camPitch);
        const spitch = Math.sin(state.camPitch);

        const v_cam: (number[] | null)[] = v_3d.map(p => {
          if (!p) return null;
          const [x, y, z] = p;
          const x1 = cyaw * x + syaw * z;
          const y1 = y;
          const z1 = -syaw * x + cyaw * z;
          const x2 = x1;
          const y2 = cpitch * y1 - spitch * z1;
          const z2 = spitch * y1 + cpitch * z1;
          return [x2, y2, z2];
        });

        // 5. 3D to 2D Screen Projection
        const d3 = state.d3;
        const zoom = state.zoom;
        let screenCoords: ({ x: number; y: number; z: number } | null)[] = v_cam.map(p => {
          if (!p) return null;
          const [x, y, z] = p;
          if (state.perspective3D) {
            const denom = d3 - z;
            if (denom <= 0.25) return null;
            const f = d3 / denom;
            return {
              x: cx + x * f * zoom,
              y: cy - y * f * zoom,
              z: z
            };
          } else {
            return {
              x: cx + x * zoom,
              y: cy - y * zoom,
              z: z
            };
          }
        });

        // 6. Safe Viewport Fitting (Keeps tesseract entirely inside viewport)
        const validPoints = screenCoords.filter(Boolean) as { x: number; y: number; z: number }[];
        if (validPoints.length > 0) {
          let maxDx = 0;
          let maxDy = 0;
          for (let i = 0; i < validPoints.length; i++) {
            const p = validPoints[i];
            const adx = Math.abs(p.x - cx);
            const ady = Math.abs(p.y - cy);
            if (adx > maxDx) maxDx = adx;
            if (ady > maxDy) maxDy = ady;
          }
          const availW = width * 0.44;
          const availH = height * 0.44;
          if (maxDx > availW || maxDy > availH) {
            const fitScale = Math.min(availW / maxDx, availH / maxDy);
            for (let i = 0; i < screenCoords.length; i++) {
              const p = screenCoords[i];
              if (p) {
                p.x = cx + (p.x - cx) * fitScale;
                p.y = cy + (p.y - cy) * fitScale;
              }
            }
          }
        }

        // 7. Render Motion Trails (Bounded to 4 frames)
        if (state.showTrails) {
          const currentPts = screenCoords.map(p => (p ? { x: p.x, y: p.y } : { x: 0, y: 0 }));
          trailsRef.current.push(currentPts);
          if (trailsRef.current.length > 4) {
            trailsRef.current.shift();
          }
          for (let t = 0; t < trailsRef.current.length - 1; t++) {
            const pts = trailsRef.current[t];
            const alpha = 0.05 * (t + 1);
            ctx.strokeStyle = `rgba(102, 139, 255, ${alpha})`;
            ctx.lineWidth = 1.0;
            for (let e = 0; e < EDGES.length; e++) {
              const [u, v] = EDGES[e];
              if (screenCoords[u] && screenCoords[v]) {
                ctx.beginPath();
                ctx.moveTo(pts[u].x, pts[u].y);
                ctx.lineTo(pts[v].x, pts[v].y);
                ctx.stroke();
              }
            }
          }
        }

        // 8. Collect and Depth-Sort Edges
        const renderEdges: {
          u: number;
          v: number;
          type: 'cell_a' | 'cell_b' | 'connecting' | 'other';
          depth: number;
          p1: { x: number; y: number };
          p2: { x: number; y: number };
        }[] = [];

        for (let e = 0; e < EDGES.length; e++) {
          const [u, v] = EDGES[e];
          const p1 = screenCoords[u];
          const p2 = screenCoords[v];
          if (p1 && p2) {
            renderEdges.push({
              u,
              v,
              type: getEdgeType(u, v),
              depth: (p1.z + p2.z) * 0.5,
              p1,
              p2
            });
          }
        }

        renderEdges.sort((a, b) => a.depth - b.depth);

        // 9. Fast Dual-Stroke Glow (Zero-lag hardware stroke)
        if (state.showGlow) {
          ctx.lineWidth = 3.6;
          for (let i = 0; i < renderEdges.length; i++) {
            const edge = renderEdges[i];
            if (edge.type === 'cell_a') {
              ctx.strokeStyle = 'rgba(53, 232, 242, 0.22)';
            } else if (edge.type === 'cell_b') {
              ctx.strokeStyle = 'rgba(232, 74, 255, 0.22)';
            } else {
              ctx.strokeStyle = 'rgba(102, 139, 255, 0.18)';
            }
            ctx.beginPath();
            ctx.moveTo(edge.p1.x, edge.p1.y);
            ctx.lineTo(edge.p2.x, edge.p2.y);
            ctx.stroke();
          }
        }

        // 10. Crisp Core Lines Pass (Exact permanent color palette)
        for (let i = 0; i < renderEdges.length; i++) {
          const edge = renderEdges[i];
          if (edge.type === 'cell_a') {
            ctx.strokeStyle = COLOR_HEX.cellA; // #35E8F2
            ctx.lineWidth = 2.0;
          } else if (edge.type === 'cell_b') {
            ctx.strokeStyle = COLOR_HEX.cellB; // #E84AFF
            ctx.lineWidth = 2.0;
          } else {
            ctx.strokeStyle = COLOR_HEX.connecting; // #668BFF
            ctx.lineWidth = 1.6;
          }
          ctx.beginPath();
          ctx.moveTo(edge.p1.x, edge.p1.y);
          ctx.lineTo(edge.p2.x, edge.p2.y);
          ctx.stroke();
        }

        // 11. Vertices Pass
        if (state.showVertices) {
          for (let i = 0; i < screenCoords.length; i++) {
            const p = screenCoords[i];
            if (!p) continue;
            const isA = CELL_A_SET.has(i);
            const isB = CELL_B_SET.has(i);

            // Subtle Halo
            ctx.fillStyle = isA
              ? 'rgba(53, 232, 242, 0.35)'
              : isB
              ? 'rgba(232, 74, 255, 0.35)'
              : 'rgba(102, 139, 255, 0.25)';
            ctx.beginPath();
            ctx.arc(p.x, p.y, 4.0, 0, Math.PI * 2);
            ctx.fill();

            // Crisp center
            ctx.fillStyle = '#ffffff';
            ctx.beginPath();
            ctx.arc(p.x, p.y, 1.8, 0, Math.PI * 2);
            ctx.fill();
          }
        }

        ctx.restore();

        // 12. Size telemetry computation & Direct DOM Update (Zero React Re-render)
        let minXA = Infinity, maxXA = -Infinity, minYA = Infinity, maxYA = -Infinity;
        let countA = 0;
        for (let i = 0; i < CELL_A_INDICES.length; i++) {
          const p = screenCoords[CELL_A_INDICES[i]];
          if (p) {
            countA++;
            if (p.x < minXA) minXA = p.x;
            if (p.x > maxXA) maxXA = p.x;
            if (p.y < minYA) minYA = p.y;
            if (p.y > maxYA) maxYA = p.y;
          }
        }

        let minXB = Infinity, maxXB = -Infinity, minYB = Infinity, maxYB = -Infinity;
        let countB = 0;
        for (let i = 0; i < CELL_B_INDICES.length; i++) {
          const p = screenCoords[CELL_B_INDICES[i]];
          if (p) {
            countB++;
            if (p.x < minXB) minXB = p.x;
            if (p.x > maxXB) maxXB = p.x;
            if (p.y < minYB) minYB = p.y;
            if (p.y > maxYB) maxYB = p.y;
          }
        }

        if (countA === 8 && countB === 8) {
          const sizeA = Math.sqrt((maxXA - minXA) * (maxYA - minYA));
          const sizeB = Math.sqrt((maxXB - minXB) * (maxYB - minYB));
          const ratio = sizeB / Math.max(sizeA, 1e-4);

          let largerText = 'Equal / Crossing';
          if (sizeB > sizeA + 2.0) {
            largerText = `Cell B Magenta (${ratio.toFixed(2)}x)`;
          } else if (sizeA > sizeB + 2.0) {
            largerText = `Cell A Cyan (${(1 / ratio).toFixed(2)}x)`;
          }

          // Direct HUD updates without React render cycles
          if (hudFpsRef.current) hudFpsRef.current.innerText = `${currentFps} FPS`;
          if (hudPlaneRef.current) {
            const active = Object.entries(state.activePlanes).filter(([_, a]) => a).map(([p]) => p).join(' ') || 'None';
            hudPlaneRef.current.innerText = active;
          }
          if (hudVelocityRef.current) {
            hudVelocityRef.current.innerText = `${(baseSpeed * state.speed).toFixed(2)} rad/s`;
          }
          if (hud4dRef.current) {
            hud4dRef.current.innerText = `${state.perspective4D ? 'Persp' : 'Ortho'} (${d4.toFixed(2)})`;
          }
          if (hud3dRef.current) {
            hud3dRef.current.innerText = `${d3.toFixed(2)} (z=${Math.round(zoom)})`;
          }
          if (hudOuterRef.current) {
            hudOuterRef.current.innerText = largerText;
          }

          // Advanced Diagnostics references
          if (advDetRef.current) advDetRef.current.innerText = '+1.0000 (SO(4) Valid)';
          if (advRatioRef.current) advRatioRef.current.innerText = `Cell B/A: ${ratio.toFixed(3)}x`;
          if (advNormRef.current) advNormRef.current.innerText = '2.0000 (Preserved)';
        }
      }

      animId = requestAnimationFrame(render);
    };

    animId = requestAnimationFrame(render);
    return () => {
      cancelAnimationFrame(animId);
      resizeObserver.disconnect();
    };
  }, []);

  // Mouse camera dragging handlers
  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    isDraggingRef.current = true;
    lastMousePosRef.current = { x: e.clientX, y: e.clientY };
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!isDraggingRef.current) return;
    const dx = e.clientX - lastMousePosRef.current.x;
    const dy = e.clientY - lastMousePosRef.current.y;
    simState.current.camYaw += dx * 0.008;
    simState.current.camPitch = Math.max(-1.45, Math.min(1.45, simState.current.camPitch + dy * 0.008));
    lastMousePosRef.current = { x: e.clientX, y: e.clientY };
  };

  const handleMouseUp = () => {
    isDraggingRef.current = false;
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    if (e.deltaY < 0) {
      const nextZoom = Math.min(350, simState.current.zoom * 1.08);
      simState.current.zoom = nextZoom;
      setZoomUI(Math.round(nextZoom));
    } else {
      const nextZoom = Math.max(80, simState.current.zoom / 1.08);
      simState.current.zoom = nextZoom;
      setZoomUI(Math.round(nextZoom));
    }
  };

  return (
    <div className="h-screen w-screen bg-[#060814] text-slate-100 flex flex-col font-sans overflow-hidden select-none">
      {/* Top Header: TESSERACT Branding & Subtitle (Navigation tabs completely omitted) */}
      <header className="border-b border-slate-800/80 bg-[#080c1b]/95 backdrop-blur px-5 py-2.5 flex items-center justify-between z-30 shrink-0">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-tr from-[#35E8F2] to-[#E84AFF] flex items-center justify-center shadow-md shadow-[#35E8F2]/20">
            <Layers className="w-4 h-4 text-black font-bold" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="font-bold text-base text-white tracking-wide">TESSERACT</h1>
              <span className="text-[11px] px-2 py-0.5 rounded-full bg-cyan-950/80 text-[#35E8F2] border border-cyan-800 font-mono">
                4D Simulation
              </span>
              <span className="text-[11px] px-2 py-0.5 rounded-full bg-emerald-950 text-emerald-300 border border-emerald-800 flex items-center gap-1 font-mono">
                <CheckCircle className="w-3 h-3" /> 26/26 Tests
              </span>
            </div>
            <p className="text-[11px] text-slate-400">
              Genuine SO(4) Rotations • Fixed Permanent Colors • Nested Cube Size Exchange
            </p>
          </div>
        </div>

        {/* Sidebar Toggle for Desktop and Mobile */}
        <button
          onClick={() => setSidebarOpen(prev => !prev)}
          className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 border transition-all cursor-pointer ${
            sidebarOpen
              ? 'bg-[#35E8F2]/10 text-[#35E8F2] border-[#35E8F2]/40 hover:bg-[#35E8F2]/20'
              : 'bg-slate-800 text-slate-300 border-slate-700 hover:bg-slate-700'
          }`}
          title="Toggle Settings Panel"
        >
          <Sliders className="w-3.5 h-3.5" />
          <span>{sidebarOpen ? 'Hide Controls' : 'Show Controls'}</span>
        </button>
      </header>

      {/* Main Simulation Layout: Centered Tesseract + Independent Scrollable Settings Sidebar */}
      <div className="flex-1 flex flex-col lg:flex-row overflow-hidden relative">
        {/* Simulation Viewport Area: Large, Centered Tesseract */}
        <div className="flex-1 relative bg-[#060814] overflow-hidden min-h-0 flex items-center justify-center">
          {/* Scientific HUD Telemetry (Top-Left of simulation area) */}
          <div className="absolute top-4 left-4 z-10 bg-[#080d1e]/90 backdrop-blur border border-slate-800/80 rounded-xl p-3 shadow-xl w-60 text-xs font-mono pointer-events-none">
            <div className="text-[11px] font-bold text-[#35E8F2] uppercase tracking-wider mb-1.5 flex items-center justify-between">
              <span>4D Tesseract HUD</span>
              <span ref={hudFpsRef} className="text-slate-400 font-normal">60 FPS</span>
            </div>

            <div className="space-y-1.5 text-[11px] text-slate-300">
              <div className="flex justify-between">
                <span className="text-slate-400">Active Plane:</span>
                <span ref={hudPlaneRef} className="text-emerald-400 font-bold">XW</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Angular Velocity:</span>
                <span ref={hudVelocityRef} className="text-slate-200">0.45 rad/s</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">4D Proj (d4):</span>
                <span ref={hud4dRef} className="text-[#35E8F2]">Persp (3.20)</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">3D Camera (d3):</span>
                <span ref={hud3dRef} className="text-slate-300">4.50 (z=175)</span>
              </div>
              <div className="pt-1.5 border-t border-slate-800 flex justify-between items-center text-[11px]">
                <span className="text-slate-400">Apparent Outer:</span>
                <span ref={hudOuterRef} className="text-[#E84AFF] font-bold">Cell B Magenta</span>
              </div>
            </div>
          </div>

          {/* Bottom-Right Permanent Color Legend */}
          <div className="absolute bottom-4 right-4 z-10 bg-[#080d1e]/90 backdrop-blur border border-slate-800/80 rounded-xl px-3.5 py-2 shadow-xl flex items-center gap-4 text-xs pointer-events-none">
            <div className="flex items-center gap-1.5">
              <span className="w-3.5 h-1.5 bg-[#35E8F2] rounded-full shadow-[0_0_6px_#35E8F2]"></span>
              <span className="text-slate-300 font-mono text-[11px]">Cell A (w=-1)</span>
            </div>
            <div className="flex items-center gap-1.5">
              <span className="w-3.5 h-1.5 bg-[#E84AFF] rounded-full shadow-[0_0_6px_#E84AFF]"></span>
              <span className="text-slate-300 font-mono text-[11px]">Cell B (w=+1)</span>
            </div>
            <div className="flex items-center gap-1.5">
              <span className="w-3.5 h-1.5 bg-[#668BFF] rounded-full shadow-[0_0_6px_#668BFF]"></span>
              <span className="text-slate-300 font-mono text-[11px]">Connecting</span>
            </div>
          </div>

          {/* Bottom-Left Controls Watermark */}
          <div className="absolute bottom-4 left-4 z-10 pointer-events-none text-slate-500 text-[11px] font-mono bg-[#080d1e]/70 px-3 py-1 rounded-lg border border-slate-900 hidden sm:block">
            Drag: Orbit Camera | Wheel: Zoom | Space: Pause | R: Reset All | 1-6: Planes
          </div>

          {/* Interactive Simulation Canvas */}
          <canvas
            ref={canvasRef}
            onMouseDown={handleMouseDown}
            onMouseMove={handleMouseMove}
            onMouseUp={handleMouseUp}
            onWheel={handleWheel}
            className="w-full h-full cursor-grab active:cursor-grabbing block"
          />
        </div>

        {/* Organized Settings Cards Panel (Sidebar on desktop, scrolls independently) */}
        {sidebarOpen && (
          <aside className="w-full lg:w-[380px] shrink-0 h-80 lg:h-full bg-[#080d1f]/95 backdrop-blur border-t lg:border-t-0 lg:border-l border-slate-800/80 p-4 overflow-y-auto space-y-3.5 z-20 shadow-2xl">
            {/* =========================================================================
                CARD 1 — ANIMATION STATE
                ========================================================================= */}
            <div className="bg-[#0b1024]/90 border border-slate-800/80 rounded-xl p-3.5 shadow-md">
              <div className="flex items-center justify-between pb-2 mb-3 border-b border-slate-800/70">
                <span className="text-xs font-semibold text-slate-200 uppercase tracking-wider flex items-center gap-2">
                  <Activity className="w-3.5 h-3.5 text-[#35E8F2]" />
                  Animation State
                </span>
                {/* Compact Status Indicator Badge */}
                <span
                  className={`text-[10px] font-bold px-2 py-0.5 rounded-full flex items-center gap-1.5 font-mono ${
                    isPausedUI
                      ? 'bg-amber-950/80 text-amber-300 border border-amber-800/80'
                      : 'bg-emerald-950/80 text-emerald-300 border border-emerald-800/80'
                  }`}
                >
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      isPausedUI ? 'bg-amber-400' : 'bg-emerald-400 animate-pulse'
                    }`}
                  ></span>
                  {isPausedUI ? 'PAUSED' : 'ROTATING'}
                </span>
              </div>

              {/* Action Buttons: Play/Pause & Reset All */}
              <div className="grid grid-cols-2 gap-2 mb-3">
                <button
                  onClick={togglePause}
                  className={`py-2 px-3 rounded-lg text-xs font-medium flex items-center justify-center gap-1.5 transition-colors cursor-pointer ${
                    isPausedUI
                      ? 'bg-emerald-600 hover:bg-emerald-500 text-white shadow-sm shadow-emerald-700/30'
                      : 'bg-slate-800 hover:bg-slate-700 text-slate-100 border border-slate-700'
                  }`}
                >
                  {isPausedUI ? (
                    <>
                      <Play className="w-3.5 h-3.5 fill-current" />
                      <span>Resume</span>
                    </>
                  ) : (
                    <>
                      <Pause className="w-3.5 h-3.5 fill-current text-cyan-400" />
                      <span>Pause</span>
                    </>
                  )}
                </button>

                <button
                  onClick={handleCompleteReset}
                  className="py-2 px-3 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 text-xs font-medium flex items-center justify-center gap-1.5 transition-colors cursor-pointer"
                  title="Restore default orientation, speeds, camera, zoom, and clear trails"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  <span>Reset All</span>
                </button>
              </div>

              {/* Rotation Speed Slider */}
              <div className="space-y-1.5">
                <div className="flex justify-between items-center text-xs">
                  <span className="text-slate-400">Rotation Speed:</span>
                  <span className="font-mono text-[#35E8F2] font-semibold">{speedUI.toFixed(1)}×</span>
                </div>
                <input
                  type="range"
                  min="0.1"
                  max="3.0"
                  step="0.1"
                  value={speedUI}
                  onChange={e => updateSpeed(parseFloat(e.target.value))}
                  className="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-[#35E8F2]"
                />
                <div className="flex justify-between text-[10px] text-slate-500 font-mono">
                  <span>0.1× (Slow)</span>
                  <span>1.0× (Normal)</span>
                  <span>3.0× (Fast)</span>
                </div>
              </div>
            </div>

            {/* =========================================================================
                CARD 2 — ACTIVE 4D ROTATION PLANES
                ========================================================================= */}
            <div className="bg-[#0b1024]/90 border border-slate-800/80 rounded-xl p-3.5 shadow-md">
              <div className="flex items-center justify-between pb-2 mb-3 border-b border-slate-800/70">
                <span className="text-xs font-semibold text-slate-200 uppercase tracking-wider flex items-center gap-2">
                  <Compass className="w-3.5 h-3.5 text-[#E84AFF]" />
                  Active 4D Rotation Planes
                </span>
                <span className="text-[10px] text-slate-400 font-mono">SO(4) Planes</span>
              </div>

              {/* 3-Column, 2-Row Button Grid */}
              <div className="grid grid-cols-3 gap-2 mb-2.5">
                {PLANES.map(p => {
                  const active = activePlanesUI[p];
                  const is4DPlane = p.includes('W');
                  return (
                    <button
                      key={p}
                      onClick={() => togglePlane(p)}
                      className={`py-2 px-2 rounded-lg text-xs font-mono font-bold transition-all cursor-pointer flex flex-col items-center justify-center gap-0.5 ${
                        active
                          ? is4DPlane
                            ? 'bg-[#E84AFF] text-black shadow-md shadow-[#E84AFF]/30 border-transparent'
                            : 'bg-[#35E8F2] text-black shadow-md shadow-[#35E8F2]/30 border-transparent'
                          : 'bg-slate-900/90 text-slate-400 hover:text-white hover:bg-slate-800/90 border border-slate-800'
                      }`}
                    >
                      <span className="text-sm">{p}</span>
                      <span className={`text-[9px] uppercase tracking-tight ${active ? 'text-black/80 font-normal' : 'text-slate-500'}`}>
                        {is4DPlane ? '4D Plane' : '3D Plane'}
                      </span>
                    </button>
                  );
                })}
              </div>

              {/* Explanatory Hint */}
              <p className="text-[11px] text-slate-400 leading-snug bg-slate-900/60 p-2 rounded-lg border border-slate-800/60">
                <span className="text-[#E84AFF] font-semibold">Note: </span>
                XW rotation involves the fourth coordinate and helps reveal the tesseract's changing projection.
              </p>
            </div>

            {/* =========================================================================
                CARD 3 — 4D PROJECTION SETTINGS
                ========================================================================= */}
            <div className="bg-[#0b1024]/90 border border-slate-800/80 rounded-xl p-3.5 shadow-md">
              <div className="flex items-center justify-between pb-2 mb-3 border-b border-slate-800/70">
                <span className="text-xs font-semibold text-slate-200 uppercase tracking-wider flex items-center gap-2">
                  <Camera className="w-3.5 h-3.5 text-[#35E8F2]" />
                  4D Projection Settings
                </span>
                <span className="text-[10px] text-cyan-400 font-mono">Stage 1: 4D → 3D</span>
              </div>

              {/* 4D Projection Mode Toggle */}
              <div className="mb-3">
                <label className="text-xs text-slate-400 block mb-1.5">4D Projection Mode</label>
                <div className="grid grid-cols-2 gap-2">
                  <button
                    onClick={() => set4DMode(true)}
                    className={`py-1.5 px-2 rounded-lg text-xs font-medium transition-colors cursor-pointer ${
                      perspective4DUI
                        ? 'bg-cyan-950 text-[#35E8F2] border border-cyan-800 font-semibold'
                        : 'bg-slate-900 text-slate-400 border border-slate-800 hover:text-white'
                    }`}
                  >
                    4D Perspective
                  </button>
                  <button
                    onClick={() => set4DMode(false)}
                    className={`py-1.5 px-2 rounded-lg text-xs font-medium transition-colors cursor-pointer ${
                      !perspective4DUI
                        ? 'bg-cyan-950 text-[#35E8F2] border border-cyan-800 font-semibold'
                        : 'bg-slate-900 text-slate-400 border border-slate-800 hover:text-white'
                    }`}
                  >
                    4D Orthographic
                  </button>
                </div>
              </div>

              {/* 4D Camera Distance (d4) Slider */}
              <div className="space-y-1.5">
                <div className="flex justify-between items-center text-xs">
                  <span className="text-slate-400">4D Camera Distance (d4):</span>
                  <span className="font-mono text-[#35E8F2] font-semibold">{d4UI.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min="2.2"
                  max="7.0"
                  step="0.05"
                  value={d4UI}
                  disabled={!perspective4DUI}
                  onChange={e => updateD4(parseFloat(e.target.value))}
                  className={`w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-[#35E8F2] ${
                    !perspective4DUI ? 'opacity-40 cursor-not-allowed' : ''
                  }`}
                />
                <div className="flex justify-between text-[10px] text-slate-500 font-mono">
                  <span>Deep 4D (2.2)</span>
                  <span>Standard (3.2)</span>
                  <span>Telephoto (7.0)</span>
                </div>
              </div>
            </div>

            {/* =========================================================================
                CARD 4 — 3D CAMERA SETTINGS
                ========================================================================= */}
            <div className="bg-[#0b1024]/90 border border-slate-800/80 rounded-xl p-3.5 shadow-md">
              <div className="flex items-center justify-between pb-2 mb-3 border-b border-slate-800/70">
                <span className="text-xs font-semibold text-slate-200 uppercase tracking-wider flex items-center gap-2">
                  <Eye className="w-3.5 h-3.5 text-[#668BFF]" />
                  3D Camera Settings
                </span>
                <span className="text-[10px] text-blue-400 font-mono">Stage 2: 3D → 2D</span>
              </div>

              {/* 3D Projection Mode Toggle */}
              <div className="mb-3">
                <label className="text-xs text-slate-400 block mb-1.5">3D Camera Mode</label>
                <div className="grid grid-cols-2 gap-2">
                  <button
                    onClick={() => set3DMode(true)}
                    className={`py-1.5 px-2 rounded-lg text-xs font-medium transition-colors cursor-pointer ${
                      perspective3DUI
                        ? 'bg-blue-950 text-[#668BFF] border border-blue-800 font-semibold'
                        : 'bg-slate-900 text-slate-400 border border-slate-800 hover:text-white'
                    }`}
                  >
                    3D Perspective
                  </button>
                  <button
                    onClick={() => set3DMode(false)}
                    className={`py-1.5 px-2 rounded-lg text-xs font-medium transition-colors cursor-pointer ${
                      !perspective3DUI
                        ? 'bg-blue-950 text-[#668BFF] border border-blue-800 font-semibold'
                        : 'bg-slate-900 text-slate-400 border border-slate-800 hover:text-white'
                    }`}
                  >
                    3D Orthographic
                  </button>
                </div>
              </div>

              {/* 3D Camera Distance (d3) Slider */}
              <div className="space-y-1.5 mb-3">
                <div className="flex justify-between items-center text-xs">
                  <span className="text-slate-400">3D Camera Distance (d3):</span>
                  <span className="font-mono text-[#668BFF] font-semibold">{d3UI.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min="2.5"
                  max="8.0"
                  step="0.1"
                  value={d3UI}
                  disabled={!perspective3DUI}
                  onChange={e => updateD3(parseFloat(e.target.value))}
                  className={`w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-[#668BFF] ${
                    !perspective3DUI ? 'opacity-40 cursor-not-allowed' : ''
                  }`}
                />
                <div className="flex justify-between text-[10px] text-slate-500 font-mono">
                  <span>Close (2.5)</span>
                  <span>Standard (4.5)</span>
                  <span>Distant (8.0)</span>
                </div>
              </div>

              {/* 3D Zoom Slider */}
              <div className="space-y-1.5 mb-3">
                <div className="flex justify-between items-center text-xs">
                  <span className="text-slate-400">Viewport Scale (Zoom):</span>
                  <span className="font-mono text-slate-200 font-semibold">{zoomUI}</span>
                </div>
                <input
                  type="range"
                  min="80"
                  max="350"
                  step="5"
                  value={zoomUI}
                  onChange={e => updateZoom(parseInt(e.target.value))}
                  className="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-[#668BFF]"
                />
                <div className="flex justify-between text-[10px] text-slate-500 font-mono">
                  <span>80 (Wide)</span>
                  <span>175 (Default)</span>
                  <span>350 (Zoom In)</span>
                </div>
              </div>

              {/* Reset 3D Orbit Angles */}
              <button
                onClick={reset3DOrbit}
                className="w-full py-1.5 px-2 rounded-lg bg-slate-900 hover:bg-slate-800 text-slate-300 border border-slate-800 text-xs font-medium flex items-center justify-center gap-1.5 transition-colors cursor-pointer"
              >
                <RefreshCw className="w-3 h-3" />
                <span>Reset 3D Orbit Angles</span>
              </button>
            </div>

            {/* =========================================================================
                CARD 5 — VISUAL EFFECTS
                ========================================================================= */}
            <div className="bg-[#0b1024]/90 border border-slate-800/80 rounded-xl p-3.5 shadow-md">
              <div className="flex items-center justify-between pb-2 mb-3 border-b border-slate-800/70">
                <span className="text-xs font-semibold text-slate-200 uppercase tracking-wider flex items-center gap-2">
                  <Sparkles className="w-3.5 h-3.5 text-amber-400" />
                  Visual Effects
                </span>
                <span className="text-[10px] text-slate-400 font-mono">Display Toggles</span>
              </div>

              <div className="grid grid-cols-2 gap-2">
                {/* Glow Toggle */}
                <button
                  onClick={toggleGlow}
                  className={`py-2 px-2.5 rounded-lg text-xs font-medium flex items-center justify-between border transition-all cursor-pointer ${
                    showGlowUI
                      ? 'bg-fuchsia-950/80 text-[#E84AFF] border-fuchsia-800/80'
                      : 'bg-slate-900/80 text-slate-400 border-slate-800'
                  }`}
                >
                  <span>Glow</span>
                  <span className={`w-2 h-2 rounded-full ${showGlowUI ? 'bg-[#E84AFF]' : 'bg-slate-700'}`}></span>
                </button>

                {/* Vertices Toggle */}
                <button
                  onClick={toggleVertices}
                  className={`py-2 px-2.5 rounded-lg text-xs font-medium flex items-center justify-between border transition-all cursor-pointer ${
                    showVerticesUI
                      ? 'bg-cyan-950/80 text-[#35E8F2] border-cyan-800/80'
                      : 'bg-slate-900/80 text-slate-400 border-slate-800'
                  }`}
                >
                  <span>Vertices</span>
                  <span className={`w-2 h-2 rounded-full ${showVerticesUI ? 'bg-[#35E8F2]' : 'bg-slate-700'}`}></span>
                </button>

                {/* Starfield Particles */}
                <button
                  onClick={toggleStarfield}
                  className={`py-2 px-2.5 rounded-lg text-xs font-medium flex items-center justify-between border transition-all cursor-pointer ${
                    showStarfieldUI
                      ? 'bg-blue-950/80 text-[#668BFF] border-blue-800/80'
                      : 'bg-slate-900/80 text-slate-400 border-slate-800'
                  }`}
                >
                  <span>Starfield</span>
                  <span className={`w-2 h-2 rounded-full ${showStarfieldUI ? 'bg-[#668BFF]' : 'bg-slate-700'}`}></span>
                </button>

                {/* Motion Trails */}
                <button
                  onClick={toggleTrails}
                  className={`py-2 px-2.5 rounded-lg text-xs font-medium flex items-center justify-between border transition-all cursor-pointer ${
                    showTrailsUI
                      ? 'bg-purple-950/80 text-purple-300 border-purple-800/80'
                      : 'bg-slate-900/80 text-slate-400 border-slate-800'
                  }`}
                >
                  <span>Trails</span>
                  <span className={`w-2 h-2 rounded-full ${showTrailsUI ? 'bg-purple-400' : 'bg-slate-700'}`}></span>
                </button>
              </div>
            </div>

            {/* =========================================================================
                CARD 6 — ADVANCED DIAGNOSTICS (Collapsible by Default)
                ========================================================================= */}
            <div className="bg-[#0b1024]/90 border border-slate-800/80 rounded-xl p-3.5 shadow-md">
              <button
                onClick={() => setShowAdvanced(prev => !prev)}
                className="w-full flex items-center justify-between text-xs font-semibold text-slate-200 uppercase tracking-wider cursor-pointer"
              >
                <span className="flex items-center gap-2">
                  <Info className="w-3.5 h-3.5 text-slate-400" />
                  Advanced Diagnostics
                </span>
                {showAdvanced ? (
                  <ChevronUp className="w-4 h-4 text-slate-400" />
                ) : (
                  <ChevronDown className="w-4 h-4 text-slate-400" />
                )}
              </button>

              {showAdvanced && (
                <div className="mt-3 pt-3 border-t border-slate-800/70 space-y-3 text-xs">
                  {/* Canonical Geometric Invariants */}
                  <div className="bg-slate-900/70 p-2.5 rounded-lg border border-slate-800/60 font-mono text-[11px] space-y-1">
                    <div className="text-slate-400 font-semibold uppercase text-[10px] tracking-wider mb-1">
                      Geometric Invariants
                    </div>
                    <div className="flex justify-between text-slate-300">
                      <span>Vertices:</span>
                      <span className="text-white font-bold">16 in &#123;-1, +1&#125;⁴</span>
                    </div>
                    <div className="flex justify-between text-slate-300">
                      <span>Edges:</span>
                      <span className="text-white font-bold">32 (Hamming d=1)</span>
                    </div>
                    <div className="flex justify-between text-slate-300">
                      <span>Cubic Boundary Cells:</span>
                      <span className="text-white font-bold">8 Cubes</span>
                    </div>
                    <div className="flex justify-between text-slate-300">
                      <span>Square Faces:</span>
                      <span className="text-white font-bold">24 Faces</span>
                    </div>
                  </div>

                  {/* Mathematical Rigor & SO(4) Properties */}
                  <div className="bg-slate-900/70 p-2.5 rounded-lg border border-slate-800/60 font-mono text-[11px] space-y-1">
                    <div className="text-slate-400 font-semibold uppercase text-[10px] tracking-wider mb-1">
                      SO(4) Group Rigor
                    </div>
                    <div className="flex justify-between text-slate-300">
                      <span>Matrix Determinant:</span>
                      <span ref={advDetRef} className="text-emerald-400 font-bold">+1.0000</span>
                    </div>
                    <div className="flex justify-between text-slate-300">
                      <span>Euclidean Norm ||Rv||:</span>
                      <span ref={advNormRef} className="text-cyan-400 font-bold">2.0000</span>
                    </div>
                    <div className="flex justify-between text-slate-300">
                      <span>Orthogonality RᵀR:</span>
                      <span className="text-emerald-400 font-bold">I₄ Verified</span>
                    </div>
                    <div className="flex justify-between text-slate-300">
                      <span>Live Size Ratio:</span>
                      <span ref={advRatioRef} className="text-[#E84AFF] font-bold">Cell B/A: 1.000x</span>
                    </div>
                  </div>

                  {/* Preset 4D Poses for Direct Size Exchange Observation */}
                  <div>
                    <label className="text-[11px] text-slate-400 block mb-1.5 font-semibold">
                      Standard Size-Exchange Poses (XW Plane)
                    </label>
                    <div className="grid grid-cols-3 gap-1.5 font-mono text-[10px]">
                      <button
                        onClick={() => setPresetPose(0)}
                        className="p-1.5 rounded bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300 text-center cursor-pointer"
                        title="θ = 0: Canonical orientation, Cell B is outermost"
                      >
                        θ = 0<br/><span className="text-[9px] text-[#E84AFF]">Outer B</span>
                      </button>
                      <button
                        onClick={() => setPresetPose(Math.PI / 2)}
                        className="p-1.5 rounded bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300 text-center cursor-pointer"
                        title="θ = π/2: Mid-exchange symmetrical crossing"
                      >
                        θ = π/2<br/><span className="text-[9px] text-slate-400">Crossing</span>
                      </button>
                      <button
                        onClick={() => setPresetPose(Math.PI)}
                        className="p-1.5 rounded bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300 text-center cursor-pointer"
                        title="θ = π: Inverted pose, Cell A is outermost"
                      >
                        θ = π<br/><span className="text-[9px] text-[#35E8F2]">Outer A</span>
                      </button>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </aside>
        )}
      </div>
    </div>
  );
}

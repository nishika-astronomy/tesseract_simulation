# Tesseract (4D Hypercube) Native Python Desktop Simulation

A mathematically rigorous, real-time native Python simulation of a four-dimensional hypercube (tesseract), featuring genuine 4D rotations in $SO(4)$, two-stage perspective projections, cubic cell tracking, and numerical verification of the classic nested-cube size exchange phenomenon.

---

## 1. Mathematical Foundation

### 1.1 Canonical Hypercube Geometry
The 4D hypercube (tesseract) is defined on the Euclidean domain $\mathbb{R}^4$ by the canonical Cartesian product:

$$\mathcal{H}^4 = [-1, +1]^4 = \left\{ (x, y, z, w) \in \mathbb{R}^4 \;\middle|\; |x| \le 1, |y| \le 1, |z| \le 1, |w| \le 1 \right\}$$

- **16 Canonical Vertices**: All combinations of $x, y, z, w \in \{-1, +1\}$.
  Every canonical vertex $v$ satisfies Euclidean norm $\|v\|_2 = \sqrt{(\pm 1)^2 + (\pm 1)^2 + (\pm 1)^2 + (\pm 1)^2} = \sqrt{4} = 2.0$.
- **32 Canonical Edges**: Two vertices $u, v$ form an edge if and only if their coordinate sign vectors differ in exactly one coordinate (Hamming distance $d_H(u, v) = 1$). Canonical edge length is exactly $\|u - v\|_2 = 2.0$.
- **Vertex Degree**: Exactly 4 incident edges at every vertex (corresponding to the 4 coordinate directions $\pm \hat{e}_x, \pm \hat{e}_y, \pm \hat{e}_z, \pm \hat{e}_w$).
- **24 Square Faces**: Formed by fixing any 2 coordinates and allowing the other 2 to vary over $\{-1, 1\}^2$.
- **8 Cubic Boundary Cells**: Formed by fixing one coordinate to $-1$ or $+1$:
  - $x = -1$, $x = +1$
  - $y = -1$, $y = +1$
  - $z = -1$, $z = +1$
  - $w = -1$ (**Cell A**, highlighted in permanent Cyan `#35E8F2`), $w = +1$ (**Cell B**, highlighted in permanent Magenta `#E84AFF`)
- **Edge Partitioning**:
  - Cell A ($w = -1$): 12 edges (Cyan `#35E8F2`)
  - Cell B ($w = +1$): 12 edges (Magenta `#E84AFF`)
  - Connecting edges ($w = -1 \longleftrightarrow w = +1$): 8 edges (Electric Blue `#668BFF`)
  - Total: $12 + 12 + 8 = 32$ edges.

---

### 1.2 Genuine 4D Rotations in $SO(4)$
In 4D Euclidean space $\mathbb{R}^4$, rotations occur in 2D coordinate planes spanned by any pair of coordinate axes. There are exactly $\binom{4}{2} = 6$ independent coordinate-plane rotations:

1. **XY** (indices 0, 1): Standard 3D yaw/roll around Z and W
2. **XZ** (indices 0, 2): 3D pitch around Y and W
3. **XW** (indices 0, 3): **Direct 4D rotation exchanging X and W**
4. **YZ** (indices 1, 2): 3D roll around X and W
5. **YW** (indices 1, 3): **Direct 4D rotation exchanging Y and W**
6. **ZW** (indices 2, 3): **Direct 4D rotation exchanging Z and W**

For rotation by angle $\theta$ in plane $(i, j)$:
$$x_i' = x_i \cos\theta - x_j \sin\theta$$
$$x_j' = x_i \sin\theta + x_j \cos\theta$$
$$x_k' = x_k \quad (\forall k \ne i, j)$$

#### Matrix Convention:
Each rotation matrix $R_{ij}(\theta) \in \mathbb{R}^{4 \times 4}$ is an identity matrix with the $2 \times 2$ block at intersections $(i, i), (i, j), (j, i), (j, j)$ set to:
$$\begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}$$

For row vectors $V \in \mathbb{R}^{N \times 4}$, transformations are applied as $V' = V R^T$.

**Invariants verified for every rotation matrix**:
- Orthogonality: $R^T R = I$
- Unit Determinant: $\det(R) = +1.0$ (Special Orthogonal group $SO(4)$)
- Euclidean Norm Preservation: $\|R v\|_2 = \|v\|_2$
- Pairwise Distance Preservation: $\|R u - R v\|_2 = \|u - v\|_2$
- Full Turn: $R(2\pi) = I$
- Inverse: $R(\theta) R(-\theta) = I$

---

### 1.3 Two-Stage Projection Pipeline

The simulation keeps the stages mathematically and architecturally separate:

$$\text{Canonical 4D} \xrightarrow{R_{4D}} \text{Rotated 4D} \xrightarrow{\text{4D}\to\text{3D}} \text{World 3D} \xrightarrow{\text{Camera}} \text{Eye 3D} \xrightarrow{\text{3D}\to\text{2D}} \text{Screen Pixels}$$

#### Stage 1: 4D to 3D Projection
- **Camera Position**: Sitting on the positive 4th dimension axis at $(0, 0, 0, d_4)$, looking towards the origin $(0, 0, 0, 0)$.
- **Perspective Factor**:
  $$\text{factor}_4 = \frac{d_4}{d_4 - w}$$
  $$x_3 = x \cdot \text{factor}_4, \quad y_3 = y \cdot \text{factor}_4, \quad z_3 = z \cdot \text{factor}_4$$
- **Camera Safety**:
  Because canonical vertices have 4D norm 2.0, any orthogonal rotation preserves $\|v\|_2 = 2.0$, so $|w| \le 2.0$ for all rotated vertices.
  Setting $d_4 \ge 2.25$ guarantees $d_4 - w \ge d_4 - 2.0 > 0$, strictly preventing division by zero or singularity behind the 4D camera.
- **Orthographic Mode**: Discards $w$, retaining $(x, y, z)$.

#### Stage 2: 3D Camera & Screen Projection
- **3D Orbit Camera**: Yaw $\psi$ (around Y) and Pitch $\phi$ (around X), positioned at distance $d_3$ from origin.
- **Perspective Factor**:
  $$\text{factor}_3 = \frac{d_3}{d_3 - z_{\text{cam}}}$$
- **Screen Mapping**:
  $$u = c_x + x_{\text{proj}} \cdot \text{zoom}$$
  $$v = c_y - y_{\text{proj}} \cdot \text{zoom} \quad (\text{inverted } y \text{ for pixel coordinates})$$

---

### 1.4 The Classic Nested-Cube Size Exchange

Under 4D perspective projection with camera at $w = d_4$:
- At $\theta = 0$ in $XW$:
  - Cell B has $w = +1 \implies \text{factor}_4 = \frac{d_4}{d_4 - 1}$ (closer to 4D eye $\implies$ **larger**).
  - Cell A has $w = -1 \implies \text{factor}_4 = \frac{d_4}{d_4 + 1}$ (farther from 4D eye $\implies$ **smaller**).
  - Cell B encloses Cell A, appearing as the outer cube with Cell A as the inner cube!
- At $\theta = \pi$ (180° rotation in $XW$):
  - $w' = x \sin\pi + w \cos\pi = -w$.
  - Cell A now has $w' = +1 \implies \text{factor}_4 = \frac{d_4}{d_4 - 1}$ (grows to become **outer**!).
  - Cell B now has $w' = -1 \implies \text{factor}_4 = \frac{d_4}{d_4 + 1}$ (shrinks to become **inner**!).
- As $\theta$ cycles through $2\pi$, Cell A and Cell B exchange apparent sizes continuously and smoothly.
- **Important**: This is NOT simulated with manual scaling or fake keyframes. It is the direct mathematical consequence of genuine 4D rotation through the 4th spatial dimension.

---

## 2. Installation and Execution

### 2.1 Prerequisites
- Python 3.10+ (tested on Python 3.10, 3.11, 3.12).
- Operating System: Windows 10/11, Linux, or macOS.

### 2.2 Setup on Windows (PowerShell)

1. Open PowerShell and navigate to the project directory:
   ```powershell
   cd tesseract_simulation
   ```

2. Create and activate a Python virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If script execution is restricted: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`)*

3. Install dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Run the desktop application:
   ```powershell
   python main.py
   ```

### 2.3 Setup on Linux / macOS (Bash)

```bash
cd tesseract_simulation
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

---

## 3. Interactive Controls

### Keyboard Shortcuts
| Key | Action |
| :--- | :--- |
| **SPACE** | Pause / Resume 4D rotation animation |
| **R** | Reset orientation angles to zero canonical state |
| **C** | Reset 3D camera to default orbit view |
| **A** | Toggle automatic continuous rotation |
| **1 – 6** | Toggle active rotation planes: `1`: XY, `2`: XZ, `3`: XW, `4`: YZ, `5`: YW, `6`: ZW |
| **G** | Toggle multi-pass glow effect |
| **V** | Toggle vertex marker spheres and halos |
| **P** | Toggle cosmic starfield background |
| **T** | Toggle bounded motion trails |
| **H** | Toggle telemetry HUD overlay |
| **+ / -** | Adjust 4D camera distance $d_4$ |
| **ESC** | Graceful application exit |

### Mouse Controls
- **Left Click + Drag**: Smoothly orbit the 3D camera (adjusts azimuth yaw and elevation pitch).
- **Mouse Wheel**: Smooth zoom in / zoom out.
- **On-Screen Toolbar**: Click buttons directly to toggle planes, pause, reset, or switch 4D/3D projection modes.

---

## 4. Running Automated Tests

Run the test suite using Python's built-in `unittest` runner:

```bash
python -m unittest discover -s tests -v
```

### Verified Test Suites:
1. `test_geometry.py`:
   - Exactly 16 unique vertices, 32 unique undirected edges
   - Hamming distance connectivity ($d_H = 1$)
   - 4 incident edges per vertex
   - Canonical edge length $= 2.0$
   - 24 square faces, 8 cubic cells
   - Cell edge partitioning ($12 + 12 + 8 = 32$)
   - Array immutability
2. `test_rotations.py`:
   - All 6 rotation matrices in $SO(4)$
   - Orthogonality: $R^T R = I$
   - Determinant: $\det(R) = +1.0$
   - 4D length preservation & pairwise distance preservation
   - Full turn $R(2\pi) = I$ & inverse $R(\theta) R(-\theta) = I$
   - Multi-plane composition
3. `test_projection.py`:
   - Exact mathematical 4D perspective formula
   - Orthographic 4D projection
   - Camera distance safety ($d_4 > 2.0$)
   - Singularity and near-clip handling
   - Viewport centering and screen bounds
4. `test_size_exchange.py`:
   - Full 360-degree cycle sampling (every 2 degrees)
   - Verified that Cell A is larger in valid samples
   - Verified that Cell B is larger in valid samples
   - Verified at least 2 size crossings during rotation
   - Verified expansion/contraction ratio ($> 1.3\times$)

---

## 5. Architecture & Project Structure

```
tesseract_simulation/
├── config.py             # Constants, color palette, camera values, simulation state
├── geometry.py           # Canonical vertices, edge algorithms, cell identification, invariant checks
├── rotations.py          # 6 4D rotation matrices, SO(4) validation, matrix composition
├── projection.py         # 4D-to-3D and 3D-to-2D projection math, clipping, camera orbit
├── renderer.py           # Pygame drawing pipeline, depth cues, antialiasing, glow, HUD
├── controls.py           # Keyboard/mouse event processing, clickable UI buttons
├── effects.py            # Starfield background and bounded motion trails
├── main.py               # Application entrypoint, event loop, telemetry, shutdown
├── requirements.txt      # Dependencies (NumPy, Pygame)
├── .gitignore            # Git ignore rules
├── assets/
│   └── README.md         # Assets documentation
└── tests/
    ├── __init__.py
    ├── test_geometry.py       # Canonical geometry invariants
    ├── test_rotations.py      # SO(4) group properties
    ├── test_projection.py     # Projection equations and safety
    └── test_size_exchange.py  # Numerical size-exchange verification
```

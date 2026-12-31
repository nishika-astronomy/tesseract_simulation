# TESSERACT
### An Interactive 4D Geometry & Scientific Visualisation Instrument

**Exploring four-dimensional geometry through computational mathematics and interactive visualisation.**

Tesseract is a Python-based interactive visualisation project designed to explore the mathematical structure of a four-dimensional hypercube (4D hypercube) and understand how higher-dimensional geometry can be represented in lower-dimensional spaces.

The project combines 4D rotation mathematics, perspective projection, numerical validation and real-time visualisation in a single Python application.

---

## Overview

A tesseract is the four-dimensional analogue of a cube.

While a cube has 8 vertices and 12 edges, a tesseract consists of:

- **16 vertices**
- **32 edges**
- **24 square faces**
- **8 cubic cells**
- **4 spatial dimensions**

Since we cannot directly visualise four spatial dimensions, Tesseract uses mathematical transformations to project the geometry into three-dimensional and subsequently two-dimensional space.

The application allows users to interactively explore these transformations.

## Features

### 1. Four-Dimensional Geometry
- Generates the 16 vertices of a 4D hypercube.
- Constructs its 32 edges algorithmically.
- Represents vertices using four-dimensional coordinate vectors.

### 2. 4D Rotational Transformations

Supports rotations in all six independent coordinate planes:

| Rotation plane | Coordinate axes |
|---|---|
| XY | X and Y |
| XZ | X and Z |
| XW | X and W |
| YZ | Y and Z |
| YW | Y and W |
| ZW | Z and W |

Each rotation is implemented using a 4D rotation matrix.

### 3. Perspective Projection

The application performs two successive transformations:

**4D → 3D**

Projects the four-dimensional geometry onto a three-dimensional hyperplane.

**3D → 2D**

Projects the resulting three-dimensional coordinates onto the screen using perspective projection.

### 4. Interactive Visualisation
- Independent rotation-plane activation.
- Adjustable rotation velocities.
- Interactive camera rotation.
- Adjustable zoom and projection distances.
- Vertex selection and coordinate inspection.
- Optional vertex labels and reference grid.
- Configurable rotation composition order.

### 5. Numerical Validation

The application includes real-time mathematical checks:

**Orthogonality of rotation matrices**

\[
R^T R = I
\]

**Preservation of distances**

\[
\|v_i-v_j\| =
\|Rv_i-Rv_j\|
\]

These checks help verify that the implemented rotations preserve the geometry of the hypercube.

---

## Mathematical Foundation

### 4D Rotation Matrix

A rotation in a plane defined by two coordinate axes \(a\) and \(b\) can be represented as:

\[
R_{ab}(\theta)=
\begin{pmatrix}
\cos\theta & -\sin\theta\\
\sin\theta & \cos\theta
\end{pmatrix}
\]

The remaining two coordinates remain unchanged.

The complete transformation is represented by a 4 × 4 matrix.

### Perspective Projection: 4D to 3D

For a viewpoint at \(W=d_4\), projecting onto the hyperplane \(w=0\):

\[
x'=\frac{d_4x}{d_4-w}
\]

\[
y'=\frac{d_4y}{d_4-w}
\]

\[
z'=\frac{d_4z}{d_4-w}
\]

### Perspective Projection: 3D to 2D

For a viewpoint at \(z=d_3\):

\[
x_s=\frac{d_3x}{d_3-z}
\]

\[
y_s=\frac{d_3y}{d_3-z}
\]

The resulting coordinates are scaled and mapped to the display.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| NumPy | Matrix operations and numerical computation |
| Pygame | Interactive rendering and interface |
| Math | Trigonometric functions and transformations |

The complete application is implemented in **one Python file**.

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd tesseract
```

Install dependencies:

```bash
pip install numpy pygame
```

Run the application:

```bash
python tesseract_scientific_final.py
```

## Controls

| Input | Action |
|---|---|
| Mouse drag | Rotate camera |
| Mouse click | Inspect a vertex |
| SPACE | Pause / resume |
| R | Reset |
| 1–6 | Toggle rotation planes |
| A | Toggle automatic rotation |
| O | Reverse rotation composition order |
| G | Toggle reference grid |
| V | Toggle vertex labels |
| H | Toggle help |
| ESC | Exit |

Additional controls for rotation velocity, zoom and projection distances are available through the sidebar.

---

## Scientific Scope and Limitations

Tesseract is a mathematical visualisation tool, not a physical simulation of an astronomical object.

Its purpose is to demonstrate higher-dimensional geometry, coordinate transformations and computational visualisation.

Current limitations include:

- Edges crossing projection singularities are omitted rather than geometrically clipped.
- The rendering system uses a wireframe representation rather than a complete 4D surface-rendering engine.
- Depth-based visual styling is illustrative rather than a physical lighting model.
- The application does not simulate physical spacetime or additional dimensions in the universe.

The numerical validation checks rotation orthogonality and edge-length preservation. These checks validate the rotation transformations, not every aspect of the rendering pipeline.

---

## Project Objective

The broader objective of Tesseract is to make abstract mathematical structures more accessible through interactive scientific computing.

By combining linear algebra, computational geometry and visualisation, the project explores how mathematical objects beyond our familiar three-dimensional space can be represented and investigated computationally.

**Tesseract is an exploration of the mathematics of dimensions — and the possibilities of visualising what we cannot directly see.**

---

**Author:** Nishika Shukla  
**Project:** Tesseract  
**Language:** Python  
**Category:** Computational Mathematics · Scientific Visualisation · Theoretical Physics Education


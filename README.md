# Tesseract Simulator

An interactive visualization of a four-dimensional hypercube (tesseract), exploring 4D rotations, 3D projections, and the geometry of higher-dimensional space.

## Overview

What would a four-dimensional object look like if we could observe it in our three-dimensional world?

The Tesseract Simulator explores this question through real-time visualization. It represents a tesseract as a geometric structure in four-dimensional space and projects it into three dimensions, allowing users to observe how its shape changes under different rotations and projection settings.

## Features

- **4D Rotations** — Explore rotations across different planes in four-dimensional space.
- **3D Projection** — Observe how a four-dimensional structure can be represented in three dimensions.
- **Interactive Controls** — Customize rotation and visualization settings.
- **Projection Pipeline** — Explore the process of transforming 4D coordinates into a viewable representation.
- **Real-Time Animation** — Observe the tesseract as its orientation changes.
- **Customizable Camera Settings** — Adjust visualization parameters to explore the geometry from different perspectives.

## The Mathematics Behind It

A tesseract is the four-dimensional analogue of a cube, just as a cube is the three-dimensional analogue of a square.

Its basic properties are:

| Property | Count |
|---|---:|
| Vertices | 16 |
| Edges | 32 |
| Square faces | 24 |
| Cubical cells | 8 |
| Spatial dimensions | 4 |

A tesseract can be represented using four coordinates:

\[
(x,y,z,w)
\]

Rotations in four dimensions can occur in six independent coordinate planes: XY, XZ, XW, YZ, YW, and ZW.

To visualize the object, its four-dimensional coordinates must be projected into a lower-dimensional space. This allows the structure and effects of 4D rotations to be explored on a conventional screen.

## Tech Stack

Update this section to match the libraries and frameworks used in the project.

- JavaScript / TypeScript
- React (if used)
- HTML and CSS
- Mathematical transformations and geometric projection

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/nishika-astronomy/tesseract_simulation.git
```

### 2. Navigate to the project directory

```bash
cd tesseract_simulation
```

### 3. Install dependencies

If the project contains a `package.json` file, install its dependencies:

```bash
npm install
```

### 4. Run the application

For a typical Vite-based React project:

```bash
npm run dev
```

Follow the local URL printed in the terminal to open the simulation in your browser.

*Note: The exact commands depend on the project's framework and configuration.*

## Project Goals

This project aims to make higher-dimensional geometry more accessible through interactive visualization. It combines mathematical concepts with computational graphics to explore how structures beyond our familiar three spatial dimensions can be represented and understood.

## Future Improvements

- Additional controls for individual 4D rotation planes
- More projection methods and adjustable projection parameters
- Vertex and edge visualization options
- Mathematical explanations alongside the animation
- Further exploration of higher-dimensional geometry

## Author

**Nishika Shukla**

Interested in astrophysics, computational science, and scientific visualization.

## License

Choose and add a license that matches how you want others to use this project. Without an explicit license, standard copyright protections generally apply; public visibility on GitHub does not automatically grant permission to reuse the code.

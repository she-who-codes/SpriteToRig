# SpriteToRig

A pure TypeScript, browser-first tool for converting legacy 2D sprite sheets (`.plist` + `sheet.png`, targeting painted/vector-style 2D sprites) into 2D skeletal animations with triangle meshes, bone hierarchies, skinning deformations, and Spine JSON export.

## Project Status

- **Implemented & Tested:**
  - `.plist` parser (Cocos2d / TexturePacker XML formats `0–3` and binary `bplist00`) & filename-based animation clip grouping (`src/engine/plist/parsePlist.ts`)
  - Atlas frame extractor with 90° un-rotation & `sourceSize` canvas alignment (`src/engine/plist/atlasExtractor.ts`)
  - Alpha contour extraction, exact Euclidean distance transform, Zhang-Suen medial axis skeletonization, and interior 2D Delaunay meshing (`src/engine/geometry/`)
  - Multi-scale Pyramidal Lucas-Kanade optical flow, rotation-invariant rigid motion clustering, joint-pivot auto-rigging, and texture edge-bleed preparation (`src/engine/vision/`)
  - WebGL2 GPU-skinned mesh renderer (`src/engine/renderer/webgl2Renderer.ts`)
  - Vitest unit test suite (`tests/plist.test.ts`, `tests/geometry.test.ts`, `tests/vision.test.ts`)
- **In Progress / Remaining:**
  - Geodesic skinning weight solver & per-frame bone pose optimizer
  - Spine JSON exporter & Web Worker pipeline
  - Browser Studio UI (`src/main.tsx`, `src/App.tsx`, canvas editor, timeline, and built-in demo sprite sheet)

> **Note:** Because the browser UI entry point (`src/main.tsx` and `src/App.tsx`) has not been created yet, `npm test` and `npx tsc --noEmit` are the active ways to run and verify the project right now. `npm run dev` and `npm run build` will serve the browser app once the UI phase is completed.

---

## Prerequisites

- **Node.js** v20+ (verified with Node `v26.13.1`)
- **npm** v10+ (verified with npm `12.2.3`)

---

## Setup & Installation

```powershell
cd C:\Users\Mandy\Documents\SpriteToRig\SpriteToRig
npm install
```

---

## Running Tests & Type Checks

Run the TypeScript compiler check:

```powershell
npx tsc --noEmit
```

Run the Vitest suite once:

```powershell
npm test
```

Run Vitest in watch mode during development:

```powershell
npm run test:watch
```

---

## Running the Browser App (Once UI Phase Is Complete)

Start the Vite development server:

```powershell
npm run dev
```

Build and preview the production bundle:

```powershell
npm run build
npm run preview
```

---

## Directory Structure

```text
SpriteToRig/
├── index.html
├── package.json
├── tsconfig.json
├── vite.config.ts
├── src/
│   ├── types/
│   │   └── rig.ts                           # Shared types for plists, meshes, bones, weights, animations
│   └── engine/
│       ├── plist/
│       │   ├── parsePlist.ts                # XML (0–3) & binary plist parser + clip grouper
│       │   └── atlasExtractor.ts            # Frame slicing, un-rotation & sourceSize alignment
│       ├── geometry/
│       │   ├── contour.ts                   # Alpha mask, dilation, boundary tracing & RDP
│       │   ├── distanceTransform.ts         # Exact 2D EDT & Zhang-Suen medial axis graph
│       │   └── mesh2d.ts                    # Interior 2D Delaunay triangulation via delaunator
│       ├── renderer/
│       │   └── webgl2Renderer.ts            # WebGL2 GPU LBS mesh, wireframe & weight renderer
│       └── vision/
│           ├── opticalFlow.ts               # Pure-TS multi-scale Pyramidal Lucas-Kanade flow
│           ├── motionCluster.ts             # Rigid trajectory clustering & Procrustes fitting
│           ├── autoRig.ts                   # Rest-frame selection, joint pivots & bone hierarchy
│           └── inpaint.ts                   # Edge RGB bleed for clean WebGL bilinear sampling
└── tests/
    ├── plist.test.ts                        # Plist parsing, clip grouping & atlas extraction tests
    ├── geometry.test.ts                     # Contour, EDT, medial axis & meshing tests
    └── vision.test.ts                       # Optical flow, Procrustes & auto-rigging tests
```

import { describe, expect, it } from 'vitest';
import {
  extractAlphaMask,
  extractOuterContours,
  pointInAnyPolygon,
} from '../src/engine/geometry/contour';
import {
  euclideanDistanceTransform,
  extractSkeletonGraph,
} from '../src/engine/geometry/distanceTransform';
import { buildSpriteMesh2D } from '../src/engine/geometry/mesh2d';

function makeCanvasRgba(w: number, h: number, draw: (x: number, y: number) => boolean): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (draw(x, y)) {
        const i = (y * w + x) * 4;
        rgba[i] = 220;
        rgba[i + 1] = 180;
        rgba[i + 2] = 140;
        rgba[i + 3] = 255;
      }
    }
  }
  return rgba;
}

describe('contour & distanceTransform', () => {
  it('traces outer contours and computes exact EDT & medial axis on an L-shape', () => {
    const w = 64;
    const h = 64;
    const rgba = makeCanvasRgba(w, h, (x, y) => {
      const verticalBar = x >= 12 && x <= 26 && y >= 10 && y <= 50;
      const horizBar = x >= 12 && x <= 52 && y >= 36 && y <= 50;
      return verticalBar || horizBar;
    });

    const mask = extractAlphaMask(rgba, w, h);
    const contours = extractOuterContours(mask, w, h, 20);
    expect(contours).toHaveLength(1);
    expect(contours[0].length).toBeGreaterThan(20);

    const edt = euclideanDistanceTransform(mask, w, h);
    // Center of vertical bar (x=19, y=22) has distance ~7.0 to boundary
    expect(edt[22 * w + 19]).toBeGreaterThan(6);
    expect(edt[22 * w + 19]).toBeLessThan(9);
    // Background pixel has distance 0
    expect(edt[2 * w + 2]).toBe(0);

    const skel = extractSkeletonGraph(mask, w, h, 8);
    expect(skel.nodes.length).toBeGreaterThan(2);
    expect(skel.edges.length).toBeGreaterThan(1);
  });
});

describe('buildSpriteMesh2D', () => {
  it('generates interior triangles without bridging across a U-shaped air gap', () => {
    const w = 80;
    const h = 80;
    // U-shape with a clear 16px air gap between left and right vertical prongs
    const rgba = makeCanvasRgba(w, h, (x, y) => {
      const leftProng = x >= 14 && x <= 28 && y >= 12 && y <= 64;
      const rightProng = x >= 48 && x <= 62 && y >= 12 && y <= 64;
      const base = x >= 14 && x <= 62 && y >= 50 && y <= 64;
      return leftProng || rightProng || base;
    });

    const mesh = buildSpriteMesh2D(rgba, w, h, 10);
    expect(mesh.vertexCount).toBeGreaterThan(15);
    expect(mesh.triangleCount).toBeGreaterThan(15);

    const mask = extractAlphaMask(rgba, w, h);
    const contours = extractOuterContours(mask, w, h);

    // Every triangle centroid should lie near/inside the U-shape, never in the air gap (x=38, y=25)
    for (let t = 0; t < mesh.triangleCount; t++) {
      const ia = mesh.triangles[t * 3];
      const ib = mesh.triangles[t * 3 + 1];
      const ic = mesh.triangles[t * 3 + 2];
      const cx = (mesh.vertices[ia * 2] + mesh.vertices[ib * 2] + mesh.vertices[ic * 2]) / 3;
      const cy = (mesh.vertices[ia * 2 + 1] + mesh.vertices[ib * 2 + 1] + mesh.vertices[ic * 2 + 1]) / 3;

      const inAirGap = cx > 32 && cx < 44 && cy > 14 && cy < 44;
      expect(inAirGap).toBe(false);
    }

    // UVs should be bounded in [0, 1]
    for (let i = 0; i < mesh.uvs.length; i++) {
      expect(mesh.uvs[i]).toBeGreaterThanOrEqual(0);
      expect(mesh.uvs[i]).toBeLessThanOrEqual(1);
    }
    expect(pointInAnyPolygon(20, 30, contours)).toBe(true);
  });
});

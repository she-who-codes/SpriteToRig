import Delaunator from 'delaunator';
import type { Mesh2D, Point2D } from '../../types/rig';
import {
  dilateMask,
  extractAlphaMask,
  extractOuterContours,
  pointInAnyPolygon,
  polygonArea,
  resamplePolygon,
  simplifyClosedPolygon,
} from './contour';

/**
 * Generate a clean 2D triangle mesh strictly inside the sprite's padded alpha silhouette.
 */
export function buildSpriteMesh2D(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  spacing = 14,
): Mesh2D {
  const clampedSpacing = Math.max(5, Math.min(48, spacing));
  const rawMask = extractAlphaMask(rgba, width, height, 12);
  const mask = dilateMask(rawMask, width, height, 2);
  const rawContours = extractOuterContours(mask, width, height, 20);

  if (rawContours.length === 0) {
    // Fallback full-quad mesh if image has no alpha contour
    return {
      width,
      height,
      vertexCount: 4,
      triangleCount: 2,
      vertices: new Float32Array([0, 0, width, 0, width, height, 0, height]),
      uvs: new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]),
      triangles: new Uint32Array([0, 1, 2, 0, 2, 3]),
      boundaryIndices: [0, 1, 2, 3],
      adjacency: [
        [1, 2, 3],
        [0, 2],
        [0, 1, 3],
        [0, 2],
      ],
    };
  }

  const polys: Point2D[][] = [];
  const allPoints: Point2D[] = [];
  const isBoundaryPoint: boolean[] = [];

  for (const contour of rawContours) {
    const simplified = simplifyClosedPolygon(contour, Math.max(1.2, clampedSpacing * 0.16));
    if (polygonArea(simplified) < 20) continue;
    const resampled = resamplePolygon(simplified, clampedSpacing * 1.1);
    polys.push(resampled);
    for (const p of resampled) {
      allPoints.push({
        x: Math.max(0, Math.min(width, p.x)),
        y: Math.max(0, Math.min(height, p.y)),
      });
      isBoundaryPoint.push(true);
    }
  }

  // Generate staggered hex-grid interior points strictly inside polygons
  const rowStep = clampedSpacing * 0.866;
  const minClearance = clampedSpacing * 0.38;

  for (let row = 0, y = rowStep * 0.5; y < height; row++, y += rowStep) {
    const xOffset = (row % 2) * (clampedSpacing * 0.5);
    for (let x = xOffset + clampedSpacing * 0.5; x < width; x += clampedSpacing) {
      if (!pointInAnyPolygon(x, y, polys)) continue;
      // Skip points too close to boundary vertices to prevent sliver triangles
      let tooClose = false;
      for (let i = 0; i < allPoints.length; i++) {
        if (!isBoundaryPoint[i]) continue;
        const dx = allPoints[i].x - x;
        const dy = allPoints[i].y - y;
        if (dx * dx + dy * dy < minClearance * minClearance) {
          tooClose = true;
          break;
        }
      }
      if (!tooClose) {
        allPoints.push({ x, y });
        isBoundaryPoint.push(false);
      }
    }
  }

  const coords = new Float64Array(allPoints.length * 2);
  for (let i = 0; i < allPoints.length; i++) {
    coords[i * 2] = allPoints[i].x;
    coords[i * 2 + 1] = allPoints[i].y;
  }

  const delaunay = new Delaunator(coords);
  const rawTris = delaunay.triangles;
  const keptTris: number[] = [];

  for (let t = 0; t < rawTris.length; t += 3) {
    const ia = rawTris[t];
    const ib = rawTris[t + 1];
    const ic = rawTris[t + 2];
    const a = allPoints[ia];
    const b = allPoints[ib];
    const c = allPoints[ic];

    // Check centroid and edge midpoints stay inside silhouette polygons
    const cx = (a.x + b.x + c.x) / 3;
    const cy = (a.y + b.y + c.y) / 3;
    if (!pointInAnyPolygon(cx, cy, polys)) continue;

    // Ensure non-boundary bridges across narrow air gaps (e.g., arm to torso) are rejected
    const mabX = (a.x + b.x) * 0.5;
    const mabY = (a.y + b.y) * 0.5;
    const mbcX = (b.x + c.x) * 0.5;
    const mbcY = (b.y + c.y) * 0.5;
    const mcaX = (c.x + a.x) * 0.5;
    const mcaY = (c.y + a.y) * 0.5;
    if (
      !pointInAnyPolygon(mabX, mabY, polys) ||
      !pointInAnyPolygon(mbcX, mbcY, polys) ||
      !pointInAnyPolygon(mcaX, mcaY, polys)
    ) {
      continue;
    }

    // Ensure positive area / non-degenerate triangle
    const area2 = Math.abs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x));
    if (area2 < 0.25) continue;

    keptTris.push(ia, ib, ic);
  }

  // Compact only vertices referenced by kept triangles
  const oldToNew = new Int32Array(allPoints.length).fill(-1);
  const compactedPoints: Point2D[] = [];
  const boundaryIndices: number[] = [];

  for (let i = 0; i < keptTris.length; i++) {
    const oldIdx = keptTris[i];
    if (oldToNew[oldIdx] === -1) {
      const newIdx = compactedPoints.length;
      oldToNew[oldIdx] = newIdx;
      compactedPoints.push(allPoints[oldIdx]);
      if (isBoundaryPoint[oldIdx]) boundaryIndices.push(newIdx);
    }
    keptTris[i] = oldToNew[oldIdx];
  }

  const vertexCount = compactedPoints.length;
  const vertices = new Float32Array(vertexCount * 2);
  const uvs = new Float32Array(vertexCount * 2);
  const adjSets: Set<number>[] = Array.from({ length: vertexCount }, () => new Set<number>());

  for (let i = 0; i < vertexCount; i++) {
    const p = compactedPoints[i];
    vertices[i * 2] = p.x;
    vertices[i * 2 + 1] = p.y;
    uvs[i * 2] = p.x / width;
    uvs[i * 2 + 1] = p.y / height;
  }

  const triangles = new Uint32Array(keptTris);
  const triangleCount = triangles.length / 3;

  for (let t = 0; t < triangles.length; t += 3) {
    const a = triangles[t];
    const b = triangles[t + 1];
    const c = triangles[t + 2];
    adjSets[a].add(b).add(c);
    adjSets[b].add(a).add(c);
    adjSets[c].add(a).add(b);
  }

  return {
    width,
    height,
    vertexCount,
    triangleCount,
    vertices,
    uvs,
    triangles,
    boundaryIndices,
    adjacency: adjSets.map((s) => Array.from(s)),
  };
}

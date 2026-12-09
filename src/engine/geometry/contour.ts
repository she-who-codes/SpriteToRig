import type { Point2D } from '../../types/rig';

/**
 * Extract binary alpha mask (0 or 1) from RGBA buffer.
 */
export function extractAlphaMask(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  alphaThreshold = 16,
): Uint8Array {
  const mask = new Uint8Array(width * height);
  for (let i = 0; i < width * height; i++) {
    mask[i] = rgba[i * 4 + 3] > alphaThreshold ? 1 : 0;
  }
  return mask;
}

/**
 * Dilate binary mask by a circular radius (pixels) so anti-aliased borders stay inside the mesh.
 */
export function dilateMask(
  mask: Uint8Array,
  width: number,
  height: number,
  radius: number,
): Uint8Array {
  if (radius <= 0) return new Uint8Array(mask);
  const r = Math.ceil(radius);
  const r2 = radius * radius;
  const offsets: Array<[number, number]> = [];
  for (let dy = -r; dy <= r; dy++) {
    for (let dx = -r; dx <= r; dx++) {
      if (dx * dx + dy * dy <= r2) offsets.push([dx, dy]);
    }
  }
  const out = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (!mask[y * width + x]) continue;
      for (let k = 0; k < offsets.length; k++) {
        const nx = x + offsets[k][0];
        const ny = y + offsets[k][1];
        if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
          out[ny * width + nx] = 1;
        }
      }
    }
  }
  return out;
}

/**
 * Find connected foreground components (8-connected) and return pixel index lists.
 */
export function findConnectedComponents(
  mask: Uint8Array,
  width: number,
  height: number,
  minArea = 16,
): Uint32Array[] {
  const visited = new Uint8Array(width * height);
  const components: Uint32Array[] = [];
  const queue = new Int32Array(width * height);

  for (let i = 0; i < width * height; i++) {
    if (!mask[i] || visited[i]) continue;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    visited[i] = 1;

    while (head < tail) {
      const curr = queue[head++];
      const cx = curr % width;
      const cy = (curr - cx) / width;

      for (let dy = -1; dy <= 1; dy++) {
        const ny = cy + dy;
        if (ny < 0 || ny >= height) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = cx + dx;
          if (nx < 0 || nx >= width) continue;
          const nIdx = ny * width + nx;
          if (mask[nIdx] && !visited[nIdx]) {
            visited[nIdx] = 1;
            queue[tail++] = nIdx;
          }
        }
      }
    }

    if (tail >= minArea) {
      components.push(new Uint32Array(queue.subarray(0, tail)));
    }
  }

  components.sort((a, b) => b.length - a.length);
  return components;
}

/**
 * Trace the outer boundary of a single binary mask component using Moore-Neighbor tracing.
 */
function traceComponentBoundary(
  compMask: Uint8Array,
  width: number,
  height: number,
): Point2D[] {
  let startX = -1;
  let startY = -1;
  outer: for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (compMask[y * width + x]) {
        startX = x;
        startY = y;
        break outer;
      }
    }
  }
  if (startX === -1) return [];

  // 8-neighbors clockwise starting from West (index 0)
  const dx = [-1, -1, 0, 1, 1, 1, 0, -1];
  const dy = [0, -1, -1, -1, 0, 1, 1, 1];

  const boundary: Point2D[] = [];
  let cx = startX;
  let cy = startY;
  // Backtrack pixel came from West (since scan is top-left -> bottom-right)
  let enterDir = 0;

  const maxSteps = width * height * 4;
  let steps = 0;

  do {
    boundary.push({ x: cx + 0.5, y: cy + 0.5 });
    let found = false;
    for (let i = 0; i < 8; i++) {
      const dir = (enterDir + 1 + i) % 8;
      const nx = cx + dx[dir];
      const ny = cy + dy[dir];
      if (nx >= 0 && nx < width && ny >= 0 && ny < height && compMask[ny * width + nx]) {
        // New enterDir points from (nx, ny) back toward the last empty neighbor
        enterDir = (dir + 4) % 8;
        cx = nx;
        cy = ny;
        found = true;
        break;
      }
    }
    if (!found) break;
    steps++;
  } while ((cx !== startX || cy !== startY) && steps < maxSteps);

  return boundary;
}

/**
 * Extract closed outer boundary polygons for every significant connected component in the mask.
 */
export function extractOuterContours(
  mask: Uint8Array,
  width: number,
  height: number,
  minArea = 24,
): Point2D[][] {
  const components = findConnectedComponents(mask, width, height, minArea);
  const contours: Point2D[][] = [];

  for (const comp of components) {
    const compMask = new Uint8Array(width * height);
    for (let i = 0; i < comp.length; i++) {
      compMask[comp[i]] = 1;
    }
    const raw = traceComponentBoundary(compMask, width, height);
    if (raw.length >= 3) {
      contours.push(raw);
    }
  }

  return contours;
}

function perpDistance(p: Point2D, a: Point2D, b: Point2D): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const lenSq = dx * dx + dy * dy;
  if (lenSq < 1e-12) return Math.hypot(p.x - a.x, p.y - a.y);
  const t = Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / lenSq));
  const px = a.x + t * dx;
  const py = a.y + t * dy;
  return Math.hypot(p.x - px, p.y - py);
}

function rdpOpen(points: Point2D[], epsilon: number): Point2D[] {
  if (points.length <= 2) return points;
  let maxDist = 0;
  let maxIdx = 0;
  const first = points[0];
  const last = points[points.length - 1];

  for (let i = 1; i < points.length - 1; i++) {
    const d = perpDistance(points[i], first, last);
    if (d > maxDist) {
      maxDist = d;
      maxIdx = i;
    }
  }

  if (maxDist > epsilon) {
    const left = rdpOpen(points.slice(0, maxIdx + 1), epsilon);
    const right = rdpOpen(points.slice(maxIdx), epsilon);
    return [...left.slice(0, -1), ...right];
  }
  return [first, last];
}

/**
 * Ramer-Douglas-Peucker simplification for a closed polygon.
 */
export function simplifyClosedPolygon(points: Point2D[], epsilon: number): Point2D[] {
  if (points.length <= 4) return points;
  // Split at two maximally separated points so seam placement is stable
  let idxA = 0;
  let idxB = Math.floor(points.length / 2);
  let bestDist = -1;
  for (let i = 0; i < points.length; i++) {
    const d = Math.hypot(points[i].x - points[0].x, points[i].y - points[0].y);
    if (d > bestDist) {
      bestDist = d;
      idxB = i;
    }
  }
  if (idxB === 0) idxB = Math.floor(points.length / 2);

  const half1 = points.slice(idxA, idxB + 1);
  const half2 = [...points.slice(idxB), points[0]];
  const simp1 = rdpOpen(half1, epsilon);
  const simp2 = rdpOpen(half2, epsilon);
  const merged = [...simp1.slice(0, -1), ...simp2.slice(0, -1)];
  return merged.length >= 3 ? merged : points.slice(0, 3);
}

/**
 * Subdivide polygon edges longer than maxEdgeLen so boundary curves stay smooth under Delaunay.
 */
export function resamplePolygon(points: Point2D[], maxEdgeLen: number): Point2D[] {
  const out: Point2D[] = [];
  for (let i = 0; i < points.length; i++) {
    const a = points[i];
    const b = points[(i + 1) % points.length];
    out.push(a);
    const len = Math.hypot(b.x - a.x, b.y - a.y);
    if (len > maxEdgeLen) {
      const steps = Math.ceil(len / maxEdgeLen);
      for (let s = 1; s < steps; s++) {
        const t = s / steps;
        out.push({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });
      }
    }
  }
  return out;
}

export function pointInPolygon(x: number, y: number, poly: Point2D[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i].x;
    const yi = poly[i].y;
    const xj = poly[j].x;
    const yj = poly[j].y;
    const intersect =
      yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

export function pointInAnyPolygon(x: number, y: number, polys: Point2D[][]): boolean {
  for (let i = 0; i < polys.length; i++) {
    if (pointInPolygon(x, y, polys[i])) return true;
  }
  return false;
}

export function polygonArea(poly: Point2D[]): number {
  let area = 0;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    area += poly[j].x * poly[i].y - poly[i].x * poly[j].y;
  }
  return Math.abs(area) * 0.5;
}

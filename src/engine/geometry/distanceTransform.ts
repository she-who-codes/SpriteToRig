import type { Point2D } from '../../types/rig';

export interface SkeletonNode {
  id: number;
  x: number;
  y: number;
  radius: number;
  degree: number;
}

export interface SkeletonGraph {
  nodes: SkeletonNode[];
  edges: Array<[number, number]>;
}

const INF = 1e20;

function edt1d(f: Float32Array, n: number, d: Float32Array, v: Int32Array, z: Float32Array): void {
  let k = 0;
  v[0] = 0;
  z[0] = -INF;
  z[1] = INF;

  for (let q = 1; q < n; q++) {
    let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k--;
      s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = INF;
  }

  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const diff = q - v[k];
    d[q] = diff * diff + f[v[k]];
  }
}

/**
 * Exact O(W*H) Felzenszwalb-Huttenlocher 2D Euclidean Distance Transform.
 * Returns distance of each foreground pixel to the nearest background (0) pixel.
 */
export function euclideanDistanceTransform(
  mask: Uint8Array,
  width: number,
  height: number,
): Float32Array {
  const maxDim = Math.max(width, height);
  const f = new Float32Array(maxDim);
  const d = new Float32Array(maxDim);
  const v = new Int32Array(maxDim);
  const z = new Float32Array(maxDim + 1);
  const distSq = new Float32Array(width * height);

  // Transform along columns
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) {
      f[y] = mask[y * width + x] ? INF : 0;
    }
    edt1d(f, height, d, v, z);
    for (let y = 0; y < height; y++) {
      distSq[y * width + x] = d[y];
    }
  }

  // Transform along rows
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      f[x] = distSq[rowOff + x];
    }
    edt1d(f, width, d, v, z);
    for (let x = 0; x < width; x++) {
      distSq[rowOff + x] = Math.sqrt(d[x]);
    }
  }

  return distSq;
}

/**
 * Zhang-Suen topological thinning to extract 1px-wide medial axis skeleton.
 */
export function zhangSuenThinning(
  mask: Uint8Array,
  width: number,
  height: number,
): Uint8Array {
  const img = new Uint8Array(mask);
  const toRemove: number[] = [];
  let changed = true;
  let iter = 0;

  while (changed && iter < 256) {
    changed = false;
    iter++;

    for (let step = 0; step < 2; step++) {
      toRemove.length = 0;
      for (let y = 1; y < height - 1; y++) {
        for (let x = 1; x < width - 1; x++) {
          const idx = y * width + x;
          if (!img[idx]) continue;

          // P2..P9 clockwise starting North
          const p2 = img[(y - 1) * width + x];
          const p3 = img[(y - 1) * width + (x + 1)];
          const p4 = img[y * width + (x + 1)];
          const p5 = img[(y + 1) * width + (x + 1)];
          const p6 = img[(y + 1) * width + x];
          const p7 = img[(y + 1) * width + (x - 1)];
          const p8 = img[y * width + (x - 1)];
          const p9 = img[(y - 1) * width + (x - 1)];

          const neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
          if (neighbors < 2 || neighbors > 6) continue;

          let transitions = 0;
          if (p2 === 0 && p3 === 1) transitions++;
          if (p3 === 0 && p4 === 1) transitions++;
          if (p4 === 0 && p5 === 1) transitions++;
          if (p5 === 0 && p6 === 1) transitions++;
          if (p6 === 0 && p7 === 1) transitions++;
          if (p7 === 0 && p8 === 1) transitions++;
          if (p8 === 0 && p9 === 1) transitions++;
          if (p9 === 0 && p2 === 1) transitions++;
          if (transitions !== 1) continue;

          if (step === 0) {
            if (p2 * p4 * p6 !== 0) continue;
            if (p4 * p6 * p8 !== 0) continue;
          } else {
            if (p2 * p4 * p8 !== 0) continue;
            if (p2 * p6 * p8 !== 0) continue;
          }
          toRemove.push(idx);
        }
      }

      if (toRemove.length > 0) {
        changed = true;
        for (let i = 0; i < toRemove.length; i++) {
          img[toRemove[i]] = 0;
        }
      }
    }
  }

  return img;
}

/**
 * Convert thinned medial-axis image into a simplified graph and prune short boundary spurs.
 */
export function extractSkeletonGraph(
  mask: Uint8Array,
  width: number,
  height: number,
  minSpurLength = 10,
): SkeletonGraph {
  const distMap = euclideanDistanceTransform(mask, width, height);
  const thinned = zhangSuenThinning(mask, width, height);

  const pixelToId = new Int32Array(width * height).fill(-1);
  const points: Point2D[] = [];

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      if (thinned[idx]) {
        pixelToId[idx] = points.length;
        points.push({ x, y });
      }
    }
  }

  if (points.length === 0) return { nodes: [], edges: [] };

  const adj: Set<number>[] = points.map(() => new Set<number>());
  for (let id = 0; id < points.length; id++) {
    const { x, y } = points[id];
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dy === 0) continue;
        const nx = x + dx;
        const ny = y + dy;
        if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
        const nid = pixelToId[ny * width + nx];
        if (nid !== -1 && nid !== id) adj[id].add(nid);
      }
    }
  }

  // Iteratively prune leaf spurs shorter than minSpurLength
  const active = new Uint8Array(points.length).fill(1);
  let pruned = true;
  while (pruned) {
    pruned = false;
    for (let id = 0; id < points.length; id++) {
      if (!active[id] || adj[id].size !== 1) continue;
      // Walk from leaf to nearest branch/endpoint
      const chain: number[] = [id];
      let prev = -1;
      let curr = id;
      let length = 0;

      while (true) {
        const nexts = Array.from(adj[curr]).filter((n) => n !== prev && active[n]);
        if (nexts.length !== 1) break;
        const nxt = nexts[0];
        length += Math.hypot(points[nxt].x - points[curr].x, points[nxt].y - points[curr].y);
        if (adj[nxt].size >= 3 || length > minSpurLength) {
          if (adj[nxt].size >= 3 && length < minSpurLength) {
            // Prune this short spur
            for (const c of chain) {
              active[c] = 0;
              for (const nb of adj[c]) adj[nb].delete(c);
              adj[c].clear();
            }
            pruned = true;
          }
          break;
        }
        chain.push(nxt);
        prev = curr;
        curr = nxt;
      }
    }
  }

  // Collapse degree-2 chains into clean segments
  const keyIds = new Set<number>();
  for (let id = 0; id < points.length; id++) {
    if (!active[id]) continue;
    if (adj[id].size !== 2) keyIds.add(id);
  }
  // Handle pure loop fallback
  if (keyIds.size === 0) {
    const first = active.findIndex((v) => v === 1);
    if (first !== -1) keyIds.add(first);
  }

  const nodeMap = new Map<number, number>();
  const nodes: SkeletonNode[] = [];
  for (const id of keyIds) {
    const { x, y } = points[id];
    nodeMap.set(id, nodes.length);
    nodes.push({
      id: nodes.length,
      x: x + 0.5,
      y: y + 0.5,
      radius: distMap[y * width + x],
      degree: adj[id].size,
    });
  }

  const edges: Array<[number, number]> = [];
  const visitedEdges = new Set<string>();

  for (const startKey of keyIds) {
    for (const firstStep of adj[startKey]) {
      if (!active[firstStep]) continue;
      let prev = startKey;
      let curr = firstStep;
      const trace: number[] = [startKey, curr];

      while (!keyIds.has(curr)) {
        const nexts = Array.from(adj[curr]).filter((n) => n !== prev && active[n]);
        if (nexts.length === 0) break;
        prev = curr;
        curr = nexts[0];
        trace.push(curr);
        if (trace.length > points.length) break;
      }

      const endKey = curr;
      if (!nodeMap.has(endKey)) continue;
      const a = nodeMap.get(startKey)!;
      const b = nodeMap.get(endKey)!;
      if (a === b) continue;
      const sig = a < b ? `${a}:${b}` : `${b}:${a}`;
      if (visitedEdges.has(sig)) continue;
      visitedEdges.add(sig);

      // Subdivide long curved chains into ~18px sub-segments so bones follow curves
      let lastNode = a;
      let accum = 0;
      for (let i = 1; i < trace.length - 1; i++) {
        const pPrev = points[trace[i - 1]];
        const pCurr = points[trace[i]];
        accum += Math.hypot(pCurr.x - pPrev.x, pCurr.y - pPrev.y);
        if (accum >= 18) {
          const midIdx = nodes.length;
          nodes.push({
            id: midIdx,
            x: pCurr.x + 0.5,
            y: pCurr.y + 0.5,
            radius: distMap[pCurr.y * width + pCurr.x],
            degree: 2,
          });
          edges.push([lastNode, midIdx]);
          lastNode = midIdx;
          accum = 0;
        }
      }
      edges.push([lastNode, b]);
    }
  }

  return { nodes, edges };
}

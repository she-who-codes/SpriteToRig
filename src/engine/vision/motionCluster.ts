import type { Point2D } from '../../types/rig';
import type { FlowField } from './opticalFlow';

export interface RigidTransform2D {
  /** Rotation in radians */
  angle: number;
  tx: number;
  ty: number;
  /** Centroid in rest space */
  cx: number;
  cy: number;
}

export interface MotionClusterResult {
  /** Per-pixel cluster ID (-1 for background) */
  labelMap: Int32Array;
  clusterCount: number;
  /** Seed points in rest frame per cluster */
  clusterSeeds: Point2D[][];
  /** Per-cluster, per-frameIndex fitted rigid transform */
  transforms: Map<number, Map<number, RigidTransform2D>>;
  /** Pairwise boundary adjacency between cluster IDs */
  adjacency: Array<[number, number]>;
}

/**
 * Fit 2D rigid transform (Procrustes / Kabsch) mapping `src` points to `dst` points:
 * dst ~ R(angle) * (src - cSrc) + cDst
 */
export function fitRigidTransform2D(src: Point2D[], dst: Point2D[]): RigidTransform2D {
  const n = Math.min(src.length, dst.length);
  if (n === 0) return { angle: 0, tx: 0, ty: 0, cx: 0, cy: 0 };

  let sx = 0;
  let sy = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < n; i++) {
    sx += src[i].x;
    sy += src[i].y;
    dx += dst[i].x;
    dy += dst[i].y;
  }
  sx /= n;
  sy /= n;
  dx /= n;
  dy /= n;

  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    const px = src[i].x - sx;
    const py = src[i].y - sy;
    const qx = dst[i].x - dx;
    const qy = dst[i].y - dy;
    num += px * qy - py * qx;
    den += px * qx + py * qy;
  }

  const angle = Math.atan2(num, den);
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  // p' = R * p + t => t = cDst - R * cSrc
  const tx = dx - (cos * sx - sin * sy);
  const ty = dy - (sin * sx + cos * sy);
  return { angle, tx, ty, cx: sx, cy: sy };
}

/**
 * Segment foreground pixels into coherent rigid parts using rotation-invariant
 * pairwise distance-change scores across all animation frames.
 */
export function clusterRigidParts(
  mask: Uint8Array,
  width: number,
  height: number,
  flowFields: Map<number, FlowField>,
  maxClusters = 10,
): MotionClusterResult {
  const frameIds = Array.from(flowFields.keys());
  const step = Math.max(4, Math.round(Math.min(width, height) / 36));
  const cols = Math.ceil(width / step);
  const rows = Math.ceil(height / step);

  interface Seed {
    id: number;
    gx: number;
    gy: number;
    x: number;
    y: number;
    trajX: Float32Array;
    trajY: Float32Array;
  }

  const seeds: Seed[] = [];
  const gridToSeed = new Int32Array(cols * rows).fill(-1);

  for (let gy = 0; gy < rows; gy++) {
    const y = Math.min(height - 1, Math.floor((gy + 0.5) * step));
    for (let gx = 0; gx < cols; gx++) {
      const x = Math.min(width - 1, Math.floor((gx + 0.5) * step));
      const pIdx = y * width + x;
      if (!mask[pIdx]) continue;

      const trajX = new Float32Array(frameIds.length);
      const trajY = new Float32Array(frameIds.length);
      for (let f = 0; f < frameIds.length; f++) {
        const flow = flowFields.get(frameIds[f])!;
        trajX[f] = x + flow.u[pIdx];
        trajY[f] = y + flow.v[pIdx];
      }

      const id = seeds.length;
      gridToSeed[gy * cols + gx] = id;
      seeds.push({ id, gx, gy, x, y, trajX, trajY });
    }
  }

  const labelMap = new Int32Array(width * height).fill(-1);
  if (seeds.length === 0) {
    return {
      labelMap,
      clusterCount: 0,
      clusterSeeds: [],
      transforms: new Map(),
      adjacency: [],
    };
  }

  // Compute rotation-invariant non-rigidity edge weights between 4-neighbor seeds
  interface Edge {
    a: number;
    b: number;
    cost: number;
  }
  const edges: Edge[] = [];
  const dirs = [
    [1, 0],
    [0, 1],
    [1, 1],
    [-1, 1],
  ];

  for (const s of seeds) {
    for (const [dx, dy] of dirs) {
      const nx = s.gx + dx;
      const ny = s.gy + dy;
      if (nx < 0 || nx >= cols || ny < 0 || ny >= rows) continue;
      const nbId = gridToSeed[ny * cols + nx];
      if (nbId === -1) continue;
      const nb = seeds[nbId];

      const restDist = Math.hypot(nb.x - s.x, nb.y - s.y);
      let maxStretch = 0;
      let velDiffSum = 0;
      for (let f = 0; f < frameIds.length; f++) {
        const d = Math.hypot(nb.trajX[f] - s.trajX[f], nb.trajY[f] - s.trajY[f]);
        const stretch = Math.abs(d - restDist);
        if (stretch > maxStretch) maxStretch = stretch;

        const dvx = (nb.trajX[f] - nb.x) - (s.trajX[f] - s.x);
        const dvy = (nb.trajY[f] - nb.y) - (s.trajY[f] - s.y);
        velDiffSum += Math.hypot(dvx, dvy);
      }

      const avgVelDiff = velDiffSum / Math.max(1, frameIds.length);
      const cost = maxStretch * 1.4 + avgVelDiff * 0.45;
      edges.push({ a: s.id, b: nb.id, cost });
    }
  }

  // Kruskal / Felzenszwalb-style agglomerative merging with adaptive threshold
  edges.sort((e1, e2) => e1.cost - e2.cost);

  const parent = new Int32Array(seeds.length);
  const compSize = new Int32Array(seeds.length).fill(1);
  const internalMax = new Float32Array(seeds.length).fill(0);
  for (let i = 0; i < seeds.length; i++) parent[i] = i;

  const find = (x: number): number => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };

  let activeClusters = seeds.length;
  const kScale = Math.max(2.0, step * 0.45);

  for (const e of edges) {
    const ra = find(e.a);
    const rb = find(e.b);
    if (ra === rb) continue;

    const threshA = internalMax[ra] + kScale / compSize[ra];
    const threshB = internalMax[rb] + kScale / compSize[rb];
    if (e.cost <= Math.min(threshA, threshB)) {
      if (compSize[ra] < compSize[rb]) {
        parent[ra] = rb;
        compSize[rb] += compSize[ra];
        internalMax[rb] = Math.max(internalMax[rb], e.cost);
      } else {
        parent[rb] = ra;
        compSize[ra] += compSize[rb];
        internalMax[ra] = Math.max(internalMax[ra], e.cost);
      }
      activeClusters--;
    }
  }

  // Merge tiny fragments or excess clusters beyond maxClusters
  const minClusterSeeds = Math.max(3, Math.floor(seeds.length * 0.035));
  for (const e of edges) {
    const ra = find(e.a);
    const rb = find(e.b);
    if (ra === rb) continue;
    const tooSmall = compSize[ra] < minClusterSeeds || compSize[rb] < minClusterSeeds;
    if (tooSmall || activeClusters > maxClusters) {
      if (compSize[ra] < compSize[rb]) {
        parent[ra] = rb;
        compSize[rb] += compSize[ra];
      } else {
        parent[rb] = ra;
        compSize[ra] += compSize[rb];
      }
      activeClusters--;
    }
  }

  // Compact cluster IDs
  const rootToCluster = new Map<number, number>();
  const clusterSeeds: Point2D[][] = [];
  const seedClusterId = new Int32Array(seeds.length);

  for (let i = 0; i < seeds.length; i++) {
    const r = find(i);
    let cid = rootToCluster.get(r);
    if (cid === undefined) {
      cid = clusterSeeds.length;
      rootToCluster.set(r, cid);
      clusterSeeds.push([]);
    }
    seedClusterId[i] = cid;
    clusterSeeds[cid].push({ x: seeds[i].x, y: seeds[i].y });
  }

  const clusterCount = clusterSeeds.length;

  // Assign every foreground pixel to nearest seed's cluster
  for (let y = 0; y < height; y++) {
    const gy = Math.min(rows - 1, Math.floor(y / step));
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      if (!mask[idx]) continue;
      const gx = Math.min(cols - 1, Math.floor(x / step));
      let sid = gridToSeed[gy * cols + gx];
      if (sid === -1) {
        // Fallback nearest seed
        let bestD = Infinity;
        for (let i = 0; i < seeds.length; i++) {
          const d = (seeds[i].x - x) ** 2 + (seeds[i].y - y) ** 2;
          if (d < bestD) {
            bestD = d;
            sid = i;
          }
        }
      }
      labelMap[idx] = sid >= 0 ? seedClusterId[sid] : 0;
    }
  }

  // Fit per-cluster, per-frame rigid transforms
  const transforms = new Map<number, Map<number, RigidTransform2D>>();
  for (let cid = 0; cid < clusterCount; cid++) {
    const perFrame = new Map<number, RigidTransform2D>();
    const cidSeeds = seeds.filter((s) => seedClusterId[s.id] === cid);
    const srcPts = cidSeeds.map((s) => ({ x: s.x, y: s.y }));

    for (let f = 0; f < frameIds.length; f++) {
      const dstPts = cidSeeds.map((s) => ({ x: s.trajX[f], y: s.trajY[f] }));
      perFrame.set(frameIds[f], fitRigidTransform2D(srcPts, dstPts));
    }
    transforms.set(cid, perFrame);
  }

  // Extract cluster boundary adjacency
  const adjSet = new Set<string>();
  const adjacency: Array<[number, number]> = [];
  for (const e of edges) {
    const ca = seedClusterId[e.a];
    const cb = seedClusterId[e.b];
    if (ca === cb) continue;
    const key = ca < cb ? `${ca}:${cb}` : `${cb}:${ca}`;
    if (!adjSet.has(key)) {
      adjSet.add(key);
      adjacency.push(ca < cb ? [ca, cb] : [cb, ca]);
    }
  }

  return {
    labelMap,
    clusterCount,
    clusterSeeds,
    transforms,
    adjacency,
  };
}

import type {
  AnimationClip,
  AutoRigOptions,
  Bone,
  NormalizedFrame,
  Point2D,
} from '../../types/rig';
import { extractAlphaMask } from '../geometry/contour';
import { extractSkeletonGraph, type SkeletonGraph } from '../geometry/distanceTransform';
import { clusterRigidParts, type MotionClusterResult } from './motionCluster';
import type { FlowField } from './opticalFlow';

const BONE_PALETTE = [
  '#38bdf8',
  '#f472b6',
  '#34d399',
  '#fbbf24',
  '#a78bfa',
  '#fb7185',
  '#2dd4bf',
  '#f97316',
  '#60a5fa',
  '#c084fc',
];

/**
 * Automatically pick the best rest frame across all frames:
 * prefers frames with larger bounding/silhouette spread (fewer overlapping limbs).
 */
export function selectRestFrame(frames: NormalizedFrame[]): number {
  let bestIdx = 0;
  let bestScore = -1;

  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    if (f.opaquePixelCount === 0) continue;
    const bboxArea = f.bounds.w * f.bounds.h;
    const spreadRatio = bboxArea / Math.max(1, f.opaquePixelCount);
    const score = bboxArea * 0.65 + f.opaquePixelCount * 0.35 + spreadRatio * 80;
    if (score > bestScore) {
      bestScore = score;
      bestIdx = i;
    }
  }
  return bestIdx;
}

/**
 * Estimate the 2D instantaneous center of rotation (joint pivot) between two rigid clusters
 * across frames using least-squares solution of `(I - R_rel) * q = t_rel`.
 */
function estimateJointPivot(
  clusterA: number,
  clusterB: number,
  clusterResult: MotionClusterResult,
  restSeedsA: Point2D[],
  restSeedsB: Point2D[],
): Point2D {
  // Compute boundary midpoint as geometric prior / fallback
  let minPairDist = Infinity;
  let midX = 0;
  let midY = 0;
  for (const a of restSeedsA) {
    for (const b of restSeedsB) {
      const d = (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
      if (d < minPairDist) {
        minPairDist = d;
        midX = (a.x + b.x) * 0.5;
        midY = (a.y + b.y) * 0.5;
      }
    }
  }

  const tfMapA = clusterResult.transforms.get(clusterA);
  const tfMapB = clusterResult.transforms.get(clusterB);
  if (!tfMapA || !tfMapB) return { x: midX, y: midY };

  // Accumulate normal equations A^T A q = A^T b with weak prior toward boundary midpoint
  const priorWeight = 0.08;
  let h00 = priorWeight;
  let h01 = 0;
  let h11 = priorWeight;
  let rhs0 = priorWeight * midX;
  let rhs1 = priorWeight * midY;
  let usableFrames = 0;

  for (const [frameIdx, tfA] of tfMapA.entries()) {
    const tfB = tfMapB.get(frameIdx);
    if (!tfB) continue;

    // Relative transform M_rel = inv(T_A) * T_B maps rest points of B into A's rest frame
    const ca = Math.cos(tfA.angle);
    const sa = Math.sin(tfA.angle);

    // inv(R_A) * R_B = R(theta_B - theta_A)
    const dTheta = tfB.angle - tfA.angle;
    if (Math.abs(Math.sin(dTheta)) < 0.045) continue;

    const cRel = Math.cos(dTheta);
    const sRel = Math.sin(dTheta);
    const dtX = tfB.tx - tfA.tx;
    const dtY = tfB.ty - tfA.ty;
    const tRelX = ca * dtX + sa * dtY;
    const tRelY = -sa * dtX + ca * dtY;

    // Row 0: (1 - cRel) * qx + sRel * qy = tRelX
    // Row 1: -sRel * qx + (1 - cRel) * qy = tRelY
    const a00 = 1 - cRel;
    const a01 = sRel;
    const a10 = -sRel;
    const a11 = 1 - cRel;

    h00 += a00 * a00 + a10 * a10;
    h01 += a00 * a01 + a10 * a11;
    h11 += a01 * a01 + a11 * a11;
    rhs0 += a00 * tRelX + a10 * tRelY;
    rhs1 += a01 * tRelX + a11 * tRelY;
    usableFrames++;
  }

  if (usableFrames === 0) return { x: midX, y: midY };
  const det = h00 * h11 - h01 * h01;
  if (Math.abs(det) < 1e-6) return { x: midX, y: midY };

  const qx = (h11 * rhs0 - h01 * rhs1) / det;
  const qy = (h00 * rhs1 - h01 * rhs0) / det;

  // Guard: pivot shouldn't shoot wildly far away from the cluster interface
  const distFromMid = Math.hypot(qx - midX, qy - midY);
  const maxDrift = Math.max(24, Math.sqrt(minPairDist) * 2.5);
  if (!Number.isFinite(distFromMid) || distFromMid > maxDrift) {
    return { x: midX, y: midY };
  }
  return { x: qx, y: qy };
}

function centroidOf(pts: Point2D[]): Point2D {
  if (pts.length === 0) return { x: 0, y: 0 };
  let sx = 0;
  let sy = 0;
  for (const p of pts) {
    sx += p.x;
    sy += p.y;
  }
  return { x: sx / pts.length, y: sy / pts.length };
}

function farthestPointFrom(pts: Point2D[], origin: Point2D): Point2D {
  let best = origin;
  let maxD = -1;
  for (const p of pts) {
    const d = (p.x - origin.x) ** 2 + (p.y - origin.y) ** 2;
    if (d > maxD) {
      maxD = d;
      best = p;
    }
  }
  return best;
}

/**
 * Fallback / supplement: build bones directly from a medial-axis skeleton graph
 * rooted at the thickest central node.
 */
function buildBonesFromMedialAxis(
  graph: SkeletonGraph,
  maxBones: number,
  startIdx: number,
): Bone[] {
  if (graph.nodes.length === 0) return [];
  // Pick node with highest inscribed radius as root (torso core)
  let rootNodeId = 0;
  for (let i = 1; i < graph.nodes.length; i++) {
    if (graph.nodes[i].radius > graph.nodes[rootNodeId].radius) {
      rootNodeId = i;
    }
  }

  const adj = new Map<number, number[]>();
  for (const [a, b] of graph.edges) {
    adj.set(a, [...(adj.get(a) ?? []), b]);
    adj.set(b, [...(adj.get(b) ?? []), a]);
  }

  const bones: Bone[] = [];
  const rootNode = graph.nodes[rootNodeId];
  const rootId = `bone_${startIdx}`;
  bones.push({
    id: rootId,
    name: 'root_torso',
    parentId: null,
    x: rootNode.x,
    y: rootNode.y,
    length: Math.max(12, rootNode.radius * 1.2),
    rotation: -Math.PI / 2,
    color: BONE_PALETTE[startIdx % BONE_PALETTE.length],
  });

  const visited = new Set<number>([rootNodeId]);
  const queue: Array<{ nodeId: number; parentBoneId: string }> = [
    { nodeId: rootNodeId, parentBoneId: rootId },
  ];

  let count = startIdx + 1;
  while (queue.length > 0 && bones.length < maxBones) {
    const { nodeId, parentBoneId } = queue.shift()!;
    const curr = graph.nodes[nodeId];
    for (const nbId of adj.get(nodeId) ?? []) {
      if (visited.has(nbId)) continue;
      visited.add(nbId);
      if (bones.length >= maxBones) break;

      const nb = graph.nodes[nbId];
      const dx = nb.x - curr.x;
      const dy = nb.y - curr.y;
      const len = Math.max(8, Math.hypot(dx, dy));
      const boneId = `bone_${count}`;
      bones.push({
        id: boneId,
        name: `limb_${count}`,
        parentId: parentBoneId,
        x: curr.x,
        y: curr.y,
        length: len,
        rotation: Math.atan2(dy, dx),
        color: BONE_PALETTE[count % BONE_PALETTE.length],
      });
      count++;
      queue.push({ nodeId: nbId, parentBoneId: boneId });
    }
  }

  return bones;
}

/**
 * Construct a hierarchical Bone rig from animation motion clusters + medial axis geometry.
 */
export function buildAutoRigFromMotion(
  restFrame: NormalizedFrame,
  flowFields: Map<number, FlowField>,
  options: AutoRigOptions,
): { bones: Bone[]; clusterResult: MotionClusterResult; skeleton: SkeletonGraph } {
  const { width, height, rgba } = restFrame;
  const mask = extractAlphaMask(rgba, width, height, 16);
  const skeleton = extractSkeletonGraph(mask, width, height, Math.max(8, Math.min(width, height) * 0.06));
  const clusterResult = clusterRigidParts(
    mask,
    width,
    height,
    flowFields,
    Math.max(2, options.maxBones),
  );

  // If motion clustering only saw 1 rigid blob (e.g., static pose or minimal motion),
  // fall back to medial-axis anatomical tree.
  if (clusterResult.clusterCount <= 1) {
    const fallbackBones = buildBonesFromMedialAxis(skeleton, options.maxBones, 0);
    if (fallbackBones.length === 0) {
      fallbackBones.push({
        id: 'bone_0',
        name: 'root',
        parentId: null,
        x: width * 0.5,
        y: height * 0.5,
        length: Math.max(16, Math.min(width, height) * 0.25),
        rotation: -Math.PI / 2,
        color: BONE_PALETTE[0],
      });
    }
    return { bones: fallbackBones, clusterResult, skeleton };
  }

  // Pick root cluster = largest area * centrality
  const centerX = restFrame.bounds.x + restFrame.bounds.w * 0.5;
  const centerY = restFrame.bounds.y + restFrame.bounds.h * 0.5;
  let rootCid = 0;
  let bestRootScore = -Infinity;

  for (let cid = 0; cid < clusterResult.clusterCount; cid++) {
    const seeds = clusterResult.clusterSeeds[cid];
    const c = centroidOf(seeds);
    const distToCenter = Math.hypot(c.x - centerX, c.y - centerY);
    const score = seeds.length * 1.5 - distToCenter * 0.4;
    if (score > bestRootScore) {
      bestRootScore = score;
      rootCid = cid;
    }
  }

  // Build spanning tree from root cluster across cluster adjacency
  const adjMap = new Map<number, number[]>();
  for (let cid = 0; cid < clusterResult.clusterCount; cid++) adjMap.set(cid, []);
  for (const [a, b] of clusterResult.adjacency) {
    adjMap.get(a)!.push(b);
    adjMap.get(b)!.push(a);
  }

  // Connect any disconnected components to nearest cluster by centroid distance
  const visited = new Set<number>([rootCid]);
  const parentCluster = new Map<number, number | null>([[rootCid, null]]);
  const queue: number[] = [rootCid];

  while (visited.size < clusterResult.clusterCount) {
    if (queue.length === 0) {
      // Find closest unvisited cluster to any visited cluster
      let bestVis = rootCid;
      let bestUnvis = -1;
      let bestD = Infinity;
      for (const vc of visited) {
        const ca = centroidOf(clusterResult.clusterSeeds[vc]);
        for (let uc = 0; uc < clusterResult.clusterCount; uc++) {
          if (visited.has(uc)) continue;
          const cb = centroidOf(clusterResult.clusterSeeds[uc]);
          const d = (ca.x - cb.x) ** 2 + (ca.y - cb.y) ** 2;
          if (d < bestD) {
            bestD = d;
            bestVis = vc;
            bestUnvis = uc;
          }
        }
      }
      if (bestUnvis === -1) break;
      visited.add(bestUnvis);
      parentCluster.set(bestUnvis, bestVis);
      queue.push(bestUnvis);
    }

    const curr = queue.shift()!;
    for (const nb of adjMap.get(curr) ?? []) {
      if (visited.has(nb)) continue;
      visited.add(nb);
      parentCluster.set(nb, curr);
      queue.push(nb);
    }
  }

  // Emit Bone hierarchy in topological BFS order
  const bones: Bone[] = [];
  const cidToBoneId = new Map<number, string>();
  const bfsOrder: number[] = [rootCid];
  for (let i = 0; i < bfsOrder.length; i++) {
    const p = bfsOrder[i];
    for (const [cid, par] of parentCluster.entries()) {
      if (par === p) bfsOrder.push(cid);
    }
  }

  const rootSeeds = clusterResult.clusterSeeds[rootCid];
  const rootC = centroidOf(rootSeeds);
  const rootTip = farthestPointFrom(rootSeeds, rootC);
  const rootAngle =
    Math.hypot(rootTip.x - rootC.x, rootTip.y - rootC.y) > 4
      ? Math.atan2(rootTip.y - rootC.y, rootTip.x - rootC.x)
      : -Math.PI / 2;

  const rootBoneId = 'bone_0';
  cidToBoneId.set(rootCid, rootBoneId);
  bones.push({
    id: rootBoneId,
    name: 'root_body',
    parentId: null,
    x: rootC.x,
    y: rootC.y,
    length: Math.max(14, Math.hypot(rootTip.x - rootC.x, rootTip.y - rootC.y) * 0.65),
    rotation: rootAngle,
    color: BONE_PALETTE[0],
  });

  for (let i = 1; i < bfsOrder.length && bones.length < options.maxBones; i++) {
    const cid = bfsOrder[i];
    const parCid = parentCluster.get(cid)!;
    const parBoneId = cidToBoneId.get(parCid) ?? rootBoneId;
    const seeds = clusterResult.clusterSeeds[cid];
    const parSeeds = clusterResult.clusterSeeds[parCid];

    const pivot = estimateJointPivot(parCid, cid, clusterResult, parSeeds, seeds);
    const distal = farthestPointFrom(seeds, pivot);
    const dx = distal.x - pivot.x;
    const dy = distal.y - pivot.y;
    const len = Math.max(10, Math.hypot(dx, dy) * 0.85);
    const angle = Math.hypot(dx, dy) > 2 ? Math.atan2(dy, dx) : 0;

    const boneId = `bone_${bones.length}`;
    cidToBoneId.set(cid, boneId);
    bones.push({
      id: boneId,
      name: `part_${bones.length}`,
      parentId: parBoneId,
      x: pivot.x,
      y: pivot.y,
      length: len,
      rotation: angle,
      color: BONE_PALETTE[bones.length % BONE_PALETTE.length],
    });
  }

  return { bones, clusterResult, skeleton };
}

/**
 * Sample representative frame indices across all animation clips for motion analysis.
 */
export function selectMotionAnalysisFrames(
  clips: AnimationClip[],
  restFrameIndex: number,
  maxFrames = 18,
): number[] {
  const chosen = new Set<number>([restFrameIndex]);
  for (const clip of clips) {
    if (clip.frameIndices.length === 0) continue;
    const stride = Math.max(1, Math.floor(clip.frameIndices.length / Math.max(2, Math.floor(maxFrames / Math.max(1, clips.length)))));
    for (let i = 0; i < clip.frameIndices.length; i += stride) {
      if (chosen.size >= maxFrames) break;
      chosen.add(clip.frameIndices[i]);
    }
  }
  return Array.from(chosen);
}

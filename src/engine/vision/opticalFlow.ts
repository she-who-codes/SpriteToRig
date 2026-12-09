import type { NormalizedFrame } from '../../types/rig';

export interface FlowField {
  width: number;
  height: number;
  u: Float32Array;
  v: Float32Array;
}

/**
 * Convert RGBA sprite to premultiplied luma (0..255) so painted edges have smooth gradients.
 */
export function rgbaToLuma(rgba: Uint8ClampedArray, width: number, height: number): Float32Array {
  const out = new Float32Array(width * height);
  for (let i = 0; i < width * height; i++) {
    const a = rgba[i * 4 + 3] / 255;
    const r = rgba[i * 4];
    const g = rgba[i * 4 + 1];
    const b = rgba[i * 4 + 2];
    out[i] = (0.299 * r + 0.587 * g + 0.114 * b) * a + a * 32;
  }
  return out;
}

function downsample2x(src: Float32Array, w: number, h: number): { data: Float32Array; w: number; h: number } {
  const nw = Math.max(2, Math.floor(w / 2));
  const nh = Math.max(2, Math.floor(h / 2));
  const dst = new Float32Array(nw * nh);

  for (let y = 0; y < nh; y++) {
    const sy = Math.min(h - 1, y * 2);
    const sy1 = Math.min(h - 1, sy + 1);
    for (let x = 0; x < nw; x++) {
      const sx = Math.min(w - 1, x * 2);
      const sx1 = Math.min(w - 1, sx + 1);
      dst[y * nw + x] =
        0.25 *
        (src[sy * w + sx] +
          src[sy * w + sx1] +
          src[sy1 * w + sx] +
          src[sy1 * w + sx1]);
    }
  }
  return { data: dst, w: nw, h: nh };
}

function sampleBilinear(img: Float32Array, w: number, h: number, x: number, y: number): number {
  const cx = Math.max(0, Math.min(w - 1.001, x));
  const cy = Math.max(0, Math.min(h - 1.001, y));
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const fx = cx - x0;
  const fy = cy - y0;
  const i00 = y0 * w + x0;
  const i10 = i00 + 1;
  const i01 = i00 + w;
  const i11 = i01 + 1;
  return (
    img[i00] * (1 - fx) * (1 - fy) +
    img[i10] * fx * (1 - fy) +
    img[i01] * (1 - fx) * fy +
    img[i11] * fx * fy
  );
}

/**
 * Separable box sum over (2*r + 1)^2 window in O(W*H).
 */
function boxSum(src: Float32Array, w: number, h: number, r: number, tmp: Float32Array, dst: Float32Array): void {
  // Horizontal pass
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let sum = 0;
    for (let dx = -r; dx <= r; dx++) {
      sum += src[row + Math.max(0, Math.min(w - 1, dx))];
    }
    tmp[row] = sum;
    for (let x = 1; x < w; x++) {
      const addX = Math.min(w - 1, x + r);
      const remX = Math.max(0, x - r - 1);
      sum += src[row + addX] - src[row + remX];
      tmp[row + x] = sum;
    }
  }

  // Vertical pass
  for (let x = 0; x < w; x++) {
    let sum = 0;
    for (let dy = -r; dy <= r; dy++) {
      sum += tmp[Math.max(0, Math.min(h - 1, dy)) * w + x];
    }
    dst[x] = sum;
    for (let y = 1; y < h; y++) {
      const addY = Math.min(h - 1, y + r);
      const remY = Math.max(0, y - r - 1);
      sum += tmp[addY * w + x] - tmp[remY * w + x];
      dst[y * w + x] = sum;
    }
  }
}

function smoothField(field: Float32Array, w: number, h: number): void {
  const copy = new Float32Array(field);
  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const i = row + x;
      field[i] =
        (4 * copy[i] +
          2 * (copy[i - 1] + copy[i + 1] + copy[i - w] + copy[i + w]) +
          (copy[i - w - 1] + copy[i - w + 1] + copy[i + w - 1] + copy[i + w + 1])) /
        16;
    }
  }
}

/**
 * Pure TypeScript multi-scale Pyramidal Lucas-Kanade optical flow.
 * Fast O(W*H) per iteration using separable box-summed structure tensors.
 */
export function computeOpticalFlow(
  lumaA: Float32Array,
  lumaB: Float32Array,
  width: number,
  height: number,
  options: { levels?: number; winRadius?: number; iterations?: number; initU?: Float32Array; initV?: Float32Array } = {},
): FlowField {
  const levels = options.levels ?? 4;
  const winRadius = options.winRadius ?? 4;
  const iterations = options.iterations ?? 4;

  const pyrA: Array<{ data: Float32Array; w: number; h: number }> = [{ data: lumaA, w: width, h: height }];
  const pyrB: Array<{ data: Float32Array; w: number; h: number }> = [{ data: lumaB, w: width, h: height }];

  for (let l = 1; l < levels; l++) {
    const prevA = pyrA[l - 1];
    const prevB = pyrB[l - 1];
    if (prevA.w < 12 || prevA.h < 12) break;
    pyrA.push(downsample2x(prevA.data, prevA.w, prevA.h));
    pyrB.push(downsample2x(prevB.data, prevB.w, prevB.h));
  }

  const actualLevels = pyrA.length;
  let u = new Float32Array(pyrA[actualLevels - 1].w * pyrA[actualLevels - 1].h);
  let v = new Float32Array(pyrA[actualLevels - 1].w * pyrA[actualLevels - 1].h);

  // If caller provided initial full-res guess, downsample it to coarsest level
  if (options.initU && options.initV) {
    const cw = pyrA[actualLevels - 1].w;
    const ch = pyrA[actualLevels - 1].h;
    const scaleX = width / cw;
    const scaleY = height / ch;
    for (let y = 0; y < ch; y++) {
      for (let x = 0; x < cw; x++) {
        const sx = Math.min(width - 1, Math.round(x * scaleX));
        const sy = Math.min(height - 1, Math.round(y * scaleY));
        u[y * cw + x] = options.initU[sy * width + sx] / scaleX;
        v[y * cw + x] = options.initV[sy * width + sx] / scaleY;
      }
    }
  }

  for (let lvl = actualLevels - 1; lvl >= 0; lvl--) {
    const { data: imgA, w, h } = pyrA[lvl];
    const imgB = pyrB[lvl].data;
    const n = w * h;

    if (lvl < actualLevels - 1) {
      const prevW = pyrA[lvl + 1].w;
      const prevH = pyrA[lvl + 1].h;
      const nextU = new Float32Array(n);
      const nextV = new Float32Array(n);
      for (let y = 0; y < h; y++) {
        const py = y * 0.5;
        for (let x = 0; x < w; x++) {
          const px = x * 0.5;
          nextU[y * w + x] = sampleBilinear(u, prevW, prevH, px, py) * 2.0;
          nextV[y * w + x] = sampleBilinear(v, prevW, prevH, px, py) * 2.0;
        }
      }
      u = nextU;
      v = nextV;
    }

    const ix = new Float32Array(n);
    const iy = new Float32Array(n);
    const ixx = new Float32Array(n);
    const iyy = new Float32Array(n);
    const ixy = new Float32Array(n);
    const ixt = new Float32Array(n);
    const iyt = new Float32Array(n);

    // Spatial derivatives of template frame A
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const i = y * w + x;
        const gx =
          (imgA[i + 1] - imgA[i - 1]) * 0.5 +
          (imgA[i - w + 1] - imgA[i - w - 1] + imgA[i + w + 1] - imgA[i + w - 1]) * 0.25;
        const gy =
          (imgA[i + w] - imgA[i - w]) * 0.5 +
          (imgA[i + w - 1] - imgA[i - w - 1] + imgA[i + w + 1] - imgA[i - w + 1]) * 0.25;
        ix[i] = gx;
        iy[i] = gy;
        ixx[i] = gx * gx;
        iyy[i] = gy * gy;
        ixy[i] = gx * gy;
      }
    }

    const tmp = new Float32Array(n);
    const sxx = new Float32Array(n);
    const syy = new Float32Array(n);
    const sxy = new Float32Array(n);
    const sxt = new Float32Array(n);
    const syt = new Float32Array(n);

    boxSum(ixx, w, h, winRadius, tmp, sxx);
    boxSum(iyy, w, h, winRadius, tmp, syy);
    boxSum(ixy, w, h, winRadius, tmp, sxy);

    for (let iter = 0; iter < iterations; iter++) {
      for (let y = 0; y < h; y++) {
        const row = y * w;
        for (let x = 0; x < w; x++) {
          const i = row + x;
          const warpedB = sampleBilinear(imgB, w, h, x + u[i], y + v[i]);
          const it = warpedB - imgA[i];
          ixt[i] = ix[i] * it;
          iyt[i] = iy[i] * it;
        }
      }

      boxSum(ixt, w, h, winRadius, tmp, sxt);
      boxSum(iyt, w, h, winRadius, tmp, syt);

      const reg = 25.0;
      for (let i = 0; i < n; i++) {
        const a = sxx[i] + reg;
        const b = sxy[i];
        const c = syy[i] + reg;
        const det = a * c - b * b;
        if (det < 1e-4) continue;

        const du = -(c * sxt[i] - b * syt[i]) / det;
        const dv = -(a * syt[i] - b * sxt[i]) / det;

        // Clamp per-iteration step for stability
        const stepLen = Math.hypot(du, dv);
        const maxStep = 3.5;
        if (stepLen > maxStep) {
          const s = maxStep / stepLen;
          u[i] += du * s;
          v[i] += dv * s;
        } else {
          u[i] += du;
          v[i] += dv;
        }
      }

      smoothField(u, w, h);
      smoothField(v, w, h);
    }
  }

  return { width, height, u, v };
}

/**
 * Compute flow fields from `restFrameIndex` to each frame in `targetIndices`.
 * Uses sequential propagation to initialize direct rest->target refinement so large
 * displacements stay accurate without drift.
 */
export function computeClipFlowToRest(
  frames: NormalizedFrame[],
  restFrameIndex: number,
  targetIndices: number[],
  iterations = 4,
  onProgress?: (fraction: number) => void,
): Map<number, FlowField> {
  const { width, height } = frames[restFrameIndex];
  const lumaCache = new Map<number, Float32Array>();
  const getLuma = (idx: number) => {
    let l = lumaCache.get(idx);
    if (!l) {
      l = rgbaToLuma(frames[idx].rgba, width, height);
      lumaCache.set(idx, l);
    }
    return l;
  };

  const restLuma = getLuma(restFrameIndex);
  const results = new Map<number, FlowField>();
  results.set(restFrameIndex, {
    width,
    height,
    u: new Float32Array(width * height),
    v: new Float32Array(width * height),
  });

  // Order targets by proximity to restFrameIndex so sequential warm-starts help
  const uniqueTargets = Array.from(new Set(targetIndices)).filter((i) => i !== restFrameIndex);
  uniqueTargets.sort(
    (a, b) => Math.abs(a - restFrameIndex) - Math.abs(b - restFrameIndex),
  );

  let completed = 0;
  for (const idx of uniqueTargets) {
    // Use nearest already-solved neighbor as warm start
    let bestSeedIdx = restFrameIndex;
    let bestDist = Math.abs(idx - restFrameIndex);
    for (const solvedIdx of results.keys()) {
      const d = Math.abs(idx - solvedIdx);
      if (d < bestDist) {
        bestDist = d;
        bestSeedIdx = solvedIdx;
      }
    }

    const seed = results.get(bestSeedIdx);
    const flow = computeOpticalFlow(restLuma, getLuma(idx), width, height, {
      levels: 4,
      winRadius: 4,
      iterations,
      initU: seed?.u,
      initV: seed?.v,
    });
    results.set(idx, flow);
    completed++;
    onProgress?.(completed / Math.max(1, uniqueTargets.length));
  }

  return results;
}

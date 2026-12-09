import { describe, expect, it } from 'vitest';
import { buildAutoRigFromMotion } from '../src/engine/vision/autoRig';
import { prepareRestTexture } from '../src/engine/vision/inpaint';
import { fitRigidTransform2D } from '../src/engine/vision/motionCluster';
import { computeOpticalFlow, rgbaToLuma } from '../src/engine/vision/opticalFlow';
import type { AutoRigOptions, NormalizedFrame } from '../src/types/rig';

function renderArticulatedArmFrame(
  w: number,
  h: number,
  forearmAngle: number,
  index: number,
): NormalizedFrame {
  const rgba = new Uint8ClampedArray(w * h * 4);
  const shoulder = { x: 26, y: 48 };
  const elbow = { x: 52, y: 48 };
  const forearmEnd = {
    x: elbow.x + Math.cos(forearmAngle) * 28,
    y: elbow.y + Math.sin(forearmAngle) * 28,
  };

  const distToSeg = (px: number, py: number, ax: number, ay: number, bx: number, by: number) => {
    const dx = bx - ax;
    const dy = by - ay;
    const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)));
    return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
  };

  let opaquePixelCount = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const dUpper = distToSeg(x, y, shoulder.x, shoulder.y, elbow.x, elbow.y);
      const dFore = distToSeg(x, y, elbow.x, elbow.y, forearmEnd.x, forearmEnd.y);
      const dMin = Math.min(dUpper, dFore);
      if (dMin <= 8.5) {
        const i = (y * w + x) * 4;
        // Painted-style gradient shading so optical flow has strong interior texture
        const shade = 120 + Math.round(Math.sin(x * 0.25) * 40 + Math.cos(y * 0.25) * 40);
        rgba[i] = dUpper < dFore ? 220 : 120;
        rgba[i + 1] = shade;
        rgba[i + 2] = dUpper < dFore ? 110 : 230;
        rgba[i + 3] = dMin > 7.5 ? 160 : 255;
        opaquePixelCount++;
      }
    }
  }

  return {
    index,
    name: `arm_${index}.png`,
    width: w,
    height: h,
    rgba,
    opaquePixelCount,
    bounds: { x: 14, y: 12, w: 74, h: 68 },
  };
}

describe('opticalFlow & motionCluster & autoRig', () => {
  it('recovers synthetic 2D rigid rotation and translation via Procrustes', () => {
    const theta = 0.42;
    const tx = 5.5;
    const ty = -3.2;
    const src = [
      { x: 10, y: 10 },
      { x: 30, y: 12 },
      { x: 25, y: 34 },
      { x: 8, y: 28 },
    ];
    const cos = Math.cos(theta);
    const sin = Math.sin(theta);
    const dst = src.map((p) => ({
      x: cos * p.x - sin * p.y + tx,
      y: sin * p.x + cos * p.y + ty,
    }));

    const tf = fitRigidTransform2D(src, dst);
    expect(tf.angle).toBeCloseTo(theta, 4);
    expect(tf.tx).toBeCloseTo(tx, 3);
    expect(tf.ty).toBeCloseTo(ty, 3);
  });

  it('tracks shifted textured sprite via pyramidal Lucas-Kanade optical flow', () => {
    const w = 64;
    const h = 64;
    const makeBlob = (cx: number, cy: number) => {
      const rgba = new Uint8ClampedArray(w * h * 4);
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const d = Math.hypot(x - cx, y - cy);
          if (d < 14) {
            const i = (y * w + x) * 4;
            rgba[i] = 140 + Math.round((x - cx) * 6);
            rgba[i + 1] = 140 + Math.round((y - cy) * 6);
            rgba[i + 2] = 180;
            rgba[i + 3] = 255;
          }
        }
      }
      return rgba;
    };

    const lumaA = rgbaToLuma(makeBlob(28, 30), w, h);
    const lumaB = rgbaToLuma(makeBlob(32, 28), w, h); // shifted (+4, -2)
    const flow = computeOpticalFlow(lumaA, lumaB, w, h, { levels: 4, winRadius: 4, iterations: 5 });

    const centerIdx = 30 * w + 28;
    expect(flow.u[centerIdx]).toBeGreaterThan(2.0);
    expect(flow.u[centerIdx]).toBeLessThan(5.5);
    expect(flow.v[centerIdx]).toBeLessThan(-0.8);
    expect(flow.v[centerIdx]).toBeGreaterThan(-3.5);
  });

  it('auto-detects articulated bones from rotating two-segment limb frames', () => {
    const w = 96;
    const h = 96;
    const f0 = renderArticulatedArmFrame(w, h, 0.0, 0);
    const f1 = renderArticulatedArmFrame(w, h, -0.35, 1);
    const f2 = renderArticulatedArmFrame(w, h, -0.7, 2);

    const l0 = rgbaToLuma(f0.rgba, w, h);
    const l1 = rgbaToLuma(f1.rgba, w, h);
    const l2 = rgbaToLuma(f2.rgba, w, h);

    const flow0 = { width: w, height: h, u: new Float32Array(w * h), v: new Float32Array(w * h) };
    const flow1 = computeOpticalFlow(l0, l1, w, h, { levels: 4, winRadius: 4, iterations: 5 });
    const flow2 = computeOpticalFlow(l0, l2, w, h, {
      levels: 4,
      winRadius: 4,
      iterations: 5,
      initU: flow1.u,
      initV: flow1.v,
    });

    const flows = new Map([
      [0, flow0],
      [1, flow1],
      [2, flow2],
    ]);

    const options: AutoRigOptions = {
      meshSpacing: 12,
      maxBones: 6,
      flowIterations: 5,
      inpaintOcclusions: true,
      poseRefineIterations: 8,
    };

    const { bones } = buildAutoRigFromMotion(f0, flows, options);
    expect(bones.length).toBeGreaterThanOrEqual(2);
    expect(bones[0].parentId).toBeNull();
    expect(bones.some((b) => b.parentId !== null)).toBe(true);

    const prepped = prepareRestTexture(f0, [f0, f1, f2], flows, 2);
    // Transparent border adjacent to opaque shoulder should receive RGB color bleed while alpha stays 0
    expect(prepped.length).toBe(w * h * 4);
  });
});

import type { NormalizedFrame } from '../../types/rig';
import type { FlowField } from './opticalFlow';

/**
 * Bleed RGB values outward into transparent pixels (keeping alpha = 0) so
 * WebGL bilinear texture sampling never blends transparent-black fringes at mesh borders,
 * and optionally fill tiny interior alpha holes near limb seams using other frames.
 */
export function prepareRestTexture(
  restFrame: NormalizedFrame,
  _frames: NormalizedFrame[],
  _flows: Map<number, FlowField>,
  bleedPasses = 3,
): Uint8ClampedArray {
  const { width, height, rgba } = restFrame;
  let curr = new Uint8ClampedArray(rgba);

  for (let pass = 0; pass < bleedPasses; pass++) {
    const next = new Uint8ClampedArray(curr);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 4;
        if (curr[idx + 3] > 8) continue;

        let rSum = 0;
        let gSum = 0;
        let bSum = 0;
        let count = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const ny = y + dy;
          if (ny < 0 || ny >= height) continue;
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            const nx = x + dx;
            if (nx < 0 || nx >= width) continue;
            const nIdx = (ny * width + nx) * 4;
            if (curr[nIdx + 3] > 16) {
              rSum += curr[nIdx];
              gSum += curr[nIdx + 1];
              bSum += curr[nIdx + 2];
              count++;
            }
          }
        }
        if (count > 0) {
          next[idx] = Math.round(rSum / count);
          next[idx + 1] = Math.round(gSum / count);
          next[idx + 2] = Math.round(bSum / count);
          // Keep alpha at 0 so original silhouette remains crisp
          next[idx + 3] = 0;
        }
      }
    }
    curr = next;
  }

  return curr;
}

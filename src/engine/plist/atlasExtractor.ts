import type { NormalizedFrame, ParsedPlist, PlistFrame, Rect2D } from '../../types/rig';

function computeOpaqueBounds(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  alphaThreshold = 8,
): { opaquePixelCount: number; bounds: Rect2D } {
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  let opaquePixelCount = 0;

  for (let y = 0; y < height; y++) {
    const rowOffset = y * width * 4;
    for (let x = 0; x < width; x++) {
      const a = rgba[rowOffset + x * 4 + 3];
      if (a > alphaThreshold) {
        opaquePixelCount++;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (opaquePixelCount === 0) {
    return { opaquePixelCount: 0, bounds: { x: 0, y: 0, w: 0, h: 0 } };
  }

  return {
    opaquePixelCount,
    bounds: {
      x: minX,
      y: minY,
      w: maxX - minX + 1,
      h: maxY - minY + 1,
    },
  };
}

/**
 * Pure RGBA buffer frame extractor. Works in browser, Web Workers, and Node/Vitest.
 * Un-rotates TexturePacker/Cocos2d 90°-CW rotated entries and aligns all frames
 * into a uniform canvas of size (maxWidth x maxHeight).
 */
export function extractFramesFromAtlasRgba(
  atlasRgba: Uint8ClampedArray,
  atlasWidth: number,
  atlasHeight: number,
  plist: ParsedPlist,
): { frames: NormalizedFrame[]; width: number; height: number } {
  const entries: [string, PlistFrame][] = Object.entries(plist.frames).sort(([a], [b]) =>
    a.localeCompare(b, undefined, { numeric: true, sensitivity: 'base' }),
  );

  let targetW = 0;
  let targetH = 0;
  for (const [, f] of entries) {
    targetW = Math.max(targetW, f.sourceSize.w, f.frame.w);
    targetH = Math.max(targetH, f.sourceSize.h, f.frame.h);
  }
  targetW = Math.max(1, Math.ceil(targetW));
  targetH = Math.max(1, Math.ceil(targetH));

  const frames: NormalizedFrame[] = entries.map(([name, info], index) => {
    const out = new Uint8ClampedArray(targetW * targetH * 4);
    const padX = Math.floor((targetW - info.sourceSize.w) / 2);
    const padY = Math.floor((targetH - info.sourceSize.h) / 2);

    const srcX = Math.round(info.frame.x);
    const srcY = Math.round(info.frame.y);
    const unrotW = Math.round(info.frame.w);
    const unrotH = Math.round(info.frame.h);
    const destX0 = padX + Math.round(info.sourceColorRect.x);
    const destY0 = padY + Math.round(info.sourceColorRect.y);

    if (!info.rotated) {
      for (let py = 0; py < unrotH; py++) {
        const ay = srcY + py;
        const dy = destY0 + py;
        if (ay < 0 || ay >= atlasHeight || dy < 0 || dy >= targetH) continue;
        for (let px = 0; px < unrotW; px++) {
          const ax = srcX + px;
          const dx = destX0 + px;
          if (ax < 0 || ax >= atlasWidth || dx < 0 || dx >= targetW) continue;
          const sIdx = (ay * atlasWidth + ax) * 4;
          const dIdx = (dy * targetW + dx) * 4;
          out[dIdx] = atlasRgba[sIdx];
          out[dIdx + 1] = atlasRgba[sIdx + 1];
          out[dIdx + 2] = atlasRgba[sIdx + 2];
          out[dIdx + 3] = atlasRgba[sIdx + 3];
        }
      }
    } else {
      // Cocos2d/TexturePacker stores rotated frames rotated 90° clockwise in the atlas,
      // occupying (unrotH wide x unrotW tall). Un-rotate 90° CCW back into (unrotW x unrotH):
      // Upright (px, py) comes from atlas (srcX + unrotH - 1 - py, srcY + px).
      for (let py = 0; py < unrotH; py++) {
        const dy = destY0 + py;
        if (dy < 0 || dy >= targetH) continue;
        const ax = srcX + (unrotH - 1 - py);
        if (ax < 0 || ax >= atlasWidth) continue;
        for (let px = 0; px < unrotW; px++) {
          const dx = destX0 + px;
          const ay = srcY + px;
          if (dx < 0 || dx >= targetW || ay < 0 || ay >= atlasHeight) continue;
          const sIdx = (ay * atlasWidth + ax) * 4;
          const dIdx = (dy * targetW + dx) * 4;
          out[dIdx] = atlasRgba[sIdx];
          out[dIdx + 1] = atlasRgba[sIdx + 1];
          out[dIdx + 2] = atlasRgba[sIdx + 2];
          out[dIdx + 3] = atlasRgba[sIdx + 3];
        }
      }
    }

    const { opaquePixelCount, bounds } = computeOpaqueBounds(out, targetW, targetH);
    return {
      index,
      name,
      width: targetW,
      height: targetH,
      rgba: out,
      opaquePixelCount,
      bounds,
    };
  });

  return { frames, width: targetW, height: targetH };
}

/**
 * Browser helper: decode an uploaded PNG/WebP File or Blob into RGBA pixels.
 */
export async function decodeImageFileToRgba(
  file: Blob,
): Promise<{ rgba: Uint8ClampedArray; width: number; height: number }> {
  const bitmap = await createImageBitmap(file);
  try {
    const canvas = document.createElement('canvas');
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Unable to acquire 2D canvas context.');
    ctx.drawImage(bitmap, 0, 0);
    const imgData = ctx.getImageData(0, 0, bitmap.width, bitmap.height);
    return {
      rgba: new Uint8ClampedArray(imgData.data),
      width: bitmap.width,
      height: bitmap.height,
    };
  } finally {
    bitmap.close();
  }
}

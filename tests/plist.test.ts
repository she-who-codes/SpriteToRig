import { describe, expect, it } from 'vitest';
import { extractFramesFromAtlasRgba } from '../src/engine/plist/atlasExtractor';
import { groupFramesIntoClips, parsePlist } from '../src/engine/plist/parsePlist';

const SAMPLE_PLIST_FMT2 = `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>frames</key>
  <dict>
    <key>hero_walk_02.png</key>
    <dict>
      <key>frame</key><string>{{4,0},{4,2}}</string>
      <key>offset</key><string>{0,0}</string>
      <key>rotated</key><true/>
      <key>sourceColorRect</key><string>{{2,3},{4,2}}</string>
      <key>sourceSize</key><string>{8,8}</string>
    </dict>
    <key>hero_walk_01.png</key>
    <dict>
      <key>frame</key><string>{{0,0},{4,2}}</string>
      <key>offset</key><string>{0,0}</string>
      <key>rotated</key><false/>
      <key>sourceColorRect</key><string>{{2,3},{4,2}}</string>
      <key>sourceSize</key><string>{8,8}</string>
    </dict>
    <key>hero_idle_01.png</key>
    <dict>
      <key>frame</key><string>{{0,4},{4,2}}</string>
      <key>offset</key><string>{0,0}</string>
      <key>rotated</key><false/>
      <key>sourceColorRect</key><string>{{2,3},{4,2}}</string>
      <key>sourceSize</key><string>{8,8}</string>
    </dict>
  </dict>
  <key>metadata</key>
  <dict>
    <key>format</key><integer>2</integer>
    <key>realTextureFileName</key><string>hero.png</string>
    <key>size</key><string>{8,8}</string>
  </dict>
</dict>
</plist>`;

describe('parsePlist & groupFramesIntoClips', () => {
  it('parses Cocos2d format 2 XML plist frames and metadata', () => {
    const parsed = parsePlist(SAMPLE_PLIST_FMT2);
    expect(parsed.format).toBe(2);
    expect(parsed.textureFileName).toBe('hero.png');
    expect(parsed.size).toEqual({ w: 8, h: 8 });
    expect(Object.keys(parsed.frames)).toHaveLength(3);

    const f2 = parsed.frames['hero_walk_02.png'];
    expect(f2.rotated).toBe(true);
    expect(f2.frame).toEqual({ x: 4, y: 0, w: 4, h: 2 });
    expect(f2.sourceColorRect).toEqual({ x: 2, y: 3, w: 4, h: 2 });
    expect(f2.sourceSize).toEqual({ w: 8, h: 8 });
  });

  it('groups frames by animation name and sorts numerically', () => {
    const clips = groupFramesIntoClips(
      ['hero_walk_10.png', 'hero_walk_02.png', 'hero_idle_01.png', 'hero_walk_01.png'],
      15,
    );
    expect(clips).toHaveLength(2);
    const walk = clips.find((c) => c.name === 'hero_walk');
    const idle = clips.find((c) => c.name === 'hero_idle');
    expect(walk?.fps).toBe(15);
    expect(walk?.frameIndices).toEqual([3, 1, 0]);
    expect(idle?.frameIndices).toEqual([2]);
  });

  it('parses TexturePacker format 3 plist frames', () => {
    const fmt3 = `<?xml version="1.0" encoding="UTF-8"?>
    <plist version="1.0"><dict>
      <key>frames</key><dict>
        <key>run_0.png</key><dict>
          <key>spriteOffset</key><string>{1,-2}</string>
          <key>spriteSize</key><string>{10,12}</string>
          <key>spriteSourceSize</key><string>{16,16}</string>
          <key>textureRect</key><string>{{0,0},{10,12}}</string>
          <key>textureRotated</key><true/>
        </dict>
      </dict>
      <key>metadata</key><dict>
        <key>format</key><integer>3</integer>
        <key>textureFileName</key><string>run.png</string>
        <key>size</key><string>{32,32}</string>
      </dict>
    </dict></plist>`;

    const parsed = parsePlist(fmt3);
    expect(parsed.format).toBe(3);
    expect(parsed.frames['run_0.png'].rotated).toBe(true);
    expect(parsed.frames['run_0.png'].sourceSize).toEqual({ w: 16, h: 16 });
  });
});

describe('extractFramesFromAtlasRgba', () => {
  it('extracts unrotated and 90-deg CW rotated sprites into aligned canvases', () => {
    const parsed = parsePlist(SAMPLE_PLIST_FMT2);
    const atlasW = 8;
    const atlasH = 8;
    const atlas = new Uint8ClampedArray(atlasW * atlasH * 4);

    // Paint hero_walk_01 (unrotated 4x2 at (0,0)): distinct color per pixel (px, py)
    for (let py = 0; py < 2; py++) {
      for (let px = 0; px < 4; px++) {
        const idx = (py * atlasW + px) * 4;
        atlas[idx] = (px + 1) * 40;
        atlas[idx + 1] = (py + 1) * 80;
        atlas[idx + 2] = 200;
        atlas[idx + 3] = 255;
      }
    }

    // Paint hero_walk_02 (rotated 90° CW at (4,0), occupying 2 wide x 4 tall in atlas)
    // Upright (px, py) -> atlas (4 + (2 - 1 - py), 0 + px)
    for (let py = 0; py < 2; py++) {
      for (let px = 0; px < 4; px++) {
        const ax = 4 + (1 - py);
        const ay = 0 + px;
        const idx = (ay * atlasW + ax) * 4;
        atlas[idx] = (px + 1) * 50;
        atlas[idx + 1] = (py + 1) * 90;
        atlas[idx + 2] = 150;
        atlas[idx + 3] = 255;
      }
    }

    const { frames, width, height } = extractFramesFromAtlasRgba(atlas, atlasW, atlasH, parsed);
    expect(width).toBe(8);
    expect(height).toBe(8);
    expect(frames).toHaveLength(3);

    const walk1 = frames.find((f) => f.name === 'hero_walk_01.png')!;
    const walk2 = frames.find((f) => f.name === 'hero_walk_02.png')!;

    expect(walk1.opaquePixelCount).toBe(8);
    expect(walk2.opaquePixelCount).toBe(8);

    // Check pixel (px=3, py=1) placed at sourceColorRect (2+3, 3+1) = (5, 4)
    const p1 = (4 * 8 + 5) * 4;
    expect(walk1.rgba[p1]).toBe(160);
    expect(walk1.rgba[p1 + 1]).toBe(160);

    const p2 = (4 * 8 + 5) * 4;
    expect(walk2.rgba[p2]).toBe(200);
    expect(walk2.rgba[p2 + 1]).toBe(180);
  });
});

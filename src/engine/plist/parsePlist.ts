import type {
  AnimationClip,
  ParsedPlist,
  PlistFrame,
  Point2D,
  Rect2D,
  Size2D,
} from '../../types/rig';

type PlistValue =
  | string
  | number
  | boolean
  | null
  | PlistValue[]
  | { [key: string]: PlistValue };

/**
 * Parse `{x, y}` or `{{x, y}, {w, h}}` strings found in Cocos2d/TexturePacker plists.
 */
function extractNumbers(raw: string): number[] {
  const matches = raw.match(/-?\d+(?:\.\d+)?(?:e[+-]?\d+)?/gi);
  if (!matches) return [];
  return matches.map(Number);
}

function parsePoint(val: PlistValue | undefined, fallback: Point2D = { x: 0, y: 0 }): Point2D {
  if (typeof val === 'string') {
    const nums = extractNumbers(val);
    if (nums.length >= 2) return { x: nums[0], y: nums[1] };
  }
  return fallback;
}

function parseSize(val: PlistValue | undefined, fallback: Size2D = { w: 0, h: 0 }): Size2D {
  if (typeof val === 'string') {
    const nums = extractNumbers(val);
    if (nums.length >= 2) return { w: nums[0], h: nums[1] };
  }
  return fallback;
}

function parseRect(val: PlistValue | undefined, fallback: Rect2D = { x: 0, y: 0, w: 0, h: 0 }): Rect2D {
  if (typeof val === 'string') {
    const nums = extractNumbers(val);
    if (nums.length >= 4) {
      return { x: nums[0], y: nums[1], w: nums[2], h: nums[3] };
    }
  }
  return fallback;
}

function parseXmlNode(node: Element): PlistValue {
  const tag = node.tagName.toLowerCase();
  switch (tag) {
    case 'dict': {
      const obj: Record<string, PlistValue> = {};
      const children = Array.from(node.children);
      for (let i = 0; i < children.length; i += 2) {
        const keyEl = children[i];
        const valEl = children[i + 1];
        if (!keyEl || !valEl || keyEl.tagName.toLowerCase() !== 'key') continue;
        const key = keyEl.textContent?.trim() ?? '';
        obj[key] = parseXmlNode(valEl);
      }
      return obj;
    }
    case 'array':
      return Array.from(node.children).map(parseXmlNode);
    case 'string':
    case 'date':
    case 'data':
      return node.textContent ?? '';
    case 'integer':
      return Number.parseInt(node.textContent ?? '0', 10);
    case 'real':
      return Number.parseFloat(node.textContent ?? '0');
    case 'true':
      return true;
    case 'false':
      return false;
    default:
      return node.textContent ?? null;
  }
}

function parseXmlPlist(xmlText: string): Record<string, PlistValue> {
  const parser = new DOMParser();
  const doc = parser.parseFromString(xmlText, 'text/xml');
  const parseError = doc.querySelector('parsererror');
  if (parseError) {
    throw new Error(`Invalid XML plist: ${parseError.textContent ?? 'parse error'}`);
  }
  const plistEl = doc.documentElement;
  const rootDict = Array.from(plistEl.children).find(
    (el) => el.tagName.toLowerCase() === 'dict',
  );
  if (!rootDict) {
    throw new Error('Plist root <dict> element not found.');
  }
  const parsed = parseXmlNode(rootDict);
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('Plist root did not parse into a dictionary.');
  }
  return parsed;
}

function readUIntBE(view: DataView, offset: number, byteSize: number): number {
  let result = 0;
  for (let i = 0; i < byteSize; i++) {
    result = result * 256 + view.getUint8(offset + i);
  }
  return result;
}

/**
 * Pure TypeScript binary plist (`bplist00`) parser for legacy Apple/Cocos2d binary plists.
 */
function parseBinaryPlist(buffer: ArrayBuffer): Record<string, PlistValue> {
  const view = new DataView(buffer);
  const bytes = new Uint8Array(buffer);
  if (bytes.length < 40) {
    throw new Error('Binary plist is too small.');
  }
  const header = String.fromCharCode(...bytes.slice(0, 6));
  if (header !== 'bplist') {
    throw new Error('Not a valid binary plist.');
  }

  const trailerOffset = bytes.length - 32;
  const offsetIntSize = view.getUint8(trailerOffset + 6);
  const objectRefSize = view.getUint8(trailerOffset + 7);
  const numObjects = readUIntBE(view, trailerOffset + 8, 8);
  const topObject = readUIntBE(view, trailerOffset + 16, 8);
  const offsetTableOffset = readUIntBE(view, trailerOffset + 24, 8);

  const offsets: number[] = new Array(numObjects);
  for (let i = 0; i < numObjects; i++) {
    offsets[i] = readUIntBE(view, offsetTableOffset + i * offsetIntSize, offsetIntSize);
  }

  function readLengthAndCursor(cursor: number, objInfo: number): [number, number] {
    if (objInfo !== 0x0f) return [objInfo, cursor];
    const intMarker = view.getUint8(cursor);
    const lenBytes = 1 << (intMarker & 0x0f);
    const len = readUIntBE(view, cursor + 1, lenBytes);
    return [len, cursor + 1 + lenBytes];
  }

  function parseObject(index: number): PlistValue {
    const start = offsets[index];
    const marker = view.getUint8(start);
    const objType = (marker & 0xf0) >> 4;
    const objInfo = marker & 0x0f;

    switch (objType) {
      case 0x0:
        if (objInfo === 0x08) return false;
        if (objInfo === 0x09) return true;
        return null;
      case 0x1: {
        const byteCount = 1 << objInfo;
        if (byteCount === 1) return view.getUint8(start + 1);
        if (byteCount === 2) return view.getUint16(start + 1, false);
        if (byteCount === 4) return view.getInt32(start + 1, false);
        return readUIntBE(view, start + 1, byteCount);
      }
      case 0x2: {
        const byteCount = 1 << objInfo;
        if (byteCount === 4) return view.getFloat32(start + 1, false);
        if (byteCount === 8) return view.getFloat64(start + 1, false);
        return 0;
      }
      case 0x5: {
        const [len, cursor] = readLengthAndCursor(start + 1, objInfo);
        return new TextDecoder('ascii').decode(bytes.slice(cursor, cursor + len));
      }
      case 0x6: {
        const [len, cursor] = readLengthAndCursor(start + 1, objInfo);
        const u16 = new Uint16Array(len);
        for (let i = 0; i < len; i++) {
          u16[i] = view.getUint16(cursor + i * 2, false);
        }
        return String.fromCharCode(...u16);
      }
      case 0xa: {
        const [len, cursor] = readLengthAndCursor(start + 1, objInfo);
        const arr: PlistValue[] = [];
        for (let i = 0; i < len; i++) {
          const ref = readUIntBE(view, cursor + i * objectRefSize, objectRefSize);
          arr.push(parseObject(ref));
        }
        return arr;
      }
      case 0xd: {
        const [len, cursor] = readLengthAndCursor(start + 1, objInfo);
        const dict: Record<string, PlistValue> = {};
        for (let i = 0; i < len; i++) {
          const keyRef = readUIntBE(view, cursor + i * objectRefSize, objectRefSize);
          const valRef = readUIntBE(
            view,
            cursor + (len + i) * objectRefSize,
            objectRefSize,
          );
          const key = String(parseObject(keyRef));
          dict[key] = parseObject(valRef);
        }
        return dict;
      }
      default:
        return null;
    }
  }

  const root = parseObject(topObject);
  if (!root || typeof root !== 'object' || Array.isArray(root)) {
    throw new Error('Binary plist root is not a dictionary.');
  }
  return root;
}

function asDict(val: PlistValue | undefined): Record<string, PlistValue> | null {
  if (val && typeof val === 'object' && !Array.isArray(val)) return val;
  return null;
}

function asNum(val: PlistValue | undefined, fallback = 0): number {
  return typeof val === 'number' && Number.isFinite(val) ? val : fallback;
}

function asBool(val: PlistValue | undefined, fallback = false): boolean {
  return typeof val === 'boolean' ? val : fallback;
}

function normalizePlistFrame(name: string, raw: Record<string, PlistValue>, format: number): PlistFrame {
  // Format 3 (TexturePacker Cocos2d-x 3.x)
  if (format === 3 || 'textureRect' in raw) {
    const textureRect = parseRect(raw.textureRect);
    const spriteSize = parseSize(raw.spriteSize, { w: textureRect.w, h: textureRect.h });
    const spriteSourceSize = parseSize(raw.spriteSourceSize, spriteSize);
    const spriteOffset = parsePoint(raw.spriteOffset);
    const rotated = asBool(raw.textureRotated, false);
    const destX = Math.round((spriteSourceSize.w - spriteSize.w) / 2 + spriteOffset.x);
    const destY = Math.round((spriteSourceSize.h - spriteSize.h) / 2 - spriteOffset.y);
    return {
      name,
      frame: { x: textureRect.x, y: textureRect.y, w: spriteSize.w, h: spriteSize.h },
      offset: spriteOffset,
      rotated,
      sourceColorRect: { x: destX, y: destY, w: spriteSize.w, h: spriteSize.h },
      sourceSize: spriteSourceSize,
    };
  }

  // Format 0 (legacy Cocos2d)
  if (format === 0 || ('width' in raw && 'height' in raw && !('frame' in raw))) {
    const x = asNum(raw.x);
    const y = asNum(raw.y);
    const w = asNum(raw.width);
    const h = asNum(raw.height);
    const ox = asNum(raw.offsetX);
    const oy = asNum(raw.offsetY);
    const ow = asNum(raw.originalWidth, w);
    const oh = asNum(raw.originalHeight, h);
    const destX = Math.round((ow - w) / 2 + ox);
    const destY = Math.round((oh - h) / 2 - oy);
    return {
      name,
      frame: { x, y, w, h },
      offset: { x: ox, y: oy },
      rotated: false,
      sourceColorRect: { x: destX, y: destY, w, h },
      sourceSize: { w: ow, h: oh },
    };
  }

  // Format 1 & 2 (most common Cocos2d / TexturePacker)
  const frame = parseRect(raw.frame);
  const rotated = asBool(raw.rotated, false);
  const offset = parsePoint(raw.offset);
  const sourceSize = parseSize(raw.sourceSize, { w: frame.w, h: frame.h });
  const fallbackColorRect: Rect2D = {
    x: Math.round((sourceSize.w - frame.w) / 2 + offset.x),
    y: Math.round((sourceSize.h - frame.h) / 2 - offset.y),
    w: frame.w,
    h: frame.h,
  };
  const sourceColorRect = parseRect(raw.sourceColorRect, fallbackColorRect);

  return {
    name,
    frame,
    offset,
    rotated,
    sourceColorRect,
    sourceSize,
  };
}

/**
 * Parse a Cocos2d / TexturePacker sprite sheet plist (XML or binary `bplist00`).
 */
export function parsePlist(input: string | ArrayBuffer): ParsedPlist {
  let root: Record<string, PlistValue>;
  if (typeof input === 'string') {
    root = parseXmlPlist(input);
  } else {
    const bytes = new Uint8Array(input);
    const magic = String.fromCharCode(...bytes.slice(0, 6));
    if (magic === 'bplist') {
      root = parseBinaryPlist(input);
    } else {
      root = parseXmlPlist(new TextDecoder('utf-8').decode(bytes));
    }
  }

  const metadata = asDict(root.metadata) ?? {};
  const format = asNum(metadata.format, 2);
  const textureFileName =
    (typeof metadata.realTextureFileName === 'string' && metadata.realTextureFileName) ||
    (typeof metadata.textureFileName === 'string' && metadata.textureFileName) ||
    'sheet.png';
  const size = parseSize(metadata.size);

  const rawFrames = asDict(root.frames);
  if (!rawFrames) {
    throw new Error('Plist does not contain a "frames" dictionary.');
  }

  const frames: Record<string, PlistFrame> = {};
  for (const [name, rawVal] of Object.entries(rawFrames)) {
    const dict = asDict(rawVal);
    if (!dict) continue;
    frames[name] = normalizePlistFrame(name, dict, format);
  }

  if (Object.keys(frames).length === 0) {
    throw new Error('No sprite frames were found inside the plist.');
  }

  return { format, textureFileName, size, frames };
}

/**
 * Group ordered frame names into animation clips by stripping trailing frame indices.
 */
export function groupFramesIntoClips(
  frameNames: string[],
  defaultFps = 12,
): AnimationClip[] {
  interface TempEntry {
    index: number;
    frameNum: number;
    name: string;
  }

  const groups = new Map<string, TempEntry[]>();

  frameNames.forEach((name, idx) => {
    // Strip extension and trailing separators + digits (e.g. hero_walk_0012.png -> hero_walk)
    const noExt = name.replace(/\.[a-z0-9]+$/i, '');
    const match = noExt.match(/^(.*?)[_\-\s.]*?(\d+)$/);
    const clipName = (match && match[1] ? match[1] : noExt) || 'default';
    const frameNum = match ? Number.parseInt(match[2], 10) : idx;

    const list = groups.get(clipName) ?? [];
    list.push({ index: idx, frameNum, name });
    groups.set(clipName, list);
  });

  const clips: AnimationClip[] = [];
  let clipCounter = 0;
  for (const [name, entries] of groups.entries()) {
    entries.sort((a, b) => a.frameNum - b.frameNum || a.name.localeCompare(b.name));
    clips.push({
      id: `clip_${clipCounter++}`,
      name,
      frameIndices: entries.map((e) => e.index),
      fps: defaultFps,
    });
  }

  return clips;
}

export interface Point2D {
  x: number;
  y: number;
}

export interface Rect2D {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface Size2D {
  w: number;
  h: number;
}

export interface PlistFrame {
  name: string;
  frame: Rect2D;
  offset: Point2D;
  rotated: boolean;
  sourceColorRect: Rect2D;
  sourceSize: Size2D;
}

export interface ParsedPlist {
  format: number;
  textureFileName: string;
  size: Size2D;
  frames: Record<string, PlistFrame>;
}

export interface NormalizedFrame {
  index: number;
  name: string;
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
  opaquePixelCount: number;
  bounds: Rect2D;
}

export interface AnimationClip {
  id: string;
  name: string;
  frameIndices: number[];
  fps: number;
}

export interface Mesh2D {
  width: number;
  height: number;
  vertexCount: number;
  triangleCount: number;
  /** Interleaved [x0, y0, x1, y1, ...] in pixel coordinates (0..width, 0..height) */
  vertices: Float32Array;
  /** Interleaved [u0, v0, u1, v1, ...] in [0..1] */
  uvs: Float32Array;
  /** Triangle indices, length = triangleCount * 3 */
  triangles: Uint32Array;
  /** Indices of vertices along the outer boundary */
  boundaryIndices: number[];
  /** Undirected adjacency list for geodesic distance queries */
  adjacency: number[][];
}

export interface Bone {
  id: string;
  name: string;
  parentId: string | null;
  /** Rest world X in pixel coordinates (origin top-left) */
  x: number;
  /** Rest world Y in pixel coordinates (origin top-left) */
  y: number;
  /** Bone segment length in pixels */
  length: number;
  /** Rest world rotation in radians */
  rotation: number;
  color: string;
}

export interface SkinWeights {
  vertexCount: number;
  influencesPerVertex: 4;
  /** Length = vertexCount * 4 */
  boneIndices: Uint16Array;
  /** Length = vertexCount * 4, each 4-tuple sums to 1.0 */
  boneWeights: Float32Array;
}

export interface BoneLocalDelta {
  /** Translation delta in parent-local rest space (pixels) */
  dx: number;
  dy: number;
  /** Rotation delta in radians relative to rest pose */
  dRotation: number;
  scaleX: number;
  scaleY: number;
}

export interface FramePose {
  frameIndex: number;
  bones: Record<string, BoneLocalDelta>;
  iou: number;
  rmse: number;
}

export interface ClipAnimation {
  clipId: string;
  fps: number;
  frames: FramePose[];
}

export interface RigProject {
  width: number;
  height: number;
  restFrameIndex: number;
  restTexture: Uint8ClampedArray;
  mesh: Mesh2D;
  bones: Bone[];
  weights: SkinWeights;
  animations: Record<string, ClipAnimation>;
}

export interface PipelineProgress {
  stage:
    | 'rest-frame'
    | 'meshing'
    | 'optical-flow'
    | 'clustering'
    | 'auto-rig'
    | 'inpaint'
    | 'skinning'
    | 'pose-solve'
    | 'done';
  progress: number; // 0..1
  message: string;
}

export interface AutoRigOptions {
  meshSpacing: number;
  maxBones: number;
  flowIterations: number;
  inpaintOcclusions: boolean;
  poseRefineIterations: number;
}

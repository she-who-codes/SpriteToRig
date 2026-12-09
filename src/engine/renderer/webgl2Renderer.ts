import type { Mesh2D, SkinWeights } from '../../types/rig';

const VERTEX_SHADER = `#version 300 es
precision highp float;

layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;
layout(location = 2) in vec4 a_boneIndices;
layout(location = 3) in vec4 a_boneWeights;

uniform vec2 u_resolution;
uniform vec4 u_boneRow0[64];
uniform vec4 u_boneRow1[64];
uniform int u_selectedBone;

out vec2 v_uv;
out float v_selectedWeight;

vec2 transformByBone(int idx, vec2 p) {
  vec4 r0 = u_boneRow0[idx];
  vec4 r1 = u_boneRow1[idx];
  return vec2(
    r0.x * p.x + r0.y * p.y + r0.z,
    r1.x * p.x + r1.y * p.y + r1.z
  );
}

void main() {
  int i0 = int(a_boneIndices.x + 0.5);
  int i1 = int(a_boneIndices.y + 0.5);
  int i2 = int(a_boneIndices.z + 0.5);
  int i3 = int(a_boneIndices.w + 0.5);

  vec2 deformed =
    transformByBone(i0, a_pos) * a_boneWeights.x +
    transformByBone(i1, a_pos) * a_boneWeights.y +
    transformByBone(i2, a_pos) * a_boneWeights.z +
    transformByBone(i3, a_pos) * a_boneWeights.w;

  vec2 clip = (deformed / u_resolution) * 2.0 - 1.0;
  gl_Position = vec4(clip.x, -clip.y, 0.0, 1.0);
  v_uv = a_uv;

  float selW = 0.0;
  if (i0 == u_selectedBone) selW += a_boneWeights.x;
  if (i1 == u_selectedBone) selW += a_boneWeights.y;
  if (i2 == u_selectedBone) selW += a_boneWeights.z;
  if (i3 == u_selectedBone) selW += a_boneWeights.w;
  v_selectedWeight = selW;
}
`;

const FRAGMENT_SHADER = `#version 300 es
precision highp float;

in vec2 v_uv;
in float v_selectedWeight;

uniform sampler2D u_texture;
uniform int u_mode; // 0 = textured, 1 = wireframe, 2 = weight heatmap

out vec4 outColor;

vec3 heatColor(float t) {
  float x = clamp(t, 0.0, 1.0);
  return mix(
    vec3(0.08, 0.14, 0.35),
    mix(vec3(0.15, 0.85, 0.55), vec3(1.0, 0.28, 0.15), clamp((x - 0.4) / 0.6, 0.0, 1.0)),
    clamp(x / 0.5, 0.0, 1.0)
  );
}

void main() {
  if (u_mode == 1) {
    outColor = vec4(0.22, 0.88, 0.96, 0.55);
    return;
  }
  vec4 tex = texture(u_texture, v_uv);
  if (u_mode == 2) {
    if (tex.a < 0.05) discard;
    vec3 hc = heatColor(v_selectedWeight);
    outColor = vec4(mix(tex.rgb, hc, 0.68), tex.a);
    return;
  }
  outColor = tex;
}
`;

function compileShader(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) throw new Error('Failed to create shader');
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const err = gl.getShaderInfoLog(shader) ?? 'unknown shader error';
    gl.deleteShader(shader);
    throw new Error(err);
  }
  return shader;
}

export class WebGL2MeshRenderer {
  private gl: WebGL2RenderingContext;
  private program: WebGLProgram;
  private vao: WebGLVertexArrayObject;
  private posBuf: WebGLBuffer;
  private uvBuf: WebGLBuffer;
  private idxBuf: WebGLBuffer;
  private weightBuf: WebGLBuffer;
  private triBuf: WebGLBuffer;
  private lineBuf: WebGLBuffer;
  private texture: WebGLTexture;

  private uResolution: WebGLUniformLocation | null;
  private uBoneRow0: WebGLUniformLocation | null;
  private uBoneRow1: WebGLUniformLocation | null;
  private uSelectedBone: WebGLUniformLocation | null;
  private uMode: WebGLUniformLocation | null;

  private triangleCount = 0;
  private lineIndexCount = 0;
  private spriteW = 1;
  private spriteH = 1;

  constructor(canvas: HTMLCanvasElement) {
    const gl = canvas.getContext('webgl2', {
      alpha: true,
      premultipliedAlpha: false,
      antialias: true,
    });
    if (!gl) throw new Error('WebGL2 is not available in this browser.');
    this.gl = gl;

    const vs = compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER);
    const prog = gl.createProgram();
    if (!prog) throw new Error('Failed to create WebGL2 program');
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(prog) ?? 'Program link failed');
    }
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    this.program = prog;

    this.uResolution = gl.getUniformLocation(prog, 'u_resolution');
    this.uBoneRow0 = gl.getUniformLocation(prog, 'u_boneRow0');
    this.uBoneRow1 = gl.getUniformLocation(prog, 'u_boneRow1');
    this.uSelectedBone = gl.getUniformLocation(prog, 'u_selectedBone');
    this.uMode = gl.getUniformLocation(prog, 'u_mode');

    this.vao = gl.createVertexArray()!;
    this.posBuf = gl.createBuffer()!;
    this.uvBuf = gl.createBuffer()!;
    this.idxBuf = gl.createBuffer()!;
    this.weightBuf = gl.createBuffer()!;
    this.triBuf = gl.createBuffer()!;
    this.lineBuf = gl.createBuffer()!;
    this.texture = gl.createTexture()!;

    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.uvBuf);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.idxBuf);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.weightBuf);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 4, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  }

  uploadTexture(rgba: Uint8ClampedArray, width: number, height: number): void {
    const gl = this.gl;
    this.spriteW = width;
    this.spriteH = height;
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      width,
      height,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      rgba,
    );
  }

  uploadMesh(mesh: Mesh2D, weights: SkinWeights): void {
    const gl = this.gl;
    this.triangleCount = mesh.triangleCount;

    gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, mesh.vertices, gl.STATIC_DRAW);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.uvBuf);
    gl.bufferData(gl.ARRAY_BUFFER, mesh.uvs, gl.STATIC_DRAW);

    const floatIndices = new Float32Array(weights.boneIndices.length);
    for (let i = 0; i < weights.boneIndices.length; i++) {
      floatIndices[i] = weights.boneIndices[i];
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, this.idxBuf);
    gl.bufferData(gl.ARRAY_BUFFER, floatIndices, gl.STATIC_DRAW);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.weightBuf);
    gl.bufferData(gl.ARRAY_BUFFER, weights.boneWeights, gl.STATIC_DRAW);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.triBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.triangles, gl.STATIC_DRAW);

    // Build wireframe line indices
    const lines = new Uint32Array(mesh.triangleCount * 6);
    for (let t = 0; t < mesh.triangleCount; t++) {
      const a = mesh.triangles[t * 3];
      const b = mesh.triangles[t * 3 + 1];
      const c = mesh.triangles[t * 3 + 2];
      lines[t * 6] = a;
      lines[t * 6 + 1] = b;
      lines[t * 6 + 2] = b;
      lines[t * 6 + 3] = c;
      lines[t * 6 + 4] = c;
      lines[t * 6 + 5] = a;
    }
    this.lineIndexCount = lines.length;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.lineBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, lines, gl.STATIC_DRAW);
  }

  render(
    boneRow0: Float32Array,
    boneRow1: Float32Array,
    options: { wireframe?: boolean; showWeights?: boolean; selectedBoneIndex?: number } = {},
  ): void {
    const gl = this.gl;
    gl.viewport(0, 0, gl.canvas.width, gl.canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    if (this.triangleCount === 0) return;

    gl.useProgram(this.program);
    gl.bindVertexArray(this.vao);
    gl.bindTexture(gl.TEXTURE_2D, this.texture);

    gl.uniform2f(this.uResolution, this.spriteW, this.spriteH);
    gl.uniform4fv(this.uBoneRow0, boneRow0);
    gl.uniform4fv(this.uBoneRow1, boneRow1);
    gl.uniform1i(this.uSelectedBone, options.selectedBoneIndex ?? -1);

    // Textured or weight-heatmap pass
    gl.uniform1i(this.uMode, options.showWeights ? 2 : 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.triBuf);
    gl.drawElements(gl.TRIANGLES, this.triangleCount * 3, gl.UNSIGNED_INT, 0);

    // Optional wireframe overlay
    if (options.wireframe) {
      gl.uniform1i(this.uMode, 1);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.lineBuf);
      gl.drawElements(gl.LINES, this.lineIndexCount, gl.UNSIGNED_INT, 0);
    }

    gl.bindVertexArray(null);
  }

  dispose(): void {
    const gl = this.gl;
    gl.deleteBuffer(this.posBuf);
    gl.deleteBuffer(this.uvBuf);
    gl.deleteBuffer(this.idxBuf);
    gl.deleteBuffer(this.weightBuf);
    gl.deleteBuffer(this.triBuf);
    gl.deleteBuffer(this.lineBuf);
    gl.deleteTexture(this.texture);
    gl.deleteVertexArray(this.vao);
    gl.deleteProgram(this.program);
  }
}

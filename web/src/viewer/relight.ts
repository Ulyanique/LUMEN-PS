/**
 * Interactive WebGL2 PBR Relighting Renderer — matches & extends `leafscan/web/static/js/relight.js`.
 * Supports pointer-driven light azimuth, elevation, ambient, GGX specular with recovered roughness,
 * GL/DX normal convention toggle, grid/dark backdrop, and optional auto-orbit animation.
 */

const VERT = `#version 300 es
in vec2 p;
out vec2 vUv;
void main() {
  vUv = p * 0.5 + 0.5;
  gl_Position = vec4(p, 0.0, 1.0);
}`;

const FRAG = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 o;
uniform sampler2D uN, uA, uR, uAlpha;
uniform vec2 uFit;
uniform vec3 uL;
uniform float uAmbient, uDX, uBackdrop, uHasRoughness, uSpecular;

float ggxG1(float noX, float alpha2) {
  return 2.0 * noX / (noX + sqrt(alpha2 + (1.0 - alpha2) * noX * noX));
}

void main() {
  vec2 uv = (vUv - 0.5) * uFit + 0.5;
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
    o = vec4(0.02, 0.02, 0.02, 1.0);
    return;
  }
  vec3 bg;
  if (uBackdrop > 0.5) {
    vec2 c = floor(vUv * vec2(36.0, 22.0));
    float k = mod(c.x + c.y, 2.0);
    bg = mix(vec3(0.095, 0.095, 0.102), vec3(0.062, 0.062, 0.068), k);
  } else {
    bg = vec3(0.032, 0.032, 0.035);
  }

  vec3 n = texture(uN, uv).rgb * 2.0 - 1.0;
  if (uDX > 0.5) n.y = -n.y;
  n = normalize(n);

  vec3 alb = texture(uA, uv).rgb;
  float a = texture(uAlpha, uv).r;
  float d = max(dot(n, uL), 0.0);
  vec3 lit = alb * (uAmbient + d);

  if (uHasRoughness > 0.5 && d > 0.0) {
    vec3 v = vec3(0.0, 0.0, 1.0);
    vec3 h = normalize(uL + v);
    float noV = max(dot(n, v), 0.0001);
    float noH = max(dot(n, h), 0.0001);
    float voH = max(dot(v, h), 0.0);
    float r = clamp(texture(uR, uv).r, 0.02, 1.0);
    float alpha = max(r * r, 0.0004);
    float alpha2 = alpha * alpha;
    float q = noH * noH * (alpha2 - 1.0) + 1.0;
    float D = alpha2 / (3.14159265 * q * q);
    float G = ggxG1(d, alpha2) * ggxG1(noV, alpha2);
    float F = 0.04 + (1.0 - 0.04) * pow(1.0 - voH, 5.0);
    float spec = D * G * F / max(4.0 * noV * d, 0.0001);
    lit += vec3(spec * d * uSpecular);
  }

  o = vec4(mix(bg, lit, a), 1.0);
}`;

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const s = gl.createShader(type)!;
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(s);
    gl.deleteShader(s);
    throw new Error(info || 'WebGL2 shader compile failed');
  }
  return s;
}

export class RelightRenderer {
  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext | null = null;
  private prog: WebGLProgram | null = null;
  private buf: WebGLBuffer | null = null;
  private u: Record<string, WebGLUniformLocation | null> = {};
  private tex: Record<string, WebGLTexture | null> = {};
  private imgs: {
    uN: HTMLImageElement;
    uA: HTMLImageElement;
    uAlpha: HTMLImageElement;
    uR: HTMLImageElement | null;
  } | null = null;

  public imgAspect = 1;
  public state = {
    el: 35,
    ambient: 0.12,
    specular: 1.0,
    dx: false,
    backdrop: 1,
    lx: 0.0,
    ly: 0.65,
    hasRoughness: false,
    orbit: false,
  };

  private dirty = true;
  private running = true;
  private raf: number | null = null;
  private onMoveBound: (e: PointerEvent) => void;
  private onDownBound: (e: PointerEvent) => void;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.initGL();

    this.onMoveBound = (e: PointerEvent) => {
      if (e.buttons > 0 || e.pointerType === 'mouse') {
        this.state.orbit = false;
        this.handlePointer(e);
      }
    };
    this.onDownBound = (e: PointerEvent) => {
      this.state.orbit = false;
      try {
        canvas.setPointerCapture(e.pointerId);
      } catch {
        // ignore
      }
      this.handlePointer(e);
    };

    canvas.addEventListener('pointermove', this.onMoveBound);
    canvas.addEventListener('pointerdown', this.onDownBound);
    this.loop();
  }

  private initGL(): void {
    const gl = this.canvas.getContext('webgl2', {
      antialias: true,
      premultipliedAlpha: false,
    });
    if (!gl) throw new Error('WebGL2 is unavailable in this browser');
    this.gl = gl;

    const prog = gl.createProgram()!;
    gl.attachShader(prog, compileShader(gl, gl.VERTEX_SHADER, VERT));
    gl.attachShader(prog, compileShader(gl, gl.FRAGMENT_SHADER, FRAG));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(prog) || 'WebGL2 program link failed');
    }
    this.prog = prog;
    gl.useProgram(prog);

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    this.buf = buf;

    const loc = gl.getAttribLocation(prog, 'p');
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

    for (const k of [
      'uN',
      'uA',
      'uR',
      'uAlpha',
      'uFit',
      'uL',
      'uAmbient',
      'uDX',
      'uBackdrop',
      'uHasRoughness',
      'uSpecular',
    ]) {
      this.u[k] = gl.getUniformLocation(prog, k);
    }
  }

  async loadUrls(
    normalUrl: string,
    albedoUrl: string,
    alphaUrl: string,
    roughnessUrl: string | null = null
  ): Promise<void> {
    const [n, a, al, r] = await Promise.all([
      this.loadImg(normalUrl),
      this.loadImg(albedoUrl),
      this.loadImg(alphaUrl),
      roughnessUrl ? this.loadImg(roughnessUrl) : Promise.resolve(null),
    ]);
    if (!this.running) return;
    this.imgs = { uN: n, uA: a, uAlpha: al, uR: r };
    this.state.hasRoughness = Boolean(r);
    this.imgAspect = n.naturalWidth / Math.max(1, n.naturalHeight);
    this.uploadTextures();
    this.dirty = true;
  }

  private loadImg(url: string): Promise<HTMLImageElement> {
    return new Promise((resolve, reject) => {
      const im = new Image();
      im.crossOrigin = 'anonymous';
      im.onload = () => resolve(im);
      im.onerror = () => reject(new Error(`Failed to load texture: ${url}`));
      im.src = url;
    });
  }

  private uploadTextures(): void {
    if (!this.gl || !this.imgs) return;
    this.deleteTextures();
    this.tex.uN = this.makeTexture(this.imgs.uN, 0, 'uN');
    this.tex.uA = this.makeTexture(this.imgs.uA, 1, 'uA');
    this.tex.uAlpha = this.makeTexture(this.imgs.uAlpha, 2, 'uAlpha');
    this.tex.uR = this.makeTexture(this.imgs.uR || this.imgs.uAlpha, 3, 'uR');
  }

  private makeTexture(img: HTMLImageElement, unit: number, uni: string): WebGLTexture {
    const gl = this.gl!;
    const t = gl.createTexture()!;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.uniform1i(this.u[uni], unit);
    return t;
  }

  private deleteTextures(): void {
    if (!this.gl) return;
    for (const t of Object.values(this.tex)) {
      if (t) this.gl.deleteTexture(t);
    }
    this.tex = {};
  }

  private handlePointer(e: PointerEvent): void {
    const rect = this.canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    const y = -(((e.clientY - rect.top) / rect.height) * 2 - 1);
    const m = Math.hypot(x, y) || 1;
    this.state.lx = x / m;
    this.state.ly = y / m;
    this.dirty = true;
  }

  public setParam<K extends keyof RelightRenderer['state']>(
    key: K,
    val: RelightRenderer['state'][K]
  ): void {
    this.state[key] = val;
    this.dirty = true;
  }

  private resize(): void {
    if (!this.gl) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      this.gl.viewport(0, 0, w, h);
      this.dirty = true;
    }
  }

  private loop(): void {
    if (!this.running) {
      this.raf = null;
      return;
    }
    this.raf = requestAnimationFrame(() => this.loop());
    const gl = this.gl;
    if (!gl || gl.isContextLost()) return;

    if (this.state.orbit) {
      const ang = (performance.now() * 0.0012) % (Math.PI * 2);
      this.state.lx = Math.cos(ang);
      this.state.ly = Math.sin(ang);
      this.dirty = true;
    }

    this.resize();
    if (!this.dirty || !this.tex.uN) return;
    this.dirty = false;

    const s = this.state;
    const ca = this.canvas.width / Math.max(1, this.canvas.height);
    const ia = this.imgAspect;
    const fit = ca > ia ? [ca / ia, 1] : [1, ia / ca];
    const el = (s.el * Math.PI) / 180;
    const ch = Math.cos(el);

    gl.useProgram(this.prog);
    gl.uniform2f(this.u.uFit, fit[0], fit[1]);
    gl.uniform3f(this.u.uL, s.lx * ch, s.ly * ch, Math.sin(el));
    gl.uniform1f(this.u.uAmbient, s.ambient);
    gl.uniform1f(this.u.uSpecular, s.specular);
    gl.uniform1f(this.u.uHasRoughness, s.hasRoughness ? 1 : 0);
    gl.uniform1f(this.u.uDX, s.dx ? 1 : 0);
    gl.uniform1f(this.u.uBackdrop, s.backdrop);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  public dispose(): void {
    this.running = false;
    if (this.raf !== null) {
      cancelAnimationFrame(this.raf);
      this.raf = null;
    }
    this.canvas.removeEventListener('pointermove', this.onMoveBound);
    this.canvas.removeEventListener('pointerdown', this.onDownBound);
    this.deleteTextures();
    if (this.gl) {
      if (this.buf) this.gl.deleteBuffer(this.buf);
      if (this.prog) this.gl.deleteProgram(this.prog);
    }
  }
}

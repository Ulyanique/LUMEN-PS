/**
 * Core linear algebra, statistics, Gaussian filtering, morphology,
 * distance transforms, image resampling, and affine / dense warps
 * for the browser-side LUMEN-PS reconstruction engine.
 */

export function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

/** Invert a 3x3 matrix (row-major length 9). Returns Float64Array(9) or null if singular. */
export function inv3x3(m: ArrayLike<number>): Float64Array | null {
  const a00 = m[0], a01 = m[1], a02 = m[2];
  const a10 = m[3], a11 = m[4], a12 = m[5];
  const a20 = m[6], a21 = m[7], a22 = m[8];

  const b01 = a22 * a11 - a12 * a21;
  const b11 = -a22 * a10 + a12 * a20;
  const b21 = a21 * a10 - a11 * a20;

  const det = a00 * b01 + a01 * b11 + a02 * b21;
  if (!Number.isFinite(det) || Math.abs(det) < 1e-14) return null;
  const invDet = 1.0 / det;

  const out = new Float64Array(9);
  out[0] = b01 * invDet;
  out[1] = (-a22 * a01 + a02 * a21) * invDet;
  out[2] = (a12 * a01 - a02 * a11) * invDet;
  out[3] = b11 * invDet;
  out[4] = (a22 * a00 - a02 * a20) * invDet;
  out[5] = (-a12 * a00 + a02 * a10) * invDet;
  out[6] = b21 * invDet;
  out[7] = (-a21 * a00 + a01 * a20) * invDet;
  out[8] = (a11 * a00 - a01 * a10) * invDet;
  return out;
}

/** Solve A * x = b for n x n linear system using Gaussian elimination with partial pivoting. */
export function solveLinearSystem(A: Float64Array, b: Float64Array, n: number): Float64Array {
  const M = new Float64Array(n * (n + 1));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) M[i * (n + 1) + j] = A[i * n + j];
    M[i * (n + 1) + n] = b[i];
  }
  for (let k = 0; k < n; k++) {
    let maxRow = k;
    let maxVal = Math.abs(M[k * (n + 1) + k]);
    for (let i = k + 1; i < n; i++) {
      const v = Math.abs(M[i * (n + 1) + k]);
      if (v > maxVal) {
        maxVal = v;
        maxRow = i;
      }
    }
    if (maxRow !== k) {
      for (let j = k; j <= n; j++) {
        const tmp = M[k * (n + 1) + j];
        M[k * (n + 1) + j] = M[maxRow * (n + 1) + j];
        M[maxRow * (n + 1) + j] = tmp;
      }
    }
    const pivot = M[k * (n + 1) + k];
    if (Math.abs(pivot) < 1e-12) continue;
    for (let i = k + 1; i < n; i++) {
      const factor = M[i * (n + 1) + k] / pivot;
      for (let j = k; j <= n; j++) {
        M[i * (n + 1) + j] -= factor * M[k * (n + 1) + j];
      }
    }
  }
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let sum = M[i * (n + 1) + n];
    for (let j = i + 1; j < n; j++) sum -= M[i * (n + 1) + j] * x[j];
    const diag = M[i * (n + 1) + i];
    x[i] = Math.abs(diag) > 1e-12 ? sum / diag : 0;
  }
  return x;
}

/** Percentile on Float32Array or number[] (copies & sorts a subsampled or exact slice). */
export function percentile(arr: ArrayLike<number>, p: number, maxSamples = 250000): number {
  const n = arr.length;
  if (n === 0) return 0;
  let buf: Float32Array;
  if (n <= maxSamples) {
    buf = new Float32Array(n);
    for (let i = 0; i < n; i++) buf[i] = arr[i];
  } else {
    const step = n / maxSamples;
    buf = new Float32Array(maxSamples);
    for (let i = 0; i < maxSamples; i++) {
      buf[i] = arr[Math.min(n - 1, Math.floor(i * step))];
    }
  }
  buf.sort();
  const idx = clamp((p / 100) * (buf.length - 1), 0, buf.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  const frac = idx - lo;
  return buf[lo] * (1 - frac) + buf[hi] * frac;
}

export function percentilesMasked(
  arr: Float32Array,
  mask: Uint8Array | null,
  ps: number[],
  maxSamples = 250000
): number[] {
  const n = arr.length;
  let validCount = 0;
  if (mask) {
    for (let i = 0; i < n; i++) if (mask[i] && Number.isFinite(arr[i])) validCount++;
  } else {
    for (let i = 0; i < n; i++) if (Number.isFinite(arr[i])) validCount++;
  }
  if (validCount === 0) return ps.map(() => 0);

  const stride = validCount > maxSamples ? Math.ceil(validCount / maxSamples) : 1;
  const targetLen = Math.ceil(validCount / stride);
  const buf = new Float32Array(targetLen);
  let k = 0;
  let seen = 0;
  for (let i = 0; i < n; i++) {
    if ((mask ? mask[i] : 1) && Number.isFinite(arr[i])) {
      if (seen % stride === 0 && k < targetLen) {
        buf[k++] = arr[i];
      }
      seen++;
    }
  }
  const sub = buf.subarray(0, k);
  sub.sort();
  if (sub.length === 0) return ps.map(() => 0);

  return ps.map((p) => {
    const idx = clamp((p / 100) * (sub.length - 1), 0, sub.length - 1);
    const lo = Math.floor(idx);
    const hi = Math.ceil(idx);
    const frac = idx - lo;
    return sub[lo] * (1 - frac) + sub[hi] * frac;
  });
}

export function medianMasked(arr: Float32Array, mask?: Uint8Array | null): number {
  return percentilesMasked(arr, mask ?? null, [50])[0];
}

/** Separable 1D Gaussian kernel */
function makeGaussianKernel(sigma: number): Float32Array {
  if (sigma <= 0) return new Float32Array([1]);
  const radius = Math.max(1, Math.min(64, Math.ceil(sigma * 3)));
  const size = radius * 2 + 1;
  const k = new Float32Array(size);
  const s2 = 2 * sigma * sigma;
  let sum = 0;
  for (let i = -radius; i <= radius; i++) {
    const v = Math.exp(-(i * i) / s2);
    k[i + radius] = v;
    sum += v;
  }
  for (let i = 0; i < size; i++) k[i] /= sum;
  return k;
}

/** Separable Gaussian blur on single-channel Float32Array (replicate borders). */
export function gaussianBlur2D(
  src: Float32Array,
  W: number,
  H: number,
  sigma: number
): Float32Array<ArrayBuffer> {
  if (sigma <= 0.05) return new Float32Array(src);
  const k = makeGaussianKernel(sigma);
  const r = (k.length - 1) >> 1;
  const tmp = new Float32Array(W * H);
  const dst = new Float32Array(W * H);

  // Horizontal pass
  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      let acc = 0;
      for (let i = -r; i <= r; i++) {
        const xx = x + i < 0 ? 0 : x + i >= W ? W - 1 : x + i;
        acc += src[row + xx] * k[i + r];
      }
      tmp[row + x] = acc;
    }
  }

  // Vertical pass
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let acc = 0;
      for (let i = -r; i <= r; i++) {
        const yy = y + i < 0 ? 0 : y + i >= H ? H - 1 : y + i;
        acc += tmp[yy * W + x] * k[i + r];
      }
      dst[y * W + x] = acc;
    }
  }
  return dst;
}

/** Separable Gaussian blur on multi-channel interleaved Float32Array (W*H*C). */
export function gaussianBlurMulti(
  src: Float32Array,
  W: number,
  H: number,
  C: number,
  sigma: number
): Float32Array {
  if (sigma <= 0.05) return new Float32Array(src);
  const k = makeGaussianKernel(sigma);
  const r = (k.length - 1) >> 1;
  const tmp = new Float32Array(W * H * C);
  const dst = new Float32Array(W * H * C);

  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      const outBase = (row + x) * C;
      for (let i = -r; i <= r; i++) {
        const xx = x + i < 0 ? 0 : x + i >= W ? W - 1 : x + i;
        const w = k[i + r];
        const inBase = (row + xx) * C;
        for (let c = 0; c < C; c++) {
          tmp[outBase + c] += src[inBase + c] * w;
        }
      }
    }
  }

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const outBase = (y * W + x) * C;
      for (let i = -r; i <= r; i++) {
        const yy = y + i < 0 ? 0 : y + i >= H ? H - 1 : y + i;
        const w = k[i + r];
        const inBase = (yy * W + x) * C;
        for (let c = 0; c < C; c++) {
          dst[outBase + c] += tmp[inBase + c] * w;
        }
      }
    }
  }
  return dst;
}

/** 5x5 Median filter on single-channel Float32Array */
export function medianBlur5x5(src: Float32Array, W: number, H: number): Float32Array {
  const dst = new Float32Array(W * H);
  const win = new Float32Array(25);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let idx = 0;
      for (let dy = -2; dy <= 2; dy++) {
        const yy = y + dy < 0 ? 0 : y + dy >= H ? H - 1 : y + dy;
        const row = yy * W;
        for (let dx = -2; dx <= 2; dx++) {
          const xx = x + dx < 0 ? 0 : x + dx >= W ? W - 1 : x + dx;
          win[idx++] = src[row + xx];
        }
      }
      // Partial insertion sort up to element 12
      for (let i = 1; i < 25; i++) {
        const key = win[i];
        let j = i - 1;
        while (j >= 0 && win[j] > key) {
          win[j + 1] = win[j];
          j--;
        }
        win[j + 1] = key;
      }
      dst[y * W + x] = win[12];
    }
  }
  return dst;
}

/**
 * Exact 2D Euclidean Distance Transform (Felzenszwalb & Huttenlocher O(W*H)).
 * Computes distance from each pixel to the nearest ZERO pixel (`mask[i] === 0`),
 * matching `cv2.distanceTransform(mask * 255, DIST_L2)` where foreground > 0 gets
 * positive distance to background (0).
 * Also optionally outputs nearest zero-pixel indices.
 */
export function distanceTransform2D(
  mask: Uint8Array,
  W: number,
  H: number,
  withIndices = false
): { dist: Float32Array; nearestIdx?: Int32Array } {
  const INF = 1e20;
  const f = new Float64Array(Math.max(W, H));
  const v = new Int32Array(Math.max(W, H));
  const z = new Float64Array(Math.max(W, H) + 1);

  const d1 = new Float64Array(W * H);
  const colNearestY = withIndices ? new Int32Array(W * H) : null;

  // 1D pass along columns (Y)
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) {
      f[y] = mask[y * W + x] === 0 ? 0 : INF;
    }
    let k = 0;
    v[0] = 0;
    z[0] = -INF;
    z[1] = INF;
    for (let q = 1; q < H; q++) {
      let s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      while (s <= z[k]) {
        k--;
        if (k < 0) {
          k = 0;
          s = -INF;
          break;
        }
        s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      }
      k++;
      v[k] = q;
      z[k] = s;
      z[k + 1] = INF;
    }
    k = 0;
    for (let q = 0; q < H; q++) {
      while (z[k + 1] < q) k++;
      const dy = q - v[k];
      d1[q * W + x] = dy * dy + f[v[k]];
      if (colNearestY) colNearestY[q * W + x] = v[k];
    }
  }

  const dist = new Float32Array(W * H);
  const nearestIdx = withIndices ? new Int32Array(W * H) : undefined;

  // 1D pass along rows (X)
  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) f[x] = d1[row + x];
    let k = 0;
    v[0] = 0;
    z[0] = -INF;
    z[1] = INF;
    for (let q = 1; q < W; q++) {
      let s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      while (s <= z[k]) {
        k--;
        if (k < 0) {
          k = 0;
          s = -INF;
          break;
        }
        s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      }
      k++;
      v[k] = q;
      z[k] = s;
      z[k + 1] = INF;
    }
    k = 0;
    for (let q = 0; q < W; q++) {
      while (z[k + 1] < q) k++;
      const dx = q - v[k];
      const d2 = dx * dx + f[v[k]];
      dist[row + q] = d2 >= INF * 0.5 ? 0 : Math.sqrt(d2);
      if (nearestIdx && colNearestY) {
        const nx = v[k];
        const ny = colNearestY[row + nx];
        nearestIdx[row + q] = ny * W + nx;
      }
    }
  }

  return { dist, nearestIdx };
}

/** Exact circular morphology via Euclidean Distance Transform (O(W*H) regardless of radius). */
export function morphDilate(mask: Uint8Array, W: number, H: number, radius: number): Uint8Array<ArrayBuffer> {
  if (radius <= 0) return new Uint8Array(mask);
  // Distance to nearest 1-pixel: invert mask so 1-pixels become 0-pixels
  const inv = new Uint8Array(W * H);
  let anyOne = false;
  for (let i = 0; i < W * H; i++) {
    if (mask[i]) {
      inv[i] = 0;
      anyOne = true;
    } else {
      inv[i] = 1;
    }
  }
  if (!anyOne) return new Uint8Array(W * H);
  const { dist } = distanceTransform2D(inv, W, H, false);
  const out = new Uint8Array(W * H);
  const r = radius + 1e-4;
  for (let i = 0; i < W * H; i++) {
    out[i] = dist[i] <= r ? 1 : 0;
  }
  return out;
}

export function morphErode(mask: Uint8Array, W: number, H: number, radius: number): Uint8Array<ArrayBuffer> {
  if (radius <= 0) return new Uint8Array(mask);
  // Erode with boundary=1 or boundary=0? OpenCV erode uses borderValue=1 or borderreplicate;
  // pad by 1 with 0? Actually OpenCV default morphology border for erode is min-value or replicate:
  // cv2.erode replicates border by default! So let's compute distance to nearest 0-pixel inside frame.
  let anyZero = false;
  for (let i = 0; i < W * H; i++) if (!mask[i]) { anyZero = true; break; }
  if (!anyZero) {
    const all = new Uint8Array(W * H);
    all.fill(1);
    return all;
  }
  const { dist } = distanceTransform2D(mask, W, H, false);
  const out = new Uint8Array(W * H);
  const r = radius + 1e-4;
  for (let i = 0; i < W * H; i++) {
    out[i] = dist[i] > r ? 1 : 0;
  }
  return out;
}

export function morphClose(mask: Uint8Array, W: number, H: number, radius: number): Uint8Array<ArrayBuffer> {
  if (radius <= 0) return new Uint8Array(mask);
  // Pad by radius so dilation near image borders can erode back cleanly
  const pad = radius + 1;
  const pw = W + 2 * pad;
  const ph = H + 2 * pad;
  const padded = new Uint8Array(pw * ph);
  for (let y = 0; y < H; y++) {
    const srcOff = y * W;
    const dstOff = (y + pad) * pw + pad;
    padded.set(mask.subarray(srcOff, srcOff + W), dstOff);
  }
  const dil = morphDilate(padded, pw, ph, radius);
  const ero = morphErode(dil, pw, ph, radius);
  const out = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) {
    const srcOff = (y + pad) * pw + pad;
    out.set(ero.subarray(srcOff, srcOff + W), y * W);
  }
  return out;
}

export function morphOpen(mask: Uint8Array, W: number, H: number, radius: number): Uint8Array<ArrayBuffer> {
  if (radius <= 0) return new Uint8Array(mask);
  const ero = morphErode(mask, W, H, radius);
  return morphDilate(ero, W, H, radius);
}

/** Area-averaging downscale / bilinear upscale for multi-channel Float32Array */
export function resizeFloat(
  src: Float32Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
  channels = 1
): Float32Array<ArrayBuffer> {
  if (srcW === dstW && srcH === dstH) return new Float32Array(src);
  const dst = new Float32Array(dstW * dstH * channels);

  if (dstW < srcW && dstH < srcH) {
    // Box / INTER_AREA downsampling
    const scaleX = srcW / dstW;
    const scaleY = srcH / dstH;
    for (let dy = 0; dy < dstH; dy++) {
      const sy0 = dy * scaleY;
      const sy1 = (dy + 1) * scaleY;
      const iy0 = Math.floor(sy0);
      const iy1 = Math.min(srcH, Math.ceil(sy1));
      for (let dx = 0; dx < dstW; dx++) {
        const sx0 = dx * scaleX;
        const sx1 = (dx + 1) * scaleX;
        const ix0 = Math.floor(sx0);
        const ix1 = Math.min(srcW, Math.ceil(sx1));
        let totalWeight = 0;
        const outOff = (dy * dstW + dx) * channels;
        for (let sy = iy0; sy < iy1; sy++) {
          const wy = Math.min(sy + 1, sy1) - Math.max(sy, sy0);
          for (let sx = ix0; sx < ix1; sx++) {
            const wx = Math.min(sx + 1, sx1) - Math.max(sx, sx0);
            const w = wx * wy;
            totalWeight += w;
            const inOff = (sy * srcW + sx) * channels;
            for (let c = 0; c < channels; c++) {
              dst[outOff + c] += src[inOff + c] * w;
            }
          }
        }
        if (totalWeight > 0) {
          const invW = 1 / totalWeight;
          for (let c = 0; c < channels; c++) dst[outOff + c] *= invW;
        }
      }
    }
    return dst;
  }

  // Bilinear interpolation
  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;
  for (let dy = 0; dy < dstH; dy++) {
    const sy = (dy + 0.5) * scaleY - 0.5;
    const y0 = clamp(Math.floor(sy), 0, srcH - 1);
    const y1 = clamp(y0 + 1, 0, srcH - 1);
    const fy = clamp(sy - y0, 0, 1);
    for (let dx = 0; dx < dstW; dx++) {
      const sx = (dx + 0.5) * scaleX - 0.5;
      const x0 = clamp(Math.floor(sx), 0, srcW - 1);
      const x1 = clamp(x0 + 1, 0, srcW - 1);
      const fx = clamp(sx - x0, 0, 1);

      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      const i00 = (y0 * srcW + x0) * channels;
      const i10 = (y0 * srcW + x1) * channels;
      const i01 = (y1 * srcW + x0) * channels;
      const i11 = (y1 * srcW + x1) * channels;
      const outOff = (dy * dstW + dx) * channels;

      for (let c = 0; c < channels; c++) {
        dst[outOff + c] =
          src[i00 + c] * w00 +
          src[i10 + c] * w10 +
          src[i01 + c] * w01 +
          src[i11 + c] * w11;
      }
    }
  }
  return dst;
}

export function resizeMaskNearest(
  src: Uint8Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number
): Uint8Array {
  if (srcW === dstW && srcH === dstH) return new Uint8Array(src);
  const dst = new Uint8Array(dstW * dstH);
  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;
  for (let dy = 0; dy < dstH; dy++) {
    const sy = Math.min(srcH - 1, Math.floor((dy + 0.5) * scaleY));
    for (let dx = 0; dx < dstW; dx++) {
      const sx = Math.min(srcW - 1, Math.floor((dx + 0.5) * scaleX));
      dst[dy * dstW + dx] = src[sy * srcW + sx];
    }
  }
  return dst;
}

/** Invert a 2x3 forward affine matrix M = [m0, m1, m2, m3, m4, m5] */
export function invertAffine2x3(M: ArrayLike<number>): Float64Array {
  const a = M[0], b = M[1], tx = M[2];
  const c = M[3], d = M[4], ty = M[5];
  const det = a * d - b * c;
  const invDet = Math.abs(det) > 1e-12 ? 1 / det : 0;
  const ia = d * invDet;
  const ib = -b * invDet;
  const ic = -c * invDet;
  const id = a * invDet;
  const itx = -(ia * tx + ib * ty);
  const ity = -(ic * tx + id * ty);
  return new Float64Array([ia, ib, itx, ic, id, ity]);
}

/** Compose two 2x3 affine transforms A o B (apply B first, then A) */
export function composeAffine2x3(A: ArrayLike<number>, B: ArrayLike<number>): Float64Array {
  return new Float64Array([
    A[0] * B[0] + A[1] * B[3],
    A[0] * B[1] + A[1] * B[4],
    A[0] * B[2] + A[1] * B[5] + A[2],
    A[3] * B[0] + A[4] * B[3],
    A[3] * B[1] + A[4] * B[4],
    A[3] * B[2] + A[4] * B[5] + A[5],
  ]);
}

/** Rotation matrix around center (cx, cy) by `angleDeg` (OpenCV convention: positive = CCW in math / CW-y-down? Wait:
 * OpenCV `cv2.getRotationMatrix2D((cx, cy), angle, scale)`:
 * alpha = scale * cos(angle * pi / 180)
 * beta  = scale * sin(angle * pi / 180)
 * [ [ alpha, beta, (1-alpha)*cx - beta*cy ],
 *   [ -beta, alpha, beta*cx + (1-alpha)*cy ] ]
 * Let's match OpenCV `cv2.getRotationMatrix2D` 100% identically!
 */
export function getRotationMatrix2D(
  cx: number,
  cy: number,
  angleDeg: number,
  scale = 1.0
): Float64Array {
  const rad = (angleDeg * Math.PI) / 180;
  const alpha = scale * Math.cos(rad);
  const beta = scale * Math.sin(rad);
  return new Float64Array([
    alpha,
    beta,
    (1 - alpha) * cx - beta * cy,
    -beta,
    alpha,
    beta * cx + (1 - alpha) * cy,
  ]);
}

function cubicWeight(x: number): number {
  const a = -0.5; // Catmull-Rom / bicubic spline
  const ax = Math.abs(x);
  if (ax <= 1) {
    return (a + 2) * ax * ax * ax - (a + 3) * ax * ax + 1;
  }
  if (ax < 2) {
    return a * ax * ax * ax - 5 * a * ax * ax + 8 * a * ax - 4 * a;
  }
  return 0;
}

/**
 * Warp multi-channel Float32Array by forward 2x3 affine matrix M (matching `cv2.warpAffine` without WARP_INVERSE_MAP).
 * For each destination pixel (x, y), samples source at M^{-1} * [x, y, 1].
 */
export function warpAffineFloat(
  src: Float32Array,
  srcW: number,
  srcH: number,
  M: ArrayLike<number>,
  dstW: number,
  dstH: number,
  channels = 1,
  bicubic = false
): Float32Array<ArrayBuffer> {
  const inv = invertAffine2x3(M);
  const dst = new Float32Array(dstW * dstH * channels);
  const i0 = inv[0], i1 = inv[1], i2 = inv[2];
  const i3 = inv[3], i4 = inv[4], i5 = inv[5];

  for (let y = 0; y < dstH; y++) {
    const baseSx = i1 * y + i2;
    const baseSy = i4 * y + i5;
    for (let x = 0; x < dstW; x++) {
      const sx = i0 * x + baseSx;
      const sy = i3 * x + baseSy;
      if (sx < 0 || sx > srcW - 1 || sy < 0 || sy > srcH - 1) continue;

      const outOff = (y * dstW + x) * channels;
      if (!bicubic) {
        const x0 = Math.floor(sx);
        const y0 = Math.floor(sy);
        const x1 = x0 + 1 < srcW ? x0 + 1 : x0;
        const y1 = y0 + 1 < srcH ? y0 + 1 : y0;
        const fx = sx - x0;
        const fy = sy - y0;
        const w00 = (1 - fx) * (1 - fy);
        const w10 = fx * (1 - fy);
        const w01 = (1 - fx) * fy;
        const w11 = fx * fy;
        const o00 = (y0 * srcW + x0) * channels;
        const o10 = (y0 * srcW + x1) * channels;
        const o01 = (y1 * srcW + x0) * channels;
        const o11 = (y1 * srcW + x1) * channels;
        for (let c = 0; c < channels; c++) {
          dst[outOff + c] =
            src[o00 + c] * w00 +
            src[o10 + c] * w10 +
            src[o01 + c] * w01 +
            src[o11 + c] * w11;
        }
      } else {
        const ix = Math.floor(sx);
        const iy = Math.floor(sy);
        const fx = sx - ix;
        const fy = sy - iy;
        const wx0 = cubicWeight(fx + 1);
        const wx1 = cubicWeight(fx);
        const wx2 = cubicWeight(1 - fx);
        const wx3 = cubicWeight(2 - fx);
        const wy0 = cubicWeight(fy + 1);
        const wy1 = cubicWeight(fy);
        const wy2 = cubicWeight(1 - fy);
        const wy3 = cubicWeight(2 - fy);
        const wxs = [wx0, wx1, wx2, wx3];
        const wys = [wy0, wy1, wy2, wy3];

        for (let c = 0; c < channels; c++) {
          let sum = 0;
          for (let m = -1; m <= 2; m++) {
            const yy = clamp(iy + m, 0, srcH - 1);
            const wy = wys[m + 1];
            const row = yy * srcW;
            for (let n = -1; n <= 2; n++) {
              const xx = clamp(ix + n, 0, srcW - 1);
              sum += src[(row + xx) * channels + c] * wxs[n + 1] * wy;
            }
          }
          dst[outOff + c] = sum;
        }
      }
    }
  }
  return dst;
}

export function warpAffineMask(
  src: Uint8Array,
  srcW: number,
  srcH: number,
  M: ArrayLike<number>,
  dstW: number,
  dstH: number
): Uint8Array {
  const inv = invertAffine2x3(M);
  const dst = new Uint8Array(dstW * dstH);
  const i0 = inv[0], i1 = inv[1], i2 = inv[2];
  const i3 = inv[3], i4 = inv[4], i5 = inv[5];
  for (let y = 0; y < dstH; y++) {
    const baseSx = i1 * y + i2;
    const baseSy = i4 * y + i5;
    for (let x = 0; x < dstW; x++) {
      const sx = Math.round(i0 * x + baseSx);
      const sy = Math.round(i3 * x + baseSy);
      if (sx >= 0 && sx < srcW && sy >= 0 && sy < srcH) {
        dst[y * dstW + x] = src[sy * srcW + sx];
      }
    }
  }
  return dst;
}

/** Dense remap using flow field (flow has 2 channels dx, dy: sample at x + dx, y + dy). */
export function remapFlowFloat(
  src: Float32Array,
  W: number,
  H: number,
  flow: Float32Array,
  channels = 1
): Float32Array {
  const dst = new Float32Array(W * H * channels);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const p = y * W + x;
      const sx = x + flow[p * 2];
      const sy = y + flow[p * 2 + 1];
      if (sx < 0 || sx > W - 1 || sy < 0 || sy > H - 1) continue;
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const x1 = x0 + 1 < W ? x0 + 1 : x0;
      const y1 = y0 + 1 < H ? y0 + 1 : y0;
      const fx = sx - x0;
      const fy = sy - y0;
      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;
      const o00 = (y0 * W + x0) * channels;
      const o10 = (y0 * W + x1) * channels;
      const o01 = (y1 * W + x0) * channels;
      const o11 = (y1 * W + x1) * channels;
      const outOff = p * channels;
      for (let c = 0; c < channels; c++) {
        dst[outOff + c] =
          src[o00 + c] * w00 +
          src[o10 + c] * w10 +
          src[o01 + c] * w01 +
          src[o11 + c] * w11;
      }
    }
  }
  return dst;
}

export function remapFlowMask(
  src: Uint8Array,
  W: number,
  H: number,
  flow: Float32Array
): Uint8Array {
  const dst = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const p = y * W + x;
      const sx = Math.round(x + flow[p * 2]);
      const sy = Math.round(y + flow[p * 2 + 1]);
      if (sx >= 0 && sx < W && sy >= 0 && sy < H) {
        dst[p] = src[sy * W + sx];
      }
    }
  }
  return dst;
}

/** Connected components (8-connectivity) using iterative BFS. */
export interface ComponentStat {
  label: number;
  area: number;
  left: number;
  top: number;
  width: number;
  height: number;
  cx: number;
  cy: number;
}

export function connectedComponents8(
  mask: Uint8Array,
  W: number,
  H: number
): { count: number; labels: Int32Array; stats: ComponentStat[] } {
  const labels = new Int32Array(W * H);
  const queue = new Int32Array(W * H);
  const stats: ComponentStat[] = [];
  let currentLabel = 0;

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      if (!mask[idx] || labels[idx] !== 0) continue;

      currentLabel++;
      let qHead = 0;
      let qTail = 0;
      queue[qTail++] = idx;
      labels[idx] = currentLabel;

      let area = 0;
      let minX = x, maxX = x, minY = y, maxY = y;
      let sumX = 0, sumY = 0;

      while (qHead < qTail) {
        const cur = queue[qHead++];
        const cy = Math.floor(cur / W);
        const cx = cur - cy * W;
        area++;
        sumX += cx;
        sumY += cy;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;

        const yStart = cy > 0 ? cy - 1 : 0;
        const yEnd = cy + 1 < H ? cy + 1 : H - 1;
        const xStart = cx > 0 ? cx - 1 : 0;
        const xEnd = cx + 1 < W ? cx + 1 : W - 1;

        for (let ny = yStart; ny <= yEnd; ny++) {
          const row = ny * W;
          for (let nx = xStart; nx <= xEnd; nx++) {
            const nIdx = row + nx;
            if (mask[nIdx] && labels[nIdx] === 0) {
              labels[nIdx] = currentLabel;
              queue[qTail++] = nIdx;
            }
          }
        }
      }

      stats.push({
        label: currentLabel,
        area,
        left: minX,
        top: minY,
        width: maxX - minX + 1,
        height: maxY - minY + 1,
        cx: sumX / area,
        cy: sumY / area,
      });
    }
  }

  return { count: currentLabel, labels, stats };
}

/** Nearest-valid pixel fill within `region` using exact 2D EDT nearest indices. */
export function fillInvalid(
  arr: Float32Array,
  valid: Uint8Array,
  region: Uint8Array,
  W: number,
  H: number,
  channels = 1
): Float32Array<ArrayBuffer> {
  let hasInvalid = false;
  let hasValid = false;
  for (let i = 0; i < W * H; i++) {
    if (valid[i]) hasValid = true;
    if (region[i] && !valid[i]) hasInvalid = true;
  }
  if (!hasInvalid || !hasValid) return new Float32Array(arr);

  // distanceTransform2D finds nearest 0-pixel, so pass `invValid` where valid pixels are 0
  const invValid = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) invValid[i] = valid[i] ? 0 : 1;

  const { nearestIdx } = distanceTransform2D(invValid, W, H, true);
  const out = new Float32Array(arr);
  if (!nearestIdx) return out;

  for (let i = 0; i < W * H; i++) {
    if (region[i] && !valid[i]) {
      const srcIdx = nearestIdx[i];
      if (channels === 1) {
        out[i] = arr[srcIdx];
      } else {
        const dstBase = i * channels;
        const srcBase = srcIdx * channels;
        for (let c = 0; c < channels; c++) {
          out[dstBase + c] = arr[srcBase + c];
        }
      }
    }
  }
  return out;
}

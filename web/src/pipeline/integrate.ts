/**
 * Fast Radix-2 + Bluestein arbitrary-length 1D & 2D Complex FFT in TypeScript,
 * plus Frankot-Chellappa surface normal -> height integration (spec §9.1).
 */
import { gaussianBlur2D } from './math';

function nextPow2(n: number): number {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

/** In-place radix-2 Cooley-Tukey 1D complex FFT (N must be power of 2). */
export function fft1dPow2(re: Float64Array, im: Float64Array, inverse = false): void {
  const n = re.length;
  // Bit-reversal permutation
  let j = 0;
  for (let i = 1; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) {
      j ^= bit;
    }
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }

  const sign = inverse ? 1 : -1;
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const ang = (sign * 2 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1.0;
      let wIm = 0.0;
      for (let k = 0; k < half; k++) {
        const uRe = re[i + k];
        const uIm = im[i + k];
        const vRe = re[i + k + half] * wRe - im[i + k + half] * wIm;
        const vIm = re[i + k + half] * wIm + im[i + k + half] * wRe;
        re[i + k] = uRe + vRe;
        im[i + k] = uIm + vIm;
        re[i + k + half] = uRe - vRe;
        im[i + k + half] = uIm - vIm;
        const nextWRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextWRe;
      }
    }
  }

  if (inverse) {
    const invN = 1.0 / n;
    for (let i = 0; i < n; i++) {
      re[i] *= invN;
      im[i] *= invN;
    }
  }
}

interface BluesteinPlan {
  n: number;
  m: number;
  cosTable: Float64Array;
  sinTable: Float64Array;
  bFftRe: Float64Array;
  bFftIm: Float64Array;
}

const bluesteinCache = new Map<number, BluesteinPlan>();

function getBluesteinPlan(n: number): BluesteinPlan {
  const cached = bluesteinCache.get(n);
  if (cached) return cached;

  const m = nextPow2(n * 2 - 1);
  const cosTable = new Float64Array(n);
  const sinTable = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const j = (i * i) % (n * 2);
    const angle = (Math.PI * j) / n;
    cosTable[i] = Math.cos(angle);
    sinTable[i] = Math.sin(angle);
  }

  const bRe = new Float64Array(m);
  const bIm = new Float64Array(m);
  bRe[0] = cosTable[0];
  bIm[0] = sinTable[0];
  for (let i = 1; i < n; i++) {
    bRe[i] = bRe[m - i] = cosTable[i];
    bIm[i] = bIm[m - i] = sinTable[i];
  }
  fft1dPow2(bRe, bIm, false);

  const plan: BluesteinPlan = {
    n,
    m,
    cosTable,
    sinTable,
    bFftRe: bRe,
    bFftIm: bIm,
  };
  bluesteinCache.set(n, plan);
  return plan;
}

/** In-place arbitrary-length 1D complex FFT (exact DFT via Bluestein chirp-z when non-pow2). */
export function fft1d(
  re: Float64Array,
  im: Float64Array,
  inverse = false,
  scratchA?: { re: Float64Array; im: Float64Array }
): void {
  const n = re.length;
  if (n <= 1) return;
  if ((n & (n - 1)) === 0) {
    fft1dPow2(re, im, inverse);
    return;
  }

  // Conjugate trick for inverse: IFFT(x) = conj(FFT(conj(x))) / n
  if (inverse) {
    for (let i = 0; i < n; i++) im[i] = -im[i];
  }

  const plan = getBluesteinPlan(n);
  const m = plan.m;
  const aRe = scratchA && scratchA.re.length >= m ? scratchA.re.subarray(0, m) : new Float64Array(m);
  const aIm = scratchA && scratchA.im.length >= m ? scratchA.im.subarray(0, m) : new Float64Array(m);
  aRe.fill(0);
  aIm.fill(0);

  const { cosTable, sinTable, bFftRe, bFftIm } = plan;
  for (let i = 0; i < n; i++) {
    const xr = re[i];
    const xi = im[i];
    const c = cosTable[i];
    const s = sinTable[i];
    // multiply by exp(-i * pi * i^2 / n) = c - i*s
    aRe[i] = xr * c + xi * s;
    aIm[i] = xi * c - xr * s;
  }

  fft1dPow2(aRe, aIm, false);

  for (let i = 0; i < m; i++) {
    const ar = aRe[i];
    const ai = aIm[i];
    const br = bFftRe[i];
    const bi = bFftIm[i];
    aRe[i] = ar * br - ai * bi;
    aIm[i] = ar * bi + ai * br;
  }

  fft1dPow2(aRe, aIm, true);

  for (let i = 0; i < n; i++) {
    const c = cosTable[i];
    const s = sinTable[i];
    const cr = aRe[i];
    const ci = aIm[i];
    re[i] = cr * c + ci * s;
    im[i] = ci * c - cr * s;
  }

  if (inverse) {
    const invN = 1.0 / n;
    for (let i = 0; i < n; i++) {
      re[i] *= invN;
      im[i] = -im[i] * invN;
    }
  }
}

export function fft2d(
  re: Float32Array,
  im: Float32Array,
  W: number,
  H: number,
  inverse = false
): void {
  const maxDim = Math.max(W, H);
  const scratchLen = nextPow2(maxDim * 2);
  const scratch = {
    re: new Float64Array(scratchLen),
    im: new Float64Array(scratchLen),
  };

  const rowRe = new Float64Array(W);
  const rowIm = new Float64Array(W);
  for (let y = 0; y < H; y++) {
    const off = y * W;
    for (let x = 0; x < W; x++) {
      rowRe[x] = re[off + x];
      rowIm[x] = im[off + x];
    }
    fft1d(rowRe, rowIm, inverse, scratch);
    for (let x = 0; x < W; x++) {
      re[off + x] = rowRe[x];
      im[off + x] = rowIm[x];
    }
  }

  const colRe = new Float64Array(H);
  const colIm = new Float64Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) {
      const idx = y * W + x;
      colRe[y] = re[idx];
      colIm[y] = im[idx];
    }
    fft1d(colRe, colIm, inverse, scratch);
    for (let y = 0; y < H; y++) {
      const idx = y * W + x;
      re[idx] = colRe[y];
      im[idx] = colIm[y];
    }
  }
}

function fftFreqRad(n: number): Float64Array {
  const out = new Float64Array(n);
  const factor = (2 * Math.PI) / n;
  const half = Math.floor((n - 1) / 2) + 1;
  for (let i = 0; i < half; i++) out[i] = i * factor;
  for (let i = half; i < n; i++) out[i] = (i - n) * factor;
  return out;
}

/**
 * Frankot-Chellappa surface normal -> height integration (spec §9.1).
 * Slopes p = -Nx/Nz, q = -Ny/Nz. Zero mean over `mask`.
 */
export function frankotChellappa(
  normal: Float32Array,
  W: number,
  H: number,
  mask?: Uint8Array | null
): Float32Array {
  const P = W * H;
  const pRe = new Float32Array(P);
  const pIm = new Float32Array(P);
  const qRe = new Float32Array(P);
  const qIm = new Float32Array(P);

  for (let i = 0; i < P; i++) {
    if (mask && !mask[i]) continue;
    const nx = normal[i * 3];
    const ny = normal[i * 3 + 1];
    let nz = normal[i * 3 + 2];
    if (Math.abs(nz) < 1e-6) nz = nz < 0 ? -1e-6 : 1e-6;
    pRe[i] = -nx / nz;
    qRe[i] = -ny / nz;
  }

  fft2d(pRe, pIm, W, H, false);
  fft2d(qRe, qIm, W, H, false);

  const wx = fftFreqRad(W);
  const wy = fftFreqRad(H);

  // Z = (-i * u * P - i * v * Q) / (u^2 + v^2)
  // Let P = pRe + i*pIm => -i*u*P = u*pIm - i*u*pRe
  // Let Q = qRe + i*qIm => -i*v*Q = v*qIm - i*v*qRe
  const zRe = pRe; // reuse buffer
  const zIm = pIm;

  for (let y = 0; y < H; y++) {
    const v = wy[y];
    const v2 = v * v;
    const row = y * W;
    for (let x = 0; x < W; x++) {
      const idx = row + x;
      if (x === 0 && y === 0) {
        zRe[0] = 0;
        zIm[0] = 0;
        continue;
      }
      const u = wx[x];
      const denom = u * u + v2;
      const pr = pRe[idx];
      const pi = pIm[idx];
      const qr = qRe[idx];
      const qi = qIm[idx];
      zRe[idx] = (u * pi + v * qi) / denom;
      zIm[idx] = (-u * pr - v * qr) / denom;
    }
  }

  fft2d(zRe, zIm, W, H, true);

  // Zero mean over mask
  let sum = 0;
  let count = 0;
  if (mask) {
    for (let i = 0; i < P; i++) {
      if (mask[i]) {
        sum += zRe[i];
        count++;
      }
    }
  }
  if (count === 0) {
    for (let i = 0; i < P; i++) sum += zRe[i];
    count = P;
  }
  const mean = count > 0 ? sum / count : 0;
  const out = new Float32Array(P);
  for (let i = 0; i < P; i++) out[i] = zRe[i] - mean;
  return out;
}

export function integrateHeight(
  normal: Float32Array,
  W: number,
  H: number,
  mask?: Uint8Array | null,
  highpassSigma = 0.0
): Float32Array {
  const z = frankotChellappa(normal, W, H, mask);
  if (highpassSigma > 0) {
    const lp = gaussianBlur2D(z, W, H, highpassSigma);
    for (let i = 0; i < z.length; i++) z[i] -= lp[i];
  }
  return z;
}

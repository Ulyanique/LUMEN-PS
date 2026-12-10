/**
 * Robust, vectorized photometric stereo — spec §8.
 * Groups pixels by 4-bit binary weight pattern (at most 15 non-zero 3x3 systems),
 * inverts each 3x3 matrix once, and solves millions of pixels in milliseconds.
 */
import { clamp, inv3x3 } from './math';
import type { RejectionMode } from './types';

export interface SolveResult {
  normal: Float32Array; // P * 3
  albedo: Float32Array; // P
  valid: Uint8Array; // P (0 | 1)
  nsamples: Uint8Array; // P
  weights: Float32Array; // N * P
}

export function computeWeights(
  IStack: Float32Array[], // length N, each P
  validStack: Uint8Array[] | null, // length N, each P
  P: number,
  rejection: RejectionMode = 'drop_brightest',
  minSurviving = 3
): Float32Array {
  const N = IStack.length;
  const w = new Float32Array(N * P);

  for (let i = 0; i < P; i++) {
    let nValid = 0;
    for (let k = 0; k < N; k++) {
      const v = validStack ? (validStack[k][i] ? 1 : 0) : 1;
      w[k * P + i] = v;
      nValid += v;
    }

    if (
      (rejection === 'drop_brightest' || rejection === 'drop_brightest_and_darkest') &&
      nValid - 1 >= minSurviving
    ) {
      let maxVal = -Infinity;
      let maxK = -1;
      for (let k = 0; k < N; k++) {
        if (w[k * P + i] > 0) {
          const val = IStack[k][i];
          if (val > maxVal) {
            maxVal = val;
            maxK = k;
          }
        }
      }
      if (maxK >= 0) {
        w[maxK * P + i] = 0;
        nValid--;
      }
    }

    if (rejection === 'drop_brightest_and_darkest' && nValid - 1 >= minSurviving) {
      let minVal = Infinity;
      let minK = -1;
      for (let k = 0; k < N; k++) {
        if (w[k * P + i] > 0) {
          const val = IStack[k][i];
          if (val < minVal) {
            minVal = val;
            minK = k;
          }
        }
      }
      if (minK >= 0) {
        w[minK * P + i] = 0;
      }
    }
  }

  return w;
}

export function photometricSolve(
  IStack: Float32Array[], // length N, each W*H
  L: Float32Array, // length N*3
  W: number,
  H: number,
  options: {
    validStack?: Uint8Array[] | null;
    rejection?: RejectionMode;
    minSurviving?: number;
    ridgeLambda?: number;
    weights?: Float32Array | null;
  } = {}
): SolveResult {
  const N = IStack.length;
  const P = W * H;
  const rejection = options.rejection ?? 'drop_brightest';
  const minSurviving = options.minSurviving ?? 3;
  const ridgeLambda = options.ridgeLambda ?? 1e-6;
  const validStack = options.validStack ?? null;

  let w: Float32Array;
  if (options.weights) {
    w = new Float32Array(N * P);
    for (let k = 0; k < N; k++) {
      const vArr = validStack ? validStack[k] : null;
      const off = k * P;
      for (let i = 0; i < P; i++) {
        w[off + i] = options.weights[off + i] * (vArr ? (vArr[i] ? 1 : 0) : 1);
      }
    }
  } else {
    w = computeWeights(IStack, validStack, P, rejection, minSurviving);
  }

  // Precompute (L_k^T L_k + lambda * I)^{-1} * L_k^T for each binary pattern code (1 .. (1<<N)-1)
  // For a code, M_code is a 3 x N matrix such that g = M_code * I_pixel!
  const numCodes = 1 << N;
  const patternPseudoInv: (Float64Array | null)[] = new Array(numCodes).fill(null);

  for (let code = 1; code < numCodes; code++) {
    let pop = 0;
    for (let k = 0; k < N; k++) if ((code >> k) & 1) pop++;
    if (pop < minSurviving) continue;

    const LtL = new Float64Array(9);
    LtL[0] = ridgeLambda;
    LtL[4] = ridgeLambda;
    LtL[8] = ridgeLambda;

    for (let k = 0; k < N; k++) {
      if (!((code >> k) & 1)) continue;
      const lx = L[k * 3];
      const ly = L[k * 3 + 1];
      const lz = L[k * 3 + 2];
      LtL[0] += lx * lx;
      LtL[1] += lx * ly;
      LtL[2] += lx * lz;
      LtL[3] += ly * lx;
      LtL[4] += ly * ly;
      LtL[5] += ly * lz;
      LtL[6] += lz * lx;
      LtL[7] += lz * ly;
      LtL[8] += lz * lz;
    }

    const inv = inv3x3(LtL);
    if (!inv) continue;

    // Pseudo-inverse: 3 x N matrix: row r, col k = sum_c inv[r*3+c] * L[k*3+c] (if bit k set, else 0)
    const pinv = new Float64Array(3 * N);
    for (let k = 0; k < N; k++) {
      if (!((code >> k) & 1)) continue;
      const lx = L[k * 3];
      const ly = L[k * 3 + 1];
      const lz = L[k * 3 + 2];
      pinv[0 * N + k] = inv[0] * lx + inv[1] * ly + inv[2] * lz;
      pinv[1 * N + k] = inv[3] * lx + inv[4] * ly + inv[5] * lz;
      pinv[2 * N + k] = inv[6] * lx + inv[7] * ly + inv[8] * lz;
    }
    patternPseudoInv[code] = pinv;
  }

  const normal = new Float32Array(P * 3);
  const albedo = new Float32Array(P);
  const valid = new Uint8Array(P);
  const nsamples = new Uint8Array(P);

  for (let i = 0; i < P; i++) {
    let code = 0;
    let surv = 0;
    for (let k = 0; k < N; k++) {
      if (w[k * P + i] > 0) {
        code |= 1 << k;
        surv++;
      }
    }
    nsamples[i] = surv;
    if (surv < minSurviving) continue;

    const pinv = patternPseudoInv[code];
    if (!pinv) continue;

    let gx = 0;
    let gy = 0;
    let gz = 0;
    for (let k = 0; k < N; k++) {
      const ik = IStack[k][i];
      gx += pinv[k] * ik;
      gy += pinv[N + k] * ik;
      gz += pinv[2 * N + k] * ik;
    }

    const rho = Math.hypot(gx, gy, gz);
    valid[i] = 1;
    albedo[i] = rho;
    if (rho > 1e-8) {
      let invRho = 1.0 / rho;
      if (gz < 0) invRho = -invRho; // Enforce viewer-facing normal (+Z out of glass)
      normal[i * 3] = gx * invRho;
      normal[i * 3 + 1] = gy * invRho;
      normal[i * 3 + 2] = gz * invRho;
    }
  }

  return { normal, albedo, valid, nsamples, weights: w };
}

/** Re-render N lighting conditions: I_pred[k][i] = albedo[i] * max(N[i] . L[k], 0) */
export function rerender(
  normal: Float32Array,
  albedo: Float32Array,
  L: Float32Array,
  P: number
): Float32Array[] {
  const N = L.length / 3;
  const pred: Float32Array[] = [];
  for (let k = 0; k < N; k++) {
    const lx = L[k * 3];
    const ly = L[k * 3 + 1];
    const lz = L[k * 3 + 2];
    const pk = new Float32Array(P);
    for (let i = 0; i < P; i++) {
      const ndotl = normal[i * 3] * lx + normal[i * 3 + 1] * ly + normal[i * 3 + 2] * lz;
      pk[i] = ndotl > 0 ? ndotl * albedo[i] : 0;
    }
    pred.push(pk);
  }
  return pred;
}

/** Lighting-free RGB albedo recovery from RGB stack + solved normals + survival weights. */
export function computeColorAlbedo(
  rgbStack: Float32Array[], // length N, each P*3
  normal: Float32Array, // P*3
  L: Float32Array, // N*3
  weights: Float32Array, // N*P
  P: number
): Float32Array {
  const N = rgbStack.length;
  const out = new Float32Array(P * 3);

  for (let i = 0; i < P; i++) {
    const nx = normal[i * 3];
    const ny = normal[i * 3 + 1];
    const nz = normal[i * 3 + 2];
    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    let wSum = 0;

    for (let k = 0; k < N; k++) {
      const wk = weights[k * P + i];
      if (wk <= 0) continue;
      const shade = nx * L[k * 3] + ny * L[k * 3 + 1] + nz * L[k * 3 + 2];
      if (shade <= 1e-3) continue;
      const invShade = wk / shade;
      const rgb = rgbStack[k];
      sumR += rgb[i * 3] * invShade;
      sumG += rgb[i * 3 + 1] * invShade;
      sumB += rgb[i * 3 + 2] * invShade;
      wSum += wk;
    }

    if (wSum > 1e-6) {
      const invW = 1.0 / wSum;
      out[i * 3] = clamp(sumR * invW, 0, 1);
      out[i * 3 + 1] = clamp(sumG * invW, 0, 1);
      out[i * 3 + 2] = clamp(sumB * invW, 0, 1);
    }
  }

  return out;
}

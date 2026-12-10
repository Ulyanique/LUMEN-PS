/**
 * Residual-guided selective normal & albedo repair — spec §8.5.
 * Detects locally inconsistent normals or coherent outlier patches,
 * tries all four leave-one-out 3-scan candidates against a trusted
 * neighborhood reference, and selectively inpaints unrecoverable pixels.
 */
import {
  clamp,
  distanceTransform2D,
  gaussianBlur2D,
  gaussianBlurMulti,
  medianBlur5x5,
  resizeFloat,
} from './math';
import { photometricSolve, rerender, type SolveResult } from './solve';

export function relativeResidual(
  IStack: Float32Array[],
  normal: Float32Array,
  albedo: Float32Array,
  L: Float32Array,
  P: number,
  albedoFloor = 0.02
): Float32Array[] {
  const pred = rerender(normal, albedo, L, P);
  for (let k = 0; k < IStack.length; k++) {
    const pk = pred[k];
    const ik = IStack[k];
    for (let i = 0; i < P; i++) {
      const denom = albedo[i] > albedoFloor ? albedo[i] : albedoFloor;
      pk[i] = Math.abs(pk[i] - ik[i]) / denom;
    }
  }
  return pred;
}

function medianAngleDeg(normal: Float32Array, W: number, H: number): Float32Array {
  const P = W * H;
  const nx = new Float32Array(P);
  const ny = new Float32Array(P);
  const nz = new Float32Array(P);
  for (let i = 0; i < P; i++) {
    nx[i] = normal[i * 3];
    ny[i] = normal[i * 3 + 1];
    nz[i] = normal[i * 3 + 2];
  }
  const mx = medianBlur5x5(nx, W, H);
  const my = medianBlur5x5(ny, W, H);
  const mz = medianBlur5x5(nz, W, H);

  const ang = new Float32Array(P);
  const rad2deg = 180 / Math.PI;
  for (let i = 0; i < P; i++) {
    const mNorm = Math.max(1e-6, Math.hypot(mx[i], my[i], mz[i]));
    const dot = clamp(
      (nx[i] * mx[i] + ny[i] * my[i] + nz[i] * mz[i]) / mNorm,
      -1.0,
      1.0
    );
    ang[i] = Math.acos(dot) * rad2deg;
  }
  return ang;
}

function buildTrustedReference(
  normal: Float32Array,
  good: Uint8Array,
  W: number,
  H: number,
  sigma: number
): Float32Array {
  const P = W * H;
  const gFloat = new Float32Array(P);
  const ng = new Float32Array(P * 3);
  for (let i = 0; i < P; i++) {
    const g = good[i] ? 1.0 : 0.0;
    gFloat[i] = g;
    ng[i * 3] = normal[i * 3] * g;
    ng[i * 3 + 1] = normal[i * 3 + 1] * g;
    ng[i * 3 + 2] = normal[i * 3 + 2] * g;
  }

  const num = gaussianBlurMulti(ng, W, H, 3, sigma);
  const den = gaussianBlur2D(gFloat, W, H, sigma);

  let anyHole = false;
  for (let i = 0; i < P; i++) {
    if (den[i] < 1e-4) {
      anyHole = true;
      break;
    }
  }

  if (anyHole) {
    const sw = Math.max(1, W >> 2);
    const sh = Math.max(1, H >> 2);
    const ns = resizeFloat(ng, W, H, sw, sh, 3);
    const gs = resizeFloat(gFloat, W, H, sw, sh, 1);
    const s = Math.max(sigma / 4.0, 1.0);
    const nums = gaussianBlurMulti(ns, sw, sh, 3, s);
    const dens = gaussianBlur2D(gs, sw, sh, s);

    const invSup = new Uint8Array(sw * sh);
    let anySup = false;
    for (let i = 0; i < sw * sh; i++) {
      if (dens[i] >= 1e-5) {
        invSup[i] = 0;
        anySup = true;
      } else {
        invSup[i] = 1;
      }
    }

    let wideSmall: Float32Array;
    if (anySup) {
      wideSmall = new Float32Array(sw * sh * 3);
      for (let i = 0; i < sw * sh; i++) {
        const d = Math.max(dens[i], 1e-6);
        wideSmall[i * 3] = nums[i * 3] / d;
        wideSmall[i * 3 + 1] = nums[i * 3 + 1] / d;
        wideSmall[i * 3 + 2] = nums[i * 3 + 2] / d;
      }
      const { nearestIdx } = distanceTransform2D(invSup, sw, sh, true);
      if (nearestIdx) {
        for (let i = 0; i < sw * sh; i++) {
          if (invSup[i]) {
            const ni = nearestIdx[i];
            wideSmall[i * 3] = wideSmall[ni * 3];
            wideSmall[i * 3 + 1] = wideSmall[ni * 3 + 1];
            wideSmall[i * 3 + 2] = wideSmall[ni * 3 + 2];
          }
        }
      }
    } else {
      wideSmall = resizeFloat(normal, W, H, sw, sh, 3);
    }

    const wide = resizeFloat(wideSmall, sw, sh, W, H, 3);
    for (let i = 0; i < P; i++) {
      if (den[i] < 1e-4) {
        num[i * 3] = wide[i * 3];
        num[i * 3 + 1] = wide[i * 3 + 1];
        num[i * 3 + 2] = wide[i * 3 + 2];
        den[i] = 1.0;
      }
    }
  }

  const ref = new Float32Array(P * 3);
  for (let i = 0; i < P; i++) {
    const d = Math.max(den[i], 1e-6);
    const rx = num[i * 3] / d;
    const ry = num[i * 3 + 1] / d;
    const rz = num[i * 3 + 2] / d;
    const nrm = Math.max(1e-6, Math.hypot(rx, ry, rz));
    ref[i * 3] = rx / nrm;
    ref[i * 3 + 1] = ry / nrm;
    ref[i * 3 + 2] = rz / nrm;
  }
  return ref;
}

/**
 * Smooth harmonic / Telea-style boundary-value inpainting for `mask` pixels
 * in a single- or multi-channel Float32Array.
 * Initializes masked pixels via nearest-valid EDT, then runs Jacobi Laplace
 * relaxation restricted strictly to `mask` pixels so smooth surroundings blend seamlessly.
 */
export function inpaintField(
  arr: Float32Array,
  mask: Uint8Array,
  W: number,
  H: number,
  channels = 1,
  iters = 24
): Float32Array {
  const P = W * H;
  const maskedIndices: number[] = [];
  const invValid = new Uint8Array(P);
  let hasUnmasked = false;

  for (let i = 0; i < P; i++) {
    if (mask[i]) {
      maskedIndices.push(i);
      invValid[i] = 1;
    } else {
      invValid[i] = 0;
      hasUnmasked = true;
    }
  }

  if (maskedIndices.length === 0 || !hasUnmasked) {
    return new Float32Array(arr);
  }

  const out = new Float32Array(arr);
  const { nearestIdx } = distanceTransform2D(invValid, W, H, true);
  if (nearestIdx) {
    for (const idx of maskedIndices) {
      const ni = nearestIdx[idx];
      for (let c = 0; c < channels; c++) {
        out[idx * channels + c] = arr[ni * channels + c];
      }
    }
  }

  // Gauss-Seidel harmonic diffusion over masked pixels only
  for (let iter = 0; iter < iters; iter++) {
    for (const idx of maskedIndices) {
      const y = Math.floor(idx / W);
      const x = idx - y * W;
      const nL = x > 0 ? idx - 1 : idx;
      const nR = x + 1 < W ? idx + 1 : idx;
      const nU = y > 0 ? idx - W : idx;
      const nD = y + 1 < H ? idx + W : idx;
      for (let c = 0; c < channels; c++) {
        out[idx * channels + c] =
          0.25 *
          (out[nL * channels + c] +
            out[nR * channels + c] +
            out[nU * channels + c] +
            out[nD * channels + c]);
      }
    }
  }

  return out;
}

export function residualRepair(
  IStack: Float32Array[],
  L: Float32Array,
  first: SolveResult,
  W: number,
  H: number,
  options: {
    validStack?: Uint8Array[] | null;
    flushDeg?: number;
    hardRel?: number;
    improveDeg?: number;
    fillFlushDeg?: number;
    fillRel?: number;
    refSigma?: number;
    albedoFloor?: number;
    minSurviving?: number;
    ridgeLambda?: number;
  } = {}
): { out: SolveResult; repaired: Uint8Array; fill: Uint8Array } {
  const N = IStack.length;
  const P = W * H;
  const flushDeg = options.flushDeg ?? 12.0;
  const hardRel = options.hardRel ?? 0.7;
  const improveDeg = options.improveDeg ?? 5.0;
  const fillFlushDeg = options.fillFlushDeg ?? 20.0;
  const fillRel = options.fillRel ?? 0.5;
  const refSigma = options.refSigma ?? 6.0;
  const albedoFloor = options.albedoFloor ?? 0.02;
  const minSurviving = options.minSurviving ?? 3;
  const ridgeLambda = options.ridgeLambda ?? 1e-6;

  const validStack: Uint8Array[] = options.validStack
    ? options.validStack
    : Array.from({ length: N }, () => {
        const u = new Uint8Array(P);
        u.fill(1);
        return u;
      });

  const base = photometricSolve(IStack, L, W, H, {
    validStack,
    rejection: 'none',
    minSurviving,
    ridgeLambda,
  });

  const rel = relativeResidual(IStack, base.normal, base.albedo, L, P, albedoFloor);
  const worst = new Float32Array(P);
  for (let i = 0; i < P; i++) {
    let nValid = 0;
    let maxR = 0;
    for (let k = 0; k < N; k++) {
      if (validStack[k][i]) {
        nValid++;
        if (rel[k][i] > maxR) maxR = rel[k][i];
      }
    }
    if (nValid > 3) {
      const looGain = nValid / Math.max(nValid - 3, 1e-6);
      worst[i] = maxR * looGain;
    }
  }

  const ang = medianAngleDeg(first.normal, W, H);
  const suspect = new Uint8Array(P);
  const suspectIndices: number[] = [];

  for (let i = 0; i < P; i++) {
    let nValid = 0;
    for (let k = 0; k < N; k++) if (validStack[k][i]) nValid++;
    const solvable = first.valid[i] && base.valid[i] && nValid - 1 >= minSurviving;
    if (solvable && (ang[i] > flushDeg || worst[i] > hardRel)) {
      suspect[i] = 1;
      suspectIndices.push(i);
    }
  }

  const zeros = new Uint8Array(P);
  if (suspectIndices.length === 0) {
    return { out: first, repaired: zeros, fill: new Uint8Array(P) };
  }

  const goodMask = new Uint8Array(P);
  for (let i = 0; i < P; i++) {
    goodMask[i] = first.valid[i] && !suspect[i] ? 1 : 0;
  }
  const ref = buildTrustedReference(first.normal, goodMask, W, H, refSigma);

  const M = suspectIndices.length;
  const ISub: Float32Array[] = Array.from({ length: N }, () => new Float32Array(M));
  const vSub: Uint8Array[] = Array.from({ length: N }, () => new Uint8Array(M));

  for (let k = 0; k < N; k++) {
    const ik = IStack[k];
    const vk = validStack[k];
    for (let m = 0; m < M; m++) {
      const p = suspectIndices[m];
      ISub[k][m] = ik[p];
      vSub[k][m] = vk[p];
    }
  }

  const firstDot = new Float32Array(M);
  const bestDot = new Float32Array(M);
  const bestK = new Int32Array(M).fill(-1);
  const bestN = new Float32Array(M * 3);
  const bestA = new Float32Array(M);

  for (let m = 0; m < M; m++) {
    const p = suspectIndices[m];
    const nx = first.normal[p * 3];
    const ny = first.normal[p * 3 + 1];
    const nz = first.normal[p * 3 + 2];
    const d = nx * ref[p * 3] + ny * ref[p * 3 + 1] + nz * ref[p * 3 + 2];
    firstDot[m] = d;
    bestDot[m] = d;
    bestN[m * 3] = nx;
    bestN[m * 3 + 1] = ny;
    bestN[m * 3 + 2] = nz;
    bestA[m] = first.albedo[p];
  }

  // Leave-one-out candidate solves on M x 1 strip
  for (let kDrop = 0; kDrop < N; kDrop++) {
    const vk = vSub.map((arr, k) => (k === kDrop ? new Uint8Array(M) : arr));
    const cand = photometricSolve(ISub, L, M, 1, {
      validStack: vk,
      rejection: 'none',
      minSurviving,
      ridgeLambda,
    });
    for (let m = 0; m < M; m++) {
      if (!cand.valid[m] || !vSub[kDrop][m]) continue;
      const p = suspectIndices[m];
      const cnx = cand.normal[m * 3];
      const cny = cand.normal[m * 3 + 1];
      const cnz = cand.normal[m * 3 + 2];
      const d = cnx * ref[p * 3] + cny * ref[p * 3 + 1] + cnz * ref[p * 3 + 2];
      if (d > bestDot[m]) {
        bestDot[m] = d;
        bestK[m] = kDrop;
        bestN[m * 3] = cnx;
        bestN[m * 3 + 1] = cny;
        bestN[m * 3 + 2] = cnz;
        bestA[m] = cand.albedo[m];
      }
    }
  }

  const out: SolveResult = {
    normal: new Float32Array(first.normal),
    albedo: new Float32Array(first.albedo),
    valid: new Uint8Array(first.valid),
    nsamples: new Uint8Array(first.nsamples),
    weights: new Float32Array(first.weights),
  };

  const rad2deg = 180 / Math.PI;
  const cosFill = Math.cos((fillFlushDeg * Math.PI) / 180);
  const repaired = new Uint8Array(P);
  const fill = new Uint8Array(P);

  for (let m = 0; m < M; m++) {
    const p = suspectIndices[m];
    const angFirst = Math.acos(clamp(firstDot[m], -1, 1)) * rad2deg;
    const angBest = Math.acos(clamp(bestDot[m], -1, 1)) * rad2deg;
    if (bestK[m] >= 0 && angFirst - angBest > improveDeg) {
      out.normal[p * 3] = bestN[m * 3];
      out.normal[p * 3 + 1] = bestN[m * 3 + 1];
      out.normal[p * 3 + 2] = bestN[m * 3 + 2];
      out.albedo[p] = bestA[m];
      let surv = 0;
      for (let k = 0; k < N; k++) {
        const wk = k === bestK[m] ? 0 : validStack[k][p] ? 1 : 0;
        out.weights[k * P + p] = wk;
        surv += wk;
      }
      out.nsamples[p] = surv;
      repaired[p] = 1;
    }

    const finalDot =
      out.normal[p * 3] * ref[p * 3] +
      out.normal[p * 3 + 1] * ref[p * 3 + 1] +
      out.normal[p * 3 + 2] * ref[p * 3 + 2];

    if (finalDot < cosFill && worst[p] > fillRel) {
      fill[p] = 1;
      repaired[p] = 0;
    }
  }

  return { out, repaired, fill };
}

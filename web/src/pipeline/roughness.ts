/**
 * Roughness recovery from registered photometric-stereo observations (GGX, Beckmann, Ward + Consensus)
 * and baseline retargeting without min/max range stretching — matching `leafscan/roughness.py`.
 */
import { clamp, gaussianBlur2D, percentilesMasked } from './math';
import type { BaselineStatistic } from './types';

export type MicrofacetModel = 'ggx' | 'beckmann' | 'ward';
export const ROUGHNESS_MODELS: MicrofacetModel[] = ['ggx', 'beckmann', 'ward'];

export interface RoughnessEstimate {
  raw: Float32Array; // P (NaN where invalid)
  confidence: Float32Array; // P
  fitRmse: Float32Array; // P
}

export interface RoughnessStats {
  source_center: number | null;
  trusted_fraction: number;
  output_min: number;
  output_p01: number;
  output_median: number;
  output_p99: number;
  output_max: number;
}

function smithGgx(noX: number, alpha2: number): number {
  const x = clamp(noX, 1e-5, 1.0);
  return (2.0 * x) / (x + Math.sqrt(alpha2 + (1.0 - alpha2) * x * x));
}

function smithBeckmann(noX: number, alpha: number): number {
  const x = clamp(noX, 1e-5, 1.0);
  const tanTheta = Math.sqrt(Math.max(1.0 - x * x, 0.0)) / x;
  const a = 1.0 / Math.max(alpha * tanTheta, 1e-6);
  if (a >= 1.6) return 1.0;
  const a2 = a * a;
  return (3.535 * a + 2.181 * a2) / (1.0 + 2.276 * a + 2.577 * a2);
}

export function microfacetBasisScalar(
  model: MicrofacetModel,
  roughness: number,
  noL: number,
  noV: number,
  noH: number
): number {
  if (noL <= 0) return 0;
  const nl = clamp(noL, 0.0, 1.0);
  const nv = clamp(noV, 1e-5, 1.0);
  const nh = clamp(noH, 1e-5, 1.0);
  const r = clamp(roughness, 0.02, 1.0);
  const alpha = Math.max(r * r, 4e-4);
  const alpha2 = alpha * alpha;
  const nh2 = nh * nh;
  const tanH2 = Math.max(1.0 - nh2, 0.0) / Math.max(nh2, 1e-8);

  if (model === 'ggx') {
    const denom = nh2 * (alpha2 - 1.0) + 1.0;
    const D = alpha2 / Math.max(denom * denom, 1e-12);
    const G = smithGgx(nl, alpha2) * smithGgx(nv, alpha2);
    return (D * G) / (4.0 * nv);
  }
  if (model === 'beckmann') {
    const expArg = clamp(-tanH2 / Math.max(alpha2, 1e-8), -80.0, 0.0);
    const D = Math.exp(expArg) / Math.max(alpha2 * nh2 * nh2, 1e-12);
    const G = smithBeckmann(nl, alpha) * smithBeckmann(nv, alpha);
    return (D * G) / (4.0 * nv);
  }
  // Ward
  const expArg = clamp(-tanH2 / Math.max(alpha2, 1e-8), -80.0, 0.0);
  const D = Math.exp(expArg);
  return D * Math.sqrt(nl / nv);
}

export function estimateMicrofacetRoughness(
  intensityStack: Float32Array[], // length K, each W*H
  normal: Float32Array, // W*H*3
  lights: Float32Array, // K*3
  valid: Uint8Array, // W*H
  W: number,
  H: number,
  options: {
    sampleValid?: Uint8Array[] | null;
    model?: MicrofacetModel;
    minRoughness?: number;
    maxRoughness?: number;
    candidates?: number;
    saturation?: number;
    minNDotL?: number;
    noiseFloor?: number;
  } = {}
): RoughnessEstimate {
  const K = intensityStack.length;
  const P = W * H;
  const model = options.model ?? 'ggx';
  const lo = clamp(options.minRoughness ?? 0.04, 0.02, 1.0);
  const hi = clamp(options.maxRoughness ?? 1.0, lo, 1.0);
  const candCount = Math.max(8, Math.round(options.candidates ?? 24));
  const saturation = options.saturation ?? 0.995;
  const minNDotL = options.minNDotL ?? 0.03;
  const noiseFloor2 = Math.pow(options.noiseFloor ?? 0.002, 2);
  const sampleValid = options.sampleValid ?? null;

  const grid = new Float32Array(candCount);
  for (let c = 0; c < candCount; c++) {
    grid[c] = lo + ((hi - lo) * c) / (candCount - 1);
  }

  // Normalized lights & half-vectors with V=(0,0,1)
  const lNorm = new Float32Array(K * 3);
  const half = new Float32Array(K * 3);
  for (let k = 0; k < K; k++) {
    const lx = lights[k * 3];
    const ly = lights[k * 3 + 1];
    const lz = lights[k * 3 + 2];
    const ln = Math.max(1e-8, Math.hypot(lx, ly, lz));
    const nlx = lx / ln;
    const nly = ly / ln;
    const nlz = lz / ln;
    lNorm[k * 3] = nlx;
    lNorm[k * 3 + 1] = nly;
    lNorm[k * 3 + 2] = nlz;

    const hx = nlx;
    const hy = nly;
    const hz = nlz + 1.0;
    const hn = Math.max(1e-8, Math.hypot(hx, hy, hz));
    half[k * 3] = hx / hn;
    half[k * 3 + 1] = hy / hn;
    half[k * 3 + 2] = hz / hn;
  }

  const raw = new Float32Array(P).fill(NaN);
  const confidence = new Float32Array(P);
  const fitRmse = new Float32Array(P).fill(NaN);

  const obs = new Float64Array(K);
  const noL = new Float64Array(K);
  const noH = new Float64Array(K);
  const wArr = new Float64Array(K);
  const specBasis = new Float64Array(K);

  for (let i = 0; i < P; i++) {
    if (!valid[i]) continue;
    const nx = normal[i * 3];
    const ny = normal[i * 3 + 1];
    const nz = normal[i * 3 + 2];
    if (nz <= 0) continue;

    let count = 0;
    for (let k = 0; k < K; k++) {
      const yk = intensityStack[k][i];
      const nl = nx * lNorm[k * 3] + ny * lNorm[k * 3 + 1] + nz * lNorm[k * 3 + 2];
      const nh = nx * half[k * 3] + ny * half[k * 3 + 1] + nz * half[k * 3 + 2];
      const sv = sampleValid ? sampleValid[k][i] !== 0 : true;
      const ok = sv && Number.isFinite(yk) && nl > minNDotL && (saturation >= 1.0 || yk < saturation);
      if (ok) {
        obs[k] = yk;
        noL[k] = clamp(nl, 0, 1);
        noH[k] = clamp(nh, 1e-5, 1);
        wArr[k] = 1.0;
        count++;
      } else {
        obs[k] = 0;
        noL[k] = 0;
        noH[k] = 1e-5;
        wArr[k] = 0.0;
      }
    }

    if (count < 3) continue;

    // Diffuse-only fit
    let a = 0;
    let yx = 0;
    let sumObs2 = 0;
    for (let k = 0; k < K; k++) {
      if (wArr[k] > 0) {
        const x = noL[k];
        const y = obs[k];
        a += x * x;
        yx += y * x;
        sumObs2 += y * y;
      }
    }
    const diffOnly = Math.max(0, yx / Math.max(a, 1e-10));
    let diffSse = 0;
    for (let k = 0; k < K; k++) {
      if (wArr[k] > 0) {
        const r = obs[k] - diffOnly * noL[k];
        diffSse += r * r;
      }
    }
    diffSse /= count;
    const signalRms = Math.sqrt(sumObs2 / count);

    let bestSse = Infinity;
    let bestR = (lo + hi) * 0.5;
    let bestSpec = 0;
    let bestVar = 0;

    for (let c = 0; c < candCount; c++) {
      const rCand = grid[c];
      let sumB2 = 0;
      for (let k = 0; k < K; k++) {
        if (wArr[k] > 0) {
          const bVal = microfacetBasisScalar(model, rCand, noL[k], nz, noH[k]);
          specBasis[k] = bVal;
          sumB2 += bVal * bVal;
        } else {
          specBasis[k] = 0;
        }
      }
      const basisRms = Math.sqrt(sumB2 / count);
      if (basisRms <= 1e-12) continue;
      const invRms = 1.0 / basisRms;

      let bCross = 0;
      let cSpec = 0;
      let yb = 0;
      let meanB = 0;
      for (let k = 0; k < K; k++) {
        if (wArr[k] > 0) {
          const sb = specBasis[k] * invRms;
          specBasis[k] = sb;
          bCross += noL[k] * sb;
          cSpec += sb * sb;
          yb += obs[k] * sb;
          meanB += sb;
        }
      }
      meanB /= count;
      const variation = Math.sqrt(Math.max(1.0 - meanB * meanB, 0.0));

      // Non-negative two-term solve: y = diffuse*noL + specular*specBasis
      const det = a * cSpec - bCross * bCross;
      let sseU = Infinity;
      let specU = 0;
      if (det > 1e-10) {
        const diffU = (yx * cSpec - yb * bCross) / det;
        specU = (yb * a - yx * bCross) / det;
        if (diffU >= 0 && specU >= 0) {
          let sumRes2 = 0;
          for (let k = 0; k < K; k++) {
            if (wArr[k] > 0) {
              const res = obs[k] - diffU * noL[k] - specU * specBasis[k];
              sumRes2 += res * res;
            }
          }
          sseU = sumRes2;
        }
      }

      const sseD = diffSse * count;

      const specS = Math.max(0, yb / Math.max(cSpec, 1e-10));
      let sseS = 0;
      for (let k = 0; k < K; k++) {
        if (wArr[k] > 0) {
          const res = obs[k] - specS * specBasis[k];
          sseS += res * res;
        }
      }

      let sse: number;
      let specVal: number;
      if (sseU <= sseD && sseU <= sseS) {
        sse = sseU / count;
        specVal = specU;
      } else if (sseD <= sseS) {
        sse = diffSse;
        specVal = 0;
      } else {
        sse = sseS / count;
        specVal = specS;
      }

      if (sse < bestSse) {
        bestSse = sse;
        bestR = rCand;
        bestSpec = specVal;
        bestVar = variation;
      }
    }

    if (!Number.isFinite(bestSse)) continue;

    const improvement = clamp(
      (diffSse - bestSse - noiseFloor2) / Math.max(diffSse + noiseFloor2, 1e-10),
      0,
      1
    );
    const specFraction = clamp(bestSpec / Math.max(signalRms, 1e-6), 0, 1);
    const geometry = clamp(bestVar / 0.15, 0, 1);
    const dof = clamp(count - 3.0, 0, 1);
    const conf = Math.sqrt(improvement * clamp(specFraction / 0.1, 0, 1) * geometry * dof);

    raw[i] = bestR;
    confidence[i] = conf;
    fitRmse[i] = Math.sqrt(Math.max(bestSse, 0));
  }

  return { raw, confidence, fitRmse };
}

function computeStatisticCenter(
  values: Float32Array,
  weights: Float32Array,
  statistic: BaselineStatistic
): number {
  const n = values.length;
  if (n === 0) return 0.7;
  if (statistic === 'mean') {
    let sw = 0;
    let sv = 0;
    for (let i = 0; i < n; i++) {
      sv += values[i] * weights[i];
      sw += weights[i];
    }
    return sv / Math.max(sw, 1e-8);
  }
  if (statistic === 'mode') {
    const bins = 128;
    const hist = new Float64Array(bins);
    for (let i = 0; i < n; i++) {
      const b = clamp(Math.floor(values[i] * bins), 0, bins - 1);
      hist[b] += weights[i];
    }
    let bestBin = 0;
    for (let b = 1; b < bins; b++) if (hist[b] > hist[bestBin]) bestBin = b;
    const edgeLo = bestBin / bins;
    const edgeHi = (bestBin + 1) / bins;
    let sw = 0;
    let sv = 0;
    for (let i = 0; i < n; i++) {
      if (values[i] >= edgeLo && values[i] <= edgeHi) {
        sv += values[i] * weights[i];
        sw += weights[i];
      }
    }
    if (sw > 0) return sv / sw;
  }
  const sorted = new Float32Array(values);
  sorted.sort();
  const mid = n >> 1;
  return n % 2 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

/** Edge-stopping joint bilateral filter guided by the normal field (preserves vein edges). */
function jointBilateralNormalGuided(
  seed: Float32Array,
  guideNormal: Float32Array,
  W: number,
  H: number,
  spatialSigma: number,
  geometrySigma: number
): Float32Array {
  const r = Math.max(1, Math.min(8, Math.round(spatialSigma * 1.5)));
  const inv2Spatial = 1.0 / (2.0 * Math.max(spatialSigma, 0.5) ** 2);
  const inv2Geom = 1.0 / (2.0 * Math.max(geometrySigma, 1e-3) ** 2);
  const out = new Float32Array(W * H);

  const spatialWeights = new Float32Array((2 * r + 1) * (2 * r + 1));
  for (let dy = -r; dy <= r; dy++) {
    for (let dx = -r; dx <= r; dx++) {
      spatialWeights[(dy + r) * (2 * r + 1) + (dx + r)] = Math.exp(-(dx * dx + dy * dy) * inv2Spatial);
    }
  }

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const p = y * W + x;
      const gnx = guideNormal[p * 3];
      const gny = guideNormal[p * 3 + 1];
      const gnz = guideNormal[p * 3 + 2];

      let num = 0;
      let den = 0;
      for (let dy = -r; dy <= r; dy++) {
        const yy = y + dy < 0 ? 0 : y + dy >= H ? H - 1 : y + dy;
        const row = yy * W;
        const swRow = (dy + r) * (2 * r + 1);
        for (let dx = -r; dx <= r; dx++) {
          const xx = x + dx < 0 ? 0 : x + dx >= W ? W - 1 : x + dx;
          const q = row + xx;
          const dnx = guideNormal[q * 3] - gnx;
          const dny = guideNormal[q * 3 + 1] - gny;
          const dnz = guideNormal[q * 3 + 2] - gnz;
          const dist2 = dnx * dnx + dny * dny + dnz * dnz;
          const w = spatialWeights[swRow + (dx + r)] * Math.exp(-dist2 * inv2Geom);
          num += seed[q] * w;
          den += w;
        }
      }
      out[p] = den > 1e-8 ? num / den : seed[p];
    }
  }
  return out;
}

export function retargetBaseline(
  raw: Float32Array,
  confidence: Float32Array,
  valid: Uint8Array,
  W: number,
  H: number,
  baseline: number,
  options: {
    statistic?: BaselineStatistic;
    detailStrength?: number;
    maxDeviation?: number;
    spatialSigma?: number;
    geometryGuide?: Float32Array | null;
    geometrySigma?: number;
    minConfidence?: number;
    minSupportFraction?: number;
    minRoughness?: number;
    maxRoughness?: number;
  } = {}
): { map: Float32Array; stats: RoughnessStats } {
  const P = W * H;
  const minRoughness = options.minRoughness ?? 0.02;
  const maxRoughness = options.maxRoughness ?? 1.0;
  const minConfidence = options.minConfidence ?? 0.04;
  const minSupportFraction = options.minSupportFraction ?? 0.02;
  const statistic = options.statistic ?? 'median';
  const detailStrength = options.detailStrength ?? 0.25;
  const maxDeviation = options.maxDeviation ?? 0.08;
  const spatialSigma = options.spatialSigma ?? 2.0;
  const geometrySigma = options.geometrySigma ?? 0.08;

  const base = clamp(baseline, minRoughness, maxRoughness);
  const result = new Float32Array(P).fill(base);

  const trustedIndices: number[] = [];
  let validCount = 0;
  for (let i = 0; i < P; i++) {
    if (valid[i]) {
      validCount++;
      if (Number.isFinite(raw[i]) && confidence[i] >= minConfidence) {
        trustedIndices.push(i);
      }
    }
  }

  const trustedFraction = trustedIndices.length / Math.max(1, validCount);
  if (trustedIndices.length === 0 || trustedFraction < minSupportFraction) {
    return {
      map: result,
      stats: {
        source_center: null,
        trusted_fraction: trustedFraction,
        output_min: base,
        output_p01: base,
        output_median: base,
        output_p99: base,
        output_max: base,
      },
    };
  }

  const tLen = trustedIndices.length;
  const tVals = new Float32Array(tLen);
  const tWeights = new Float32Array(tLen);
  const support = new Float32Array(P);
  const sourceWeighted = new Float32Array(P);

  for (let k = 0; k < tLen; k++) {
    const idx = trustedIndices[k];
    const w = Math.max(confidence[idx], 1e-4);
    tVals[k] = raw[idx];
    tWeights[k] = w;
    support[idx] = w;
    sourceWeighted[idx] = raw[idx] * w;
  }

  const globalCenter = computeStatisticCenter(tVals, tWeights, statistic);

  let regularized: Float32Array;
  if (spatialSigma > 0) {
    const num = gaussianBlur2D(sourceWeighted, W, H, spatialSigma);
    const den = gaussianBlur2D(support, W, H, spatialSigma);
    const local = new Float32Array(P);
    for (let i = 0; i < P; i++) {
      local[i] = den[i] > 1e-8 ? num[i] / den[i] : globalCenter;
    }
    if (options.geometryGuide) {
      const seed = new Float32Array(P);
      for (let i = 0; i < P; i++) {
        seed[i] = support[i] > 0 ? raw[i] : local[i];
      }
      regularized = jointBilateralNormalGuided(
        seed,
        options.geometryGuide,
        W,
        H,
        spatialSigma,
        geometrySigma
      );
    } else {
      regularized = local;
    }
  } else {
    regularized = new Float32Array(P);
    for (let i = 0; i < P; i++) {
      regularized[i] = support[i] > 0 ? raw[i] : globalCenter;
    }
  }

  const regTrusted = new Float32Array(tLen);
  for (let k = 0; k < tLen; k++) regTrusted[k] = regularized[trustedIndices[k]];
  const center = computeStatisticCenter(regTrusted, tWeights, statistic);

  const outLo = Math.max(minRoughness, base - Math.max(0, maxDeviation));
  const outHi = Math.min(maxRoughness, base + Math.max(0, maxDeviation));

  let outMin = Infinity;
  let outMax = -Infinity;
  for (let i = 0; i < P; i++) {
    if (valid[i]) {
      const v = clamp(base + detailStrength * (regularized[i] - center), outLo, outHi);
      result[i] = v;
      if (v < outMin) outMin = v;
      if (v > outMax) outMax = v;
    }
  }

  const [q01, q50, q99] = percentilesMasked(result, valid, [1, 50, 99]);

  return {
    map: result,
    stats: {
      source_center: center,
      trusted_fraction: trustedFraction,
      output_min: Number.isFinite(outMin) ? outMin : base,
      output_p01: q01,
      output_median: q50,
      output_p99: q99,
      output_max: Number.isFinite(outMax) ? outMax : base,
    },
  };
}

export function consensusRoughness(
  maps: Float32Array[],
  P: number,
  baseline: number,
  options: {
    agreementScale?: number;
    maxDeviation?: number;
    minRoughness?: number;
    maxRoughness?: number;
  } = {}
): { consensus: Float32Array; agreement: Float32Array } {
  const M = maps.length;
  const minR = options.minRoughness ?? 0.02;
  const maxR = options.maxRoughness ?? 1.0;
  const base = clamp(baseline, minR, maxR);
  const scale = Math.max(options.agreementScale ?? 0.06, 1e-6);
  const dev = options.maxDeviation ?? 0.08;
  const lo = Math.max(minR, base - dev);
  const hi = Math.min(maxR, base + dev);

  const consensus = new Float32Array(P);
  const agreement = new Float32Array(P);
  const vals = new Float32Array(M);

  for (let i = 0; i < P; i++) {
    let mn = Infinity;
    let mx = -Infinity;
    for (let m = 0; m < M; m++) {
      const v = maps[m][i];
      vals[m] = v;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
    vals.sort();
    const med = M % 2 ? vals[M >> 1] : 0.5 * (vals[(M >> 1) - 1] + vals[M >> 1]);
    const spread = mx - mn;
    const agr = Math.exp(-Math.pow(spread / scale, 2));
    agreement[i] = agr;
    consensus[i] = clamp(base + agr * (med - base), lo, hi);
  }

  return { consensus, agreement };
}

/**
 * Light calibration & scanner light-side (180-degree ambiguity) ensemble — spec §7.
 */
import { frankotChellappa } from './integrate';
import { lightDirections } from './lights';
import {
  clamp,
  gaussianBlur2D,
  morphErode,
  percentilesMasked,
  resizeFloat,
  resizeMaskNearest,
} from './math';
import { photometricSolve, rerender } from './solve';
import type { LightSideMode, RejectionMode } from './types';

export function azimuthForLightSide(side: LightSideMode, fittedAzimuth = 90.0): number {
  const az = ((fittedAzimuth % 360) + 360) % 360;
  if (side === 'auto') return az;
  const target = side === 'left' ? 90.0 : 270.0;
  const opposite = (az + 180.0) % 360.0;
  const angDist = (a: number, b: number) => Math.abs((((a - b + 180) % 360) + 360) % 360 - 180);
  return angDist(az, target) <= angDist(opposite, target) ? az : opposite;
}

function residualFor(
  az0: number,
  el: number,
  IStack: Float32Array[],
  thetas: number[],
  validStack: Uint8Array[] | null,
  W: number,
  H: number,
  rejection: RejectionMode,
  minSurviving: number
): number {
  if (el < 5 || el > 80) return Infinity;
  const L = lightDirections(az0, el, thetas);
  const out = photometricSolve(IStack, L, W, H, {
    validStack,
    rejection,
    minSurviving,
  });
  const P = W * H;
  let validCount = 0;
  for (let i = 0; i < P; i++) if (out.valid[i]) validCount++;
  if (validCount === 0) return Infinity;

  const pred = rerender(out.normal, out.albedo, L, P);
  const N = IStack.length;
  let sumAbs = 0;
  for (let k = 0; k < N; k++) {
    const pk = pred[k];
    const ik = IStack[k];
    for (let i = 0; i < P; i++) {
      if (out.valid[i]) {
        sumAbs += Math.abs(pk[i] - ik[i]);
      }
    }
  }
  return sumAbs / (N * validCount);
}

/** 2D Nelder-Mead simplex optimizer for (az0, el) */
function nelderMead2D(
  fn: (x: number, y: number) => number,
  x0: number,
  y0: number,
  stepX = 6.0,
  stepY = 4.0,
  maxIter = 120
): { x: number; y: number; val: number } {
  const pts = [
    { x: x0, y: y0, f: fn(x0, y0) },
    { x: x0 + stepX, y: y0, f: fn(x0 + stepX, y0) },
    { x: x0, y: y0 + stepY, f: fn(x0, y0 + stepY) },
  ];

  for (let iter = 0; iter < maxIter; iter++) {
    pts.sort((a, b) => a.f - b.f);
    const dx = Math.max(Math.abs(pts[1].x - pts[0].x), Math.abs(pts[2].x - pts[0].x));
    const dy = Math.max(Math.abs(pts[1].y - pts[0].y), Math.abs(pts[2].y - pts[0].y));
    const df = Math.abs(pts[2].f - pts[0].f);
    if (dx < 0.2 && dy < 0.2 && df < 1e-5) break;

    const cx = 0.5 * (pts[0].x + pts[1].x);
    const cy = 0.5 * (pts[0].y + pts[1].y);

    // Reflection
    const rx = cx + (cx - pts[2].x);
    const ry = cy + (cy - pts[2].y);
    const rf = fn(rx, ry);

    if (rf >= pts[0].f && rf < pts[1].f) {
      pts[2] = { x: rx, y: ry, f: rf };
      continue;
    }

    if (rf < pts[0].f) {
      // Expansion
      const ex = cx + 2.0 * (rx - cx);
      const ey = cy + 2.0 * (ry - cy);
      const ef = fn(ex, ey);
      pts[2] = ef < rf ? { x: ex, y: ey, f: ef } : { x: rx, y: ry, f: rf };
      continue;
    }

    // Contraction
    const kx = cx + 0.5 * (pts[2].x - cx);
    const ky = cy + 0.5 * (pts[2].y - cy);
    const kf = fn(kx, ky);
    if (kf < pts[2].f) {
      pts[2] = { x: kx, y: ky, f: kf };
      continue;
    }

    // Shrink
    for (let i = 1; i < 3; i++) {
      pts[i].x = pts[0].x + 0.5 * (pts[i].x - pts[0].x);
      pts[i].y = pts[0].y + 0.5 * (pts[i].y - pts[0].y);
      pts[i].f = fn(pts[i].x, pts[i].y);
    }
  }

  pts.sort((a, b) => a.f - b.f);
  return { x: pts[0].x, y: pts[0].y, val: pts[0].f };
}

export function selfCalibrate(
  IStack: Float32Array[],
  thetas: number[],
  validStack: Uint8Array[] | null,
  W: number,
  H: number,
  options: {
    az0Seed?: number;
    elSeed?: number;
    rejection?: RejectionMode;
    minSurviving?: number;
    elBounds?: [number, number];
  } = {}
): { az0: number; el: number; residual: number } {
  const az0Seed = options.az0Seed ?? 90.0;
  const elSeed = options.elSeed ?? 30.0;
  const rejection = options.rejection ?? 'none';
  const minSurviving = options.minSurviving ?? 3;
  const [elMin, elMax] = options.elBounds ?? [10.0, 70.0];

  let bestAz = az0Seed;
  let bestEl = elSeed;
  let bestRes = Infinity;

  // Coarse grid search: 12 azimuths (step 30 deg) x 13 elevations
  for (let aStep = 0; aStep < 360; aStep += 30) {
    const az0 = (az0Seed + aStep) % 360;
    for (let eIdx = 0; eIdx < 13; eIdx++) {
      const el = elMin + ((elMax - elMin) * eIdx) / 12;
      const r = residualFor(az0, el, IStack, thetas, validStack, W, H, rejection, minSurviving);
      if (r < bestRes) {
        bestAz = az0;
        bestEl = el;
        bestRes = r;
      }
    }
  }

  // Nelder-Mead continuous refinement
  const refined = nelderMead2D(
    (az, el) => {
      if (el < elMin || el > elMax) return Infinity;
      return residualFor(az, el, IStack, thetas, validStack, W, H, rejection, minSurviving);
    },
    bestAz,
    bestEl
  );

  if (refined.val < bestRes) {
    bestAz = ((refined.x % 360) + 360) % 360;
    bestEl = clamp(refined.y, elMin, elMax);
    bestRes = refined.val;
  }

  return { az0: bestAz, el: bestEl, residual: bestRes };
}

export function calibrateFromCorrugated(
  luma0: Float32Array,
  mask0: Uint8Array,
  W: number,
  H: number
): { az0: number; el: number; err: number } {
  // Average intensity profiles along Y (axis='x') and along X (axis='y')
  const profX: number[] = [];
  for (let y = 0; y < H; y++) {
    let s = 0, c = 0;
    for (let x = 0; x < W; x++) {
      const v = luma0[y * W + x] * mask0[y * W + x];
      if (v > 0) { s += v; c++; }
    }
    if (c > 0) profX.push(s / c);
  }

  const profY: number[] = [];
  for (let x = 0; x < W; x++) {
    let s = 0, c = 0;
    for (let y = 0; y < H; y++) {
      const v = luma0[y * W + x] * mask0[y * W + x];
      if (v > 0) { s += v; c++; }
    }
    if (c > 0) profY.push(s / c);
  }

  const maxAmp = (arr: number[]) => {
    if (!arr.length) return 0;
    const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
    let m = 0;
    for (const v of arr) m = Math.max(m, Math.abs(v - mean));
    return m;
  };

  const ax = maxAmp(profX);
  const ay = maxAmp(profY);
  const ridgeAxis = ax >= ay ? 'x' : 'y';
  const az0 = ridgeAxis === 'x' ? 90.0 : 0.0;
  const rawProf = ridgeAxis === 'x' ? profX : profY;

  if (rawProf.length < 8) {
    return { az0, el: 35.0, err: 0 };
  }

  const mean = rawProf.reduce((a, b) => a + b, 0) / rawProf.length;
  const amp = Math.max(1e-8, ...rawProf.map((v) => Math.abs(v - mean)));
  const prof = rawProf.map((v) => (v - mean) / amp);
  const n = prof.length;

  let bestEl = 35.0;
  let bestErr = Infinity;
  for (let el = 10.0; el <= 70.0; el += 0.5) {
    const L = lightDirections(az0, el, [0])[0];
    const ly = lightDirections(az0, el, [0])[1];
    const lz = lightDirections(az0, el, [0])[2];
    const shade = new Float64Array(n);
    let sMean = 0;
    for (let i = 0; i < n; i++) {
      const slope = Math.cos((2 * Math.PI * i) / n);
      const nx = ridgeAxis === 'x' ? 0 : -slope;
      const ny = ridgeAxis === 'x' ? -slope : 0;
      const nz = 1.0;
      const invN = 1 / Math.hypot(nx, ny, nz);
      const dot = Math.max(0, (nx * L + ny * ly + nz * lz) * invN);
      shade[i] = dot;
      sMean += dot;
    }
    sMean /= n;
    let sAmp = 1e-8;
    for (let i = 0; i < n; i++) sAmp = Math.max(sAmp, Math.abs(shade[i] - sMean));
    let mse = 0;
    for (let i = 0; i < n; i++) {
      const s = (shade[i] - sMean) / sAmp;
      const d = s - prof[i];
      mse += d * d;
    }
    mse /= n;
    if (mse < bestErr) {
      bestErr = mse;
      bestEl = el;
    }
  }

  return { az0, el: bestEl, err: bestErr };
}

function medianNum(arr: number[]): number {
  if (arr.length === 0) return 0;
  const sorted = [...arr].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

export interface LightSideInfo {
  reason: string;
  top_shadow: number;
  bottom_shadow: number;
  shadow_ratio: number;
  edge_scan_count: number;
  edge_vote_fraction: number;
  relief_skew: number;
  relief_tail_asymmetry: number;
}

export function detectLightSide(
  lumaStack: { data: Float32Array; width: number; height: number }[],
  maskStack: { data: Uint8Array; width: number; height: number }[],
  provisionalNormal: Float32Array,
  valid: Uint8Array,
  W: number,
  H: number
): { side: 'left' | 'right'; confidence: number; info: LightSideInfo } {
  const maxDimension = 512;
  const minColumns = 32;
  const bandScales = [0.75, 1.0, 1.5];

  const measurements: { scan: number; top: number; bottom: number; ratio: number }[] = [];

  for (let sIdx = 0; sIdx < lumaStack.length; sIdx++) {
    const srcL = lumaStack[sIdx];
    const srcM = maskStack[sIdx];
    const factor = Math.min(1.0, maxDimension / Math.max(srcL.width, srcL.height));
    const sw = Math.max(1, Math.round(srcL.width * factor));
    const sh = Math.max(1, Math.round(srcL.height * factor));
    const img = factor < 0.999 ? resizeFloat(srcL.data, srcL.width, srcL.height, sw, sh, 1) : srcL.data;
    const subj = factor < 0.999 ? resizeMaskNearest(srcM.data, srcM.width, srcM.height, sw, sh) : srcM.data;

    for (const bs of bandScales) {
      const nearStart = Math.max(1, Math.round(2 * bs));
      const nearStop = Math.max(nearStart + 1, Math.round(6 * bs));
      const farStart = Math.max(nearStop + 1, Math.round(10 * bs));
      const farStop = Math.max(farStart + 1, Math.round(20 * bs));

      const topSamples: number[] = [];
      const bottomSamples: number[] = [];

      for (let x = 0; x < sw; x++) {
        let top = -1;
        let bottom = -1;
        let count = 0;
        for (let y = 0; y < sh; y++) {
          if (subj[y * sw + x]) {
            if (top === -1) top = y;
            bottom = y;
            count++;
          }
        }
        if (count < nearStop) continue;

        if (top >= farStop) {
          const nearVals: number[] = [];
          const farVals: number[] = [];
          for (let y = top - nearStop; y < top - nearStart; y++) nearVals.push(img[y * sw + x]);
          for (let y = top - farStop; y < top - farStart; y++) farVals.push(img[y * sw + x]);
          const near = medianNum(nearVals);
          const far = medianNum(farVals);
          topSamples.push((far - near) / Math.max(Math.abs(far), 0.05));
        }

        if (bottom + farStop < sh) {
          const nearVals: number[] = [];
          const farVals: number[] = [];
          for (let y = bottom + nearStart; y < bottom + nearStop; y++) nearVals.push(img[y * sw + x]);
          for (let y = bottom + farStart; y < bottom + farStop; y++) farVals.push(img[y * sw + x]);
          const near = medianNum(nearVals);
          const far = medianNum(farVals);
          bottomSamples.push((far - near) / Math.max(Math.abs(far), 0.05));
        }
      }

      if (topSamples.length >= minColumns && bottomSamples.length >= minColumns) {
        const topVal = medianNum(topSamples);
        const bottomVal = medianNum(bottomSamples);
        measurements.push({
          scan: sIdx,
          top: topVal,
          bottom: bottomVal,
          ratio: bottomVal / Math.max(Math.abs(topVal), 1e-4),
        });
      }
    }
  }

  const top = measurements.length ? medianNum(measurements.map((m) => m.top)) : 0;
  const bottom = measurements.length ? medianNum(measurements.map((m) => m.bottom)) : 0;
  const ratio = bottom / Math.max(Math.abs(top), 1e-4);
  const minShadow = 0.012;
  const minRatio = 0.25;
  const maxLeftShadow = 0.006;
  const maxLeftRatio = 0.125;

  const votes = measurements.map((m) => m.bottom >= minShadow && m.ratio >= minRatio);
  const scanIndices = Array.from(new Set(measurements.map((m) => m.scan)));
  const scanVotes = scanIndices.map((s) => {
    const group = measurements
      .map((m, i): number => (m.scan === s ? (votes[i] ? 1 : 0) : -1))
      .filter((v) => v >= 0);
    return group.reduce((a, b) => a + b, 0) / group.length >= 0.5;
  });

  const voteFraction = votes.length ? votes.filter(Boolean).length / votes.length : 0;
  const scanVoteFraction = scanVotes.length ? scanVotes.filter(Boolean).length / scanVotes.length : 0;

  // Relief convexity ensemble
  const factor = Math.min(1.0, maxDimension / Math.max(W, H));
  const rw = Math.max(8, Math.round(W * factor));
  const rh = Math.max(8, Math.round(H * factor));
  const field = factor < 0.999 ? resizeFloat(provisionalNormal, W, H, rw, rh, 3) : new Float32Array(provisionalNormal);
  let region: Uint8Array;
  if (factor < 0.999) {
    const vf = new Float32Array(W * H);
    for (let i = 0; i < W * H; i++) vf[i] = valid[i];
    const rvf = resizeFloat(vf, W, H, rw, rh, 1);
    region = new Uint8Array(rw * rh);
    for (let i = 0; i < rw * rh; i++) region[i] = rvf[i] > 0.98 ? 1 : 0;
  } else {
    region = valid;
  }

  for (let i = 0; i < rw * rh; i++) {
    const m = Math.hypot(field[i * 3], field[i * 3 + 1], field[i * 3 + 2]);
    if (m > 1e-8) {
      field[i * 3] /= m;
      field[i * 3 + 1] /= m;
      field[i * 3 + 2] /= m;
    }
  }

  const interior = morphErode(region, rw, rh, 2);
  let interiorCount = 0;
  for (let i = 0; i < interior.length; i++) if (interior[i]) interiorCount++;

  let reliefSkew = 0;
  let reliefTail = 0;
  let reliefVoteFraction = 0;

  if (interiorCount >= 1024) {
    const heightMap = frankotChellappa(field, rw, rh, region);
    const sigmaScales = [0.75, 1.0, 2.0];
    const skews: number[] = [];
    const tails: number[] = [];
    const rVotes: boolean[] = [];

    for (const ss of sigmaScales) {
      const lp = gaussianBlur2D(heightMap, rw, rh, 2.0 * ss);
      const hp = new Float32Array(rw * rh);
      for (let i = 0; i < rw * rh; i++) hp[i] = heightMap[i] - lp[i];
      const [med] = percentilesMasked(hp, interior, [50]);
      let sum2 = 0;
      for (let i = 0; i < rw * rh; i++) {
        if (interior[i]) {
          const d = hp[i] - med;
          sum2 += d * d;
        }
      }
      const std = Math.sqrt(sum2 / interiorCount);
      if (!Number.isFinite(std) || std < 1e-10) continue;

      const standardized = new Float32Array(rw * rh);
      let sum3 = 0;
      for (let i = 0; i < rw * rh; i++) {
        if (interior[i]) {
          const z = (hp[i] - med) / std;
          standardized[i] = z;
          sum3 += z * z * z;
        }
      }
      const skew = sum3 / interiorCount;
      const [p02, p98] = percentilesMasked(standardized, interior, [2, 98]);
      const tail = (p98 + p02) / Math.max(p98 - p02, 1e-8);
      if (Number.isFinite(skew) && Number.isFinite(tail)) {
        skews.push(skew);
        tails.push(tail);
        rVotes.push(skew <= -0.15 || tail <= -0.08);
      }
    }

    reliefSkew = skews.length ? medianNum(skews) : 0;
    reliefTail = tails.length ? medianNum(tails) : 0;
    reliefVoteFraction = rVotes.length ? rVotes.filter(Boolean).length / rVotes.length : 0;
  }

  const penumbraStrength = scanIndices.length >= 2 && bottom >= minShadow && ratio >= minRatio;
  const penumbraConsistency = voteFraction >= 0.25 && scanVoteFraction >= 0.25;
  const scannerSupportsRight = penumbraStrength && penumbraConsistency;

  const scannerDecisivelySupportsLeft =
    scanIndices.length >= 2 &&
    top >= minShadow &&
    bottom <= maxLeftShadow &&
    ratio <= maxLeftRatio &&
    voteFraction === 0 &&
    scanVoteFraction === 0;

  const rSkewVote = reliefSkew <= -0.15;
  const rTailVote = reliefTail <= -0.08;
  const rMultiVote = reliefVoteFraction >= 0.5;
  const reliefMethodCount = (rSkewVote ? 1 : 0) + (rTailVote ? 1 : 0) + (rMultiVote ? 1 : 0);
  const reliefSupportsRight = reliefMethodCount >= 2;

  const side: 'left' | 'right' = scannerSupportsRight && reliefSupportsRight ? 'right' : 'left';

  let confidence: number;
  let reason: string;
  if (side === 'right') {
    const shadowMargin = Math.min(bottom / minShadow, ratio / minRatio);
    const edgeAgreement = Math.min(voteFraction / 0.25, scanVoteFraction / 0.25);
    const reliefMargin = Math.max(-reliefSkew / 0.15, -reliefTail / 0.08);
    const reliefAgreement = reliefVoteFraction / 0.5;
    const weakest = Math.min(shadowMargin, edgeAgreement, reliefMargin, reliefAgreement);
    confidence = clamp(0.5 + 0.25 * (weakest - 1.0), 0.5, 1.0);
    reason = 'ensemble-right';
  } else {
    const cuesAgreeLeft = !scannerSupportsRight && !reliefSupportsRight;
    if (scannerDecisivelySupportsLeft) {
      confidence = 0.8;
      reason = 'ensemble-left-edge-decisive';
    } else {
      confidence = cuesAgreeLeft ? 0.8 : 0.35;
      reason = cuesAgreeLeft ? 'ensemble-left' : 'ensemble-inconclusive-left-fallback';
    }
  }

  return {
    side,
    confidence,
    info: {
      reason,
      top_shadow: top,
      bottom_shadow: bottom,
      shadow_ratio: ratio,
      edge_scan_count: scanIndices.length,
      edge_vote_fraction: voteFraction,
      relief_skew: reliefSkew,
      relief_tail_asymmetry: reliefTail,
    },
  };
}

export function lightSideWarning(
  mode: LightSideMode,
  selectedSide: 'left' | 'right',
  suggestedSide: 'left' | 'right',
  confidence: number
): string | null {
  const sideLabel = (s: 'left' | 'right') => (s === 'left' ? 'слева' : 'справа');
  if (mode === 'auto' && confidence < 0.5) {
    return (
      'Автоопределение стороны лампы сканера дало неоднозначный результат: ' +
      'метод краевой тени и анализ кривизны рельефа разошлись. Если карты нормалей ' +
      'или высот выглядят вывернутыми, переключите сторону лампы («Слева» / «Справа») вручную.'
    );
  }
  if (mode !== 'auto' && suggestedSide !== selectedSide && confidence >= 0.5) {
    return (
      `Выбранный режим лампы (${sideLabel(selectedSide)}) расходится с автоматической оценкой, ` +
      `которая указывает на расположение ${sideLabel(suggestedSide)} (уверенность ${Math.round(
        confidence * 100
      )}%). Нормали и рельеф могут быть инвертированы — попробуйте противоположный вариант.`
    );
  }
  return null;
}

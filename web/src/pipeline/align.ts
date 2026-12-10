/**
 * Registration & segmentation pipeline — spec §6:
 *   1. Otsu segmentation + morphological cleanup + solid silhouette flood-fill
 *   2. Polynomial flat-field estimation from background platen
 *   3. Rigid alignment: nominal -90*k about centroid -> ECC inverse-compositional refinement
 *      on mask distance transforms -> iterated FAST/BRIEF + RANSAC rigid feature refinement
 *   4. Non-rigid optical flow on lighting-invariant proxy (mask DT + vein high-pass)
 *      via multi-scale coarse-to-fine patch + Variational Horn-Schunck / SOR flow (DIS equivalent)
 *   5. Mask agreement & per-pixel sample validity
 */
import {
  clamp,
  composeAffine2x3,
  connectedComponents8,
  distanceTransform2D,
  gaussianBlur2D,
  gaussianBlurMulti,
  getRotationMatrix2D,
  invertAffine2x3,
  morphClose,
  morphErode,
  morphOpen,
  percentilesMasked,
  remapFlowFloat,
  remapFlowMask,
  resizeFloat,
  solveLinearSystem,
  warpAffineFloat,
  warpAffineMask,
} from './math';
import type { PipelineConfig } from './types';

/** Exact Otsu threshold on 0..255 uint8 histogram */
function otsuThreshold(u8: Uint8Array): number {
  const hist = new Int32Array(256);
  const total = u8.length;
  for (let i = 0; i < total; i++) hist[u8[i]]++;

  let sum = 0;
  for (let t = 0; t < 256; t++) sum += t * hist[t];

  let sumB = 0;
  let wB = 0;
  let varMax = -1;
  let threshold = 128;

  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;
    sumB += t * hist[t];
    const mB = sumB / wB;
    const mF = (sum - sumB) / wF;
    const varBetween = wB * wF * (mB - mF) * (mB - mF);
    if (varBetween > varMax) {
      varMax = varBetween;
      threshold = t;
    }
  }
  return threshold;
}

/** Fill enclosed background holes that cannot reach the image border */
export function fillEnclosedHoles(mask: Uint8Array, W: number, H: number): Uint8Array<ArrayBuffer> {
  const pw = W + 2;
  const ph = H + 2;
  // state: 1 = background, 0 = foreground, 2 = exterior reachable background
  const bg = new Uint8Array(pw * ph);
  bg.fill(1);
  for (let y = 0; y < H; y++) {
    const srcOff = y * W;
    const dstOff = (y + 1) * pw + 1;
    for (let x = 0; x < W; x++) {
      if (mask[srcOff + x]) bg[dstOff + x] = 0;
    }
  }

  const queue = new Int32Array(pw * ph);
  let head = 0;
  let tail = 0;
  bg[0] = 2;
  queue[tail++] = 0;

  while (head < tail) {
    const cur = queue[head++];
    const cy = Math.floor(cur / pw);
    const cx = cur - cy * pw;
    if (cx > 0 && bg[cur - 1] === 1) {
      bg[cur - 1] = 2;
      queue[tail++] = cur - 1;
    }
    if (cx + 1 < pw && bg[cur + 1] === 1) {
      bg[cur + 1] = 2;
      queue[tail++] = cur + 1;
    }
    if (cy > 0 && bg[cur - pw] === 1) {
      bg[cur - pw] = 2;
      queue[tail++] = cur - pw;
    }
    if (cy + 1 < ph && bg[cur + pw] === 1) {
      bg[cur + pw] = 2;
      queue[tail++] = cur + pw;
    }
  }

  const out = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) {
    const srcOff = (y + 1) * pw + 1;
    const dstOff = y * W;
    for (let x = 0; x < W; x++) {
      // Foreground (0) or interior unreachable hole (1) -> solid subject (1)
      out[dstOff + x] = bg[srcOff + x] !== 2 ? 1 : 0;
    }
  }
  return out;
}

export function segmentForeground(
  luma: Float32Array,
  W: number,
  H: number,
  options: {
    closeRadius?: number;
    openRadius?: number;
    detectInteriorHoles?: boolean;
  } = {}
): Uint8Array {
  const P = W * H;
  const closeRadius = options.closeRadius ?? 5;
  const openRadius = options.openRadius ?? 3;
  const detectHoles = options.detectInteriorHoles ?? false;

  let maxVal = 0;
  for (let i = 0; i < P; i++) if (luma[i] > maxVal) maxVal = luma[i];
  const invMax = 255.0 / (maxVal + 1e-8);
  const u8 = new Uint8Array(P);
  for (let i = 0; i < P; i++) u8[i] = clamp(Math.round(luma[i] * invMax), 0, 255);

  const thresh = otsuThreshold(u8);
  // THRESH_BINARY_INV: subject is darker than bright white platen
  let mask = new Uint8Array(P);
  for (let i = 0; i < P; i++) mask[i] = u8[i] <= thresh ? 1 : 0;

  if (closeRadius > 0) mask = morphClose(mask, W, H, closeRadius);
  if (openRadius > 0) mask = morphOpen(mask, W, H, openRadius);
  if (!detectHoles) mask = fillEnclosedHoles(mask, W, H);
  return mask;
}

export function segmentLeaf(
  luma: Float32Array,
  W: number,
  H: number,
  options: {
    closeRadius?: number;
    openRadius?: number;
    keepLargest?: boolean;
    detectInteriorHoles?: boolean;
  } = {}
): Uint8Array {
  const keepLargest = options.keepLargest ?? true;
  const mask = segmentForeground(luma, W, H, options);
  if (!keepLargest) return mask;

  const { count, labels, stats } = connectedComponents8(mask, W, H);
  if (count <= 1) return mask;

  let biggestLabel = stats[0].label;
  let biggestArea = stats[0].area;
  for (let i = 1; i < stats.length; i++) {
    if (stats[i].area > biggestArea) {
      biggestArea = stats[i].area;
      biggestLabel = stats[i].label;
    }
  }
  const out = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) out[i] = labels[i] === biggestLabel ? 1 : 0;
  return out;
}

export interface DetectedObject {
  label: number;
  area: number;
  bbox: [number, number, number, number]; // x, y, w, h
  centroid: [number, number];
  mask: Uint8Array;
}

export function segmentObjects(
  luma: Float32Array,
  W: number,
  H: number,
  options: {
    closeRadius?: number;
    openRadius?: number;
    detectInteriorHoles?: boolean;
    minComponentFraction?: number;
    maxObjects?: number;
  } = {}
): DetectedObject[] {
  const mask = segmentForeground(luma, W, H, options);
  const { labels, stats } = connectedComponents8(mask, W, H);
  const minArea = Math.max(16, Math.round(W * H * (options.minComponentFraction ?? 0.001)));
  const found: DetectedObject[] = [];

  for (const s of stats) {
    if (s.area < minArea) continue;
    const compMask = new Uint8Array(W * H);
    for (let i = 0; i < W * H; i++) if (labels[i] === s.label) compMask[i] = 1;
    found.push({
      label: s.label,
      area: s.area,
      bbox: [s.left, s.top, s.width, s.height],
      centroid: [s.cx, s.cy],
      mask: compMask,
    });
  }

  found.sort((a, b) => a.centroid[1] - b.centroid[1] || a.centroid[0] - b.centroid[0]);
  return found.slice(0, Math.max(1, options.maxObjects ?? 32));
}

function maskCentroid(mask: Uint8Array, W: number, H: number): [number, number] {
  let sx = 0;
  let sy = 0;
  let c = 0;
  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      if (mask[row + x]) {
        sx += x;
        sy += y;
        c++;
      }
    }
  }
  if (c === 0) return [W * 0.5, H * 0.5];
  return [sx / c, sy / c];
}

function warpedMaskIoU(
  refMask: Uint8Array,
  movMask: Uint8Array,
  movW: number,
  movH: number,
  M: ArrayLike<number>,
  W: number,
  H: number
): number {
  const wm = warpAffineMask(movMask, movW, movH, M, W, H);
  let inter = 0;
  let uni = 0;
  for (let i = 0; i < W * H; i++) {
    const r = refMask[i];
    const m = wm[i];
    if (r || m) {
      uni++;
      if (r && m) inter++;
    }
  }
  return uni > 0 ? inter / uni : 0;
}

/**
 * Multi-scale Gauss-Newton ECC Euclidean (rotation + translation) alignment
 * on normalized mask distance transforms — lighting-invariant!
 */
function eccRefineOnDt(
  refMask: Uint8Array,
  movMask: Uint8Array,
  W: number,
  H: number,
  MInit: Float64Array
): Float64Array | null {
  // Perform ECC on a ~256px copy for fast, globally smooth convergence, then refine at ~512px
  const maxDim = Math.max(W, H);
  const scales = maxDim > 560 ? [240 / maxDim, Math.min(1.0, 480 / maxDim)] : [Math.min(1.0, 320 / maxDim)];

  const buildNormDt = (m: Uint8Array, mw: number, mh: number): Float32Array => {
    const { dist } = distanceTransform2D(m, mw, mh, false);
    let mx = 0;
    for (let i = 0; i < dist.length; i++) if (dist[i] > mx) mx = dist[i];
    const inv = 1.0 / (mx + 1e-8);
    for (let i = 0; i < dist.length; i++) dist[i] *= inv;
    return gaussianBlur2D(dist, mw, mh, 1.2);
  };

  const fullRefDt = buildNormDt(refMask, W, H);
  const fullMovDt = buildNormDt(movMask, W, H);

  // Current forward transform M (mov -> ref); inverse B = M^{-1} maps ref -> mov:
  // x_mov = cos(phi)*x_ref - sin(phi)*y_ref + tx
  // y_mov = sin(phi)*x_ref + cos(phi)*y_ref + ty
  const B0 = invertAffine2x3(MInit);
  let phi = Math.atan2(B0[3], B0[0]);
  let tx = B0[2];
  let ty = B0[5];

  for (const s of scales) {
    const sw = Math.max(16, Math.round(W * s));
    const sh = Math.max(16, Math.round(H * s));
    const tRef = s < 0.999 ? resizeFloat(fullRefDt, W, H, sw, sh, 1) : fullRefDt;
    const tMov = s < 0.999 ? resizeFloat(fullMovDt, W, H, sw, sh, 1) : fullMovDt;

    // Gradients of tRef
    const gx = new Float32Array(sw * sh);
    const gy = new Float32Array(sw * sh);
    for (let y = 1; y < sh - 1; y++) {
      const row = y * sw;
      for (let x = 1; x < sw - 1; x++) {
        gx[row + x] = 0.5 * (tRef[row + x + 1] - tRef[row + x - 1]);
        gy[row + x] = 0.5 * (tRef[row + x + sw] - tRef[row + x - sw]);
      }
    }

    // Zero-mean normalize template
    let rMean = 0;
    const nPix = sw * sh;
    for (let i = 0; i < nPix; i++) rMean += tRef[i];
    rMean /= nPix;
    let rNorm2 = 0;
    for (let i = 0; i < nPix; i++) {
      const d = tRef[i] - rMean;
      rNorm2 += d * d;
    }
    const rNorm = Math.sqrt(Math.max(rNorm2, 1e-12));

    let curTx = tx * s;
    let curTy = ty * s;

    for (let iter = 0; iter < 45; iter++) {
      const c = Math.cos(phi);
      const sn = Math.sin(phi);

      // Sample warped mov at B(x, y)
      const wMov = new Float32Array(nPix);
      let wMean = 0;
      for (let y = 0; y < sh; y++) {
        const bx = -sn * y + curTx;
        const by = c * y + curTy;
        const row = y * sw;
        for (let x = 0; x < sw; x++) {
          const mx = c * x + bx;
          const my = sn * x + by;
          if (mx >= 0 && mx < sw - 1 && my >= 0 && my < sh - 1) {
            const x0 = Math.floor(mx);
            const y0 = Math.floor(my);
            const fx = mx - x0;
            const fy = my - y0;
            const o = y0 * sw + x0;
            const val =
              tMov[o] * (1 - fx) * (1 - fy) +
              tMov[o + 1] * fx * (1 - fy) +
              tMov[o + sw] * (1 - fx) * fy +
              tMov[o + sw + 1] * fx * fy;
            wMov[row + x] = val;
            wMean += val;
          }
        }
      }
      wMean /= nPix;
      let wNorm2 = 0;
      for (let i = 0; i < nPix; i++) {
        const d = wMov[i] - wMean;
        wNorm2 += d * d;
      }
      const wNorm = Math.sqrt(Math.max(wNorm2, 1e-12));
      if (wNorm < 1e-6) break;

      // Inverse compositional / forward Gauss-Newton Jacobian wrt (dPhi, dTx, dTy)
      const Hmat = new Float64Array(9);
      const bVec = new Float64Array(3);
      const scaleRatio = rNorm / wNorm;

      for (let y = 1; y < sh - 1; y++) {
        const row = y * sw;
        for (let x = 1; x < sw - 1; x++) {
          const i = row + x;
          const ix = gx[i];
          const iy = gy[i];
          if (ix === 0 && iy === 0) continue;

          // Jacobian of warp wrt parameters: J = [ -ix*y + iy*x, ix, iy ]
          const j0 = -ix * y + iy * x;
          const j1 = ix;
          const j2 = iy;
          const err = scaleRatio * (wMov[i] - wMean) - (tRef[i] - rMean);

          Hmat[0] += j0 * j0;
          Hmat[1] += j0 * j1;
          Hmat[2] += j0 * j2;
          Hmat[4] += j1 * j1;
          Hmat[5] += j1 * j2;
          Hmat[8] += j2 * j2;

          bVec[0] += j0 * err;
          bVec[1] += j1 * err;
          bVec[2] += j2 * err;
        }
      }
      Hmat[3] = Hmat[1];
      Hmat[6] = Hmat[2];
      Hmat[7] = Hmat[5];
      Hmat[0] += 1e-6;
      Hmat[4] += 1e-6;
      Hmat[8] += 1e-6;

      const delta = solveLinearSystem(Hmat, bVec, 3);
      const dPhi = clamp(delta[0], -0.05, 0.05);
      const dTx = clamp(delta[1], -5.0, 5.0);
      const dTy = clamp(delta[2], -5.0, 5.0);

      // Update inverse compositional warp: B <- B o (I + dB)^{-1} => subtract delta
      phi -= dPhi;
      curTx -= c * dTx - sn * dTy;
      curTy -= sn * dTx + c * dTy;

      if (Math.abs(dPhi) < 1e-4 && Math.hypot(dTx, dTy) < 1e-3) break;
    }

    tx = curTx / s;
    ty = curTy / s;
  }

  const c = Math.cos(phi);
  const sn = Math.sin(phi);
  const BFinal = new Float64Array([c, -sn, tx, sn, c, ty]);
  const MRefined = invertAffine2x3(BFinal);

  const iouInit = warpedMaskIoU(refMask, movMask, W, H, MInit, W, H);
  const iouNew = warpedMaskIoU(refMask, movMask, W, H, MRefined, W, H);
  if (iouNew < iouInit) return null;
  return MRefined;
}

// Deterministic 256-bit BRIEF binary patch descriptor pattern (8x32 = 256 pairs in [-12, 12])
const BRIEF_PAIRS = (() => {
  const pairs = new Int8Array(256 * 4);
  let seed = 0x13579bdf;
  const rand = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) | 0;
    return ((seed >>> 8) & 0xffff) / 65536;
  };
  for (let i = 0; i < 256; i++) {
    // Box-Muller-ish clamped Gaussian in [-11, 11]
    const g = () => clamp(Math.round((rand() + rand() + rand() - 1.5) * 9), -11, 11);
    pairs[i * 4] = g();
    pairs[i * 4 + 1] = g();
    pairs[i * 4 + 2] = g();
    pairs[i * 4 + 3] = g();
  }
  return pairs;
})();

const POPCNT8 = new Uint8Array(256);
for (let i = 0; i < 256; i++) {
  let v = i, c = 0;
  while (v) { v &= v - 1; c++; }
  POPCNT8[i] = c;
}

interface Keypoint {
  x: number;
  y: number;
  score: number;
  desc: Uint32Array; // 8 x uint32 = 256 bits
}

function detectKeypointsAndBrief(
  luma: Float32Array,
  interiorMask: Uint8Array,
  W: number,
  H: number,
  maxFeatures: number
): Keypoint[] {
  // Contrast-normalize interior high-pass + blurred luminance so lighting direction doesn't bias corners
  const lp = gaussianBlur2D(luma, W, H, 6.0);
  const smooth = gaussianBlur2D(luma, W, H, 1.0);
  const normImg = new Float32Array(W * H);
  for (let i = 0; i < W * H; i++) {
    normImg[i] = smooth[i] - 0.75 * lp[i];
  }

  // Shi-Tomasi / Harris corner score on 3x3 structure tensor, gridded for spatial uniformity
  const ix = new Float32Array(W * H);
  const iy = new Float32Array(W * H);
  for (let y = 1; y < H - 1; y++) {
    const row = y * W;
    for (let x = 1; x < W - 1; x++) {
      ix[row + x] = normImg[row + x + 1] - normImg[row + x - 1];
      iy[row + x] = normImg[row + x + W] - normImg[row + x - W];
    }
  }

  const margin = 14;
  if (W <= margin * 2 || H <= margin * 2) return [];

  const scoreMap = new Float32Array(W * H);
  for (let y = margin; y < H - margin; y++) {
    for (let x = margin; x < W - margin; x++) {
      const p = y * W + x;
      if (!interiorMask[p]) continue;
      let sxx = 0, syy = 0, sxy = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const r = (y + dy) * W + x;
        for (let dx = -1; dx <= 1; dx++) {
          const gx = ix[r + dx];
          const gy = iy[r + dx];
          sxx += gx * gx;
          syy += gy * gy;
          sxy += gx * gy;
        }
      }
      // Minimum eigenvalue (Shi-Tomasi)
      const trace = sxx + syy;
      const det = sxx * syy - sxy * sxy;
      const disc = Math.sqrt(Math.max(0, trace * trace * 0.25 - det));
      scoreMap[p] = trace * 0.5 - disc;
    }
  }

  // Non-maximum suppression in 5x5 cells
  const candidates: { x: number; y: number; score: number }[] = [];
  for (let y = margin; y < H - margin; y += 3) {
    for (let x = margin; x < W - margin; x += 3) {
      let bestX = x, bestY = y, bestS = 1e-6;
      for (let dy = 0; dy < 3 && y + dy < H - margin; dy++) {
        for (let dx = 0; dx < 3 && x + dx < W - margin; dx++) {
          const s = scoreMap[(y + dy) * W + (x + dx)];
          if (s > bestS) {
            bestS = s;
            bestX = x + dx;
            bestY = y + dy;
          }
        }
      }
      if (bestS > 1e-6) {
        // Verify local max in 5x5
        let isMax = true;
        for (let dy = -2; dy <= 2 && isMax; dy++) {
          for (let dx = -2; dx <= 2; dx++) {
            if (scoreMap[(bestY + dy) * W + (bestX + dx)] > bestS) {
              isMax = false;
              break;
            }
          }
        }
        if (isMax) candidates.push({ x: bestX, y: bestY, score: bestS });
      }
    }
  }

  candidates.sort((a, b) => b.score - a.score);
  const selected = candidates.slice(0, maxFeatures);

  // Compute 256-bit BRIEF descriptors on smoothed contrast-normalized image
  const out: Keypoint[] = [];
  for (const kp of selected) {
    const desc = new Uint32Array(8);
    const baseX = kp.x;
    const baseY = kp.y;
    for (let wIdx = 0; wIdx < 8; wIdx++) {
      let word = 0;
      for (let bit = 0; bit < 32; bit++) {
        const pIdx = (wIdx * 32 + bit) * 4;
        const v1 = normImg[(baseY + BRIEF_PAIRS[pIdx + 1]) * W + (baseX + BRIEF_PAIRS[pIdx])];
        const v2 = normImg[(baseY + BRIEF_PAIRS[pIdx + 3]) * W + (baseX + BRIEF_PAIRS[pIdx + 2])];
        if (v1 > v2) word |= 1 << bit;
      }
      desc[wIdx] = word >>> 0;
    }
    out.push({ x: baseX, y: baseY, score: kp.score, desc });
  }
  return out;
}

function hamming256(a: Uint32Array, b: Uint32Array): number {
  let dist = 0;
  for (let i = 0; i < 8; i++) {
    const x = (a[i] ^ b[i]) >>> 0;
    dist +=
      POPCNT8[x & 0xff] +
      POPCNT8[(x >>> 8) & 0xff] +
      POPCNT8[(x >>> 16) & 0xff] +
      POPCNT8[(x >>> 24) & 0xff];
  }
  return dist;
}

function fitRigid2DFromPairs(
  src: [number, number][],
  dst: [number, number][]
): Float64Array | null {
  const n = src.length;
  if (n < 2) return null;
  let scx = 0, scy = 0, dcx = 0, dcy = 0;
  for (let i = 0; i < n; i++) {
    scx += src[i][0];
    scy += src[i][1];
    dcx += dst[i][0];
    dcy += dst[i][1];
  }
  scx /= n;
  scy /= n;
  dcx /= n;
  dcy /= n;

  // Procrustes rotation angle: sum (dx*sy - dy*sx) vs sum (dx*sx + dy*sy)
  let cs = 0;
  let sn = 0;
  for (let i = 0; i < n; i++) {
    const sx = src[i][0] - scx;
    const sy = src[i][1] - scy;
    const dx = dst[i][0] - dcx;
    const dy = dst[i][1] - dcy;
    cs += sx * dx + sy * dy;
    sn += sx * dy - sy * dx;
  }
  const norm = Math.hypot(cs, sn);
  if (norm < 1e-8) return null;
  const c = cs / norm;
  const s = sn / norm;
  // dst = [c, -s; s, c] * (src - sc) + dc
  const tx = dcx - (c * scx - s * scy);
  const ty = dcy - (s * scx + c * scy);
  return new Float64Array([c, -s, tx, s, c, ty]);
}

function highpassErr(
  hpRef: Float32Array,
  refMask: Uint8Array,
  hpMov: Float32Array,
  movMask: Uint8Array,
  M: ArrayLike<number>,
  W: number,
  H: number
): number {
  const wl = warpAffineFloat(hpMov, W, H, M, W, H, 1, false);
  const wm = warpAffineMask(movMask, W, H, M, W, H);
  const inter = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) inter[i] = refMask[i] && wm[i] ? 1 : 0;
  const m = morphErode(inter, W, H, 5);
  let sum = 0;
  let count = 0;
  for (let i = 0; i < W * H; i++) {
    if (m[i]) {
      sum += Math.abs(hpRef[i] - wl[i]);
      count++;
    }
  }
  return count > 0 ? sum / count : Infinity;
}

function featureRefine(
  refLuma: Float32Array,
  movLuma: Float32Array,
  refMask: Uint8Array,
  movMask: Uint8Array,
  W: number,
  H: number,
  MInit: Float64Array,
  rcfg: PipelineConfig['align']['rigid']
): Float64Array | null {
  const lpRef = gaussianBlur2D(refLuma, W, H, 4.0);
  const hpRef = new Float32Array(W * H);
  const lpMov = gaussianBlur2D(movLuma, W, H, 4.0);
  const hpMov = new Float32Array(W * H);
  for (let i = 0; i < W * H; i++) {
    hpRef[i] = refLuma[i] - lpRef[i];
    hpMov[i] = movLuma[i] - lpMov[i];
  }

  const rmInterior = morphErode(refMask, W, H, 5);
  let anyRm = false;
  for (let i = 0; i < W * H; i++) if (rmInterior[i]) { anyRm = true; break; }
  if (!anyRm) return null;

  const kpRef = detectKeypointsAndBrief(refLuma, rmInterior, W, H, rcfg.feature_count);
  const minInliers = rcfg.feature_min_inliers;
  if (kpRef.length < minInliers) return null;

  const gate = Math.max(8.0, rcfg.feature_gate_frac * Math.max(W, H));
  const gate2 = gate * gate;

  let M = MInit;
  let improvedAny = false;
  let rng = 0x2468ace1;
  const nextRand = () => {
    rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
    return rng / 4294967296;
  };

  for (let iter = 0; iter < rcfg.feature_iters; iter++) {
    const wl = warpAffineFloat(movLuma, W, H, M, W, H, 1, false);
    const wm = warpAffineMask(movMask, W, H, M, W, H);
    const mmInterior = morphErode(wm, W, H, 5);
    const kpMov = detectKeypointsAndBrief(wl, mmInterior, W, H, rcfg.feature_count);
    if (kpMov.length < minInliers) break;

    // Match within spatial gate + Lowe ratio test
    const matchesSrc: [number, number][] = [];
    const matchesDst: [number, number][] = [];

    for (let i = 0; i < kpMov.length; i++) {
      const km = kpMov[i];
      let bestDist = 257;
      let secondDist = 257;
      let bestIdx = -1;

      for (let j = 0; j < kpRef.length; j++) {
        const kr = kpRef[j];
        const dx = km.x - kr.x;
        const dy = km.y - kr.y;
        if (dx * dx + dy * dy > gate2 * 2.25) continue;
        const d = hamming256(km.desc, kr.desc);
        if (d < bestDist) {
          secondDist = bestDist;
          bestDist = d;
          bestIdx = j;
        } else if (d < secondDist) {
          secondDist = d;
        }
      }

      if (bestIdx >= 0 && bestDist < 72 && bestDist < 0.75 * secondDist) {
        const kr = kpRef[bestIdx];
        const dx = km.x - kr.x;
        const dy = km.y - kr.y;
        if (dx * dx + dy * dy <= gate2) {
          matchesSrc.push([km.x, km.y]);
          matchesDst.push([kr.x, kr.y]);
        }
      }
    }

    if (matchesSrc.length < minInliers) break;

    // RANSAC rigid 2D fit (2-point minimal sample, 120 trials, threshold 3.0 px)
    let bestInliers: number[] = [];
    const thresh2 = 9.0;
    const nM = matchesSrc.length;

    for (let t = 0; t < 120; t++) {
      const i1 = Math.floor(nextRand() * nM);
      let i2 = Math.floor(nextRand() * (nM - 1));
      if (i2 >= i1) i2++;
      const dM = fitRigid2DFromPairs([matchesSrc[i1], matchesSrc[i2]], [matchesDst[i1], matchesDst[i2]]);
      if (!dM) continue;

      const inliers: number[] = [];
      for (let k = 0; k < nM; k++) {
        const sx = matchesSrc[k][0];
        const sy = matchesSrc[k][1];
        const px = dM[0] * sx + dM[1] * sy + dM[2];
        const py = dM[3] * sx + dM[4] * sy + dM[5];
        const ex = px - matchesDst[k][0];
        const ey = py - matchesDst[k][1];
        if (ex * ex + ey * ey <= thresh2) inliers.push(k);
      }
      if (inliers.length > bestInliers.length) {
        bestInliers = inliers;
      }
    }

    if (bestInliers.length < minInliers) break;

    const inlSrc = bestInliers.map((idx) => matchesSrc[idx]);
    const inlDst = bestInliers.map((idx) => matchesDst[idx]);
    const dM = fitRigid2DFromPairs(inlSrc, inlDst);
    if (!dM) break;

    // Compute displacement at inlier centroid
    let cx = 0, cy = 0;
    for (const p of inlSrc) { cx += p[0]; cy += p[1]; }
    cx /= inlSrc.length;
    cy /= inlSrc.length;
    const mx = dM[0] * cx + dM[1] * cy + dM[2] - cx;
    const my = dM[3] * cx + dM[4] * cy + dM[5] - cy;
    const movedPx = Math.hypot(mx, my);
    if (movedPx > 1.5 * gate) break;

    const candM = composeAffine2x3(dM, M);
    const iouCur = warpedMaskIoU(refMask, movMask, W, H, M, W, H);
    const iouCand = warpedMaskIoU(refMask, movMask, W, H, candM, W, H);
    if (iouCand < iouCur - 0.02) break;

    const errCur = highpassErr(hpRef, refMask, hpMov, movMask, M, W, H);
    const errCand = highpassErr(hpRef, refMask, hpMov, movMask, candM, W, H);
    if (errCand > 0.998 * errCur) break;

    M = candM;
    improvedAny = true;
    if (movedPx < 0.3) break;
  }

  return improvedAny ? M : null;
}

export function rigidAlign(
  refLuma: Float32Array,
  refMask: Uint8Array,
  movLuma: Float32Array,
  movRgb: Float32Array,
  movMask: Uint8Array,
  W: number,
  H: number,
  k: number,
  cfg: PipelineConfig['align']
): {
  warpedLuma: Float32Array;
  warpedRgb: Float32Array;
  warpedMask: Uint8Array;
  thetaDeg: number;
  method: string;
} {
  const step = cfg.rigid.nominal_step_deg;
  const angle = -step * k;
  const cMov = maskCentroid(movMask, W, H);
  const cRef = maskCentroid(refMask, W, H);

  let M = getRotationMatrix2D(cMov[0], cMov[1], angle, 1.0);
  M[2] += cRef[0] - cMov[0];
  M[5] += cRef[1] - cMov[1];
  let method = `nominal(${-angle})`;

  if (cfg.rigid.ecc_refine) {
    const refined = eccRefineOnDt(refMask, movMask, W, H, M);
    if (refined) {
      M = refined;
      method += '+ecc';
    }
  }

  if (cfg.rigid.feature_refine) {
    const refined = featureRefine(refLuma, movLuma, refMask, movMask, W, H, M, cfg.rigid);
    if (refined) {
      M = refined;
      method += '+feat';
    }
  }

  const thetaDeg = (Math.atan2(M[3], M[0]) * 180) / Math.PI;
  const warpedLuma = warpAffineFloat(movLuma, W, H, M, W, H, 1, true);
  const warpedRgb = warpAffineFloat(movRgb, W, H, M, W, H, 3, true);
  const warpedMask = warpAffineMask(movMask, W, H, M, W, H);

  return { warpedLuma, warpedRgb, warpedMask, thetaDeg, method };
}

/** Lighting-invariant proxy for elastic optical flow: mask distance transform + vein high-pass */
export function buildProxy(
  luma: Float32Array,
  mask: Uint8Array,
  W: number,
  H: number,
  cfg: PipelineConfig['align']['nonrigid']
): Float32Array {
  const P = W * H;
  const kinds = cfg.proxy;
  const parts: Float32Array[] = [];

  if (kinds.includes('mask_dt')) {
    const { dist } = distanceTransform2D(mask, W, H, false);
    let maxD = 0;
    for (let i = 0; i < P; i++) if (dist[i] > maxD) maxD = dist[i];
    const inv = 1.0 / (maxD + 1e-8);
    for (let i = 0; i < P; i++) dist[i] *= inv;
    parts.push(dist);
  }

  if (kinds.includes('veins')) {
    const lp = gaussianBlur2D(luma, W, H, cfg.vein_highpass_sigma);
    const hp = new Float32Array(P);
    for (let i = 0; i < P; i++) {
      hp[i] = mask[i] ? Math.abs(luma[i] - lp[i]) : 0;
    }
    const [hi] = percentilesMasked(hp, mask, [99]);
    const inv = 1.0 / (hi + 1e-8);
    for (let i = 0; i < P; i++) hp[i] = clamp(hp[i] * inv, 0, 1);
    parts.push(hp);
  }

  if (parts.length === 0) {
    const out = new Float32Array(P);
    for (let i = 0; i < P; i++) out[i] = mask[i] ? luma[i] : 0;
    return out;
  }

  if (parts.length === 1) return parts[0];
  const out = new Float32Array(P);
  const invN = 1.0 / parts.length;
  for (let i = 0; i < P; i++) {
    let s = 0;
    for (let k = 0; k < parts.length; k++) s += parts[k][i];
    out[i] = s * invN;
  }
  return out;
}

/**
 * Coarse-to-fine dense optical flow (inverse patch search + variational Lucas-Kanade / SOR refinement,
 * matching DISOpticalFlow behavior on lighting-invariant proxy images).
 * Estimates flow `u, v` such that `mov(x + u, y + v) ≈ ref(x, y)`.
 */
function computeDenseOpticalFlow(
  ref: Float32Array,
  mov: Float32Array,
  W: number,
  H: number
): Float32Array {
  // Build image pyramid down to ~32px
  const levels: { r: Float32Array; m: Float32Array; w: number; h: number }[] = [
    { r: ref, m: mov, w: W, h: H },
  ];
  while (Math.min(levels[levels.length - 1].w, levels[levels.length - 1].h) > 36 && levels.length < 4) {
    const prev = levels[levels.length - 1];
    const nw = Math.max(16, Math.round(prev.w * 0.5));
    const nh = Math.max(16, Math.round(prev.h * 0.5));
    levels.push({
      r: resizeFloat(prev.r, prev.w, prev.h, nw, nh, 1),
      m: resizeFloat(prev.m, prev.w, prev.h, nw, nh, 1),
      w: nw,
      h: nh,
    });
  }

  let flow = new Float32Array(levels[levels.length - 1].w * levels[levels.length - 1].h * 2);

  for (let lvl = levels.length - 1; lvl >= 0; lvl--) {
    const { r: curR, m: curM, w: cw, h: ch } = levels[lvl];
    if (lvl < levels.length - 1) {
      const prev = levels[lvl + 1];
      flow = resizeFloat(flow, prev.w, prev.h, cw, ch, 2);
      const sx = cw / prev.w;
      const sy = ch / prev.h;
      for (let i = 0; i < cw * ch; i++) {
        flow[i * 2] *= sx;
        flow[i * 2 + 1] *= sy;
      }
    }

    // 3 outer warping iterations per pyramid level
    const patchR = 3; // 7x7 window for Lucas-Kanade data term
    const alphaSmooth = 0.08; // Variational smoothness weight

    for (let warpIter = 0; warpIter < 3; warpIter++) {
      // Warp curM using current flow + compute spatial gradients
      const warpedM = remapFlowFloat(curM, cw, ch, flow, 1);
      const ix = new Float32Array(cw * ch);
      const iy = new Float32Array(cw * ch);
      const it = new Float32Array(cw * ch);

      for (let y = 1; y < ch - 1; y++) {
        const row = y * cw;
        for (let x = 1; x < cw - 1; x++) {
          const p = row + x;
          // Average ref & warpedM gradients (symmetric optical flow)
          ix[p] = 0.25 * (warpedM[p + 1] - warpedM[p - 1] + curR[p + 1] - curR[p - 1]);
          iy[p] = 0.25 * (warpedM[p + cw] - warpedM[p - cw] + curR[p + cw] - curR[p - cw]);
          it[p] = warpedM[p] - curR[p];
        }
      }

      // Compute local 7x7 structure tensor via separable box sums
      const sxx = gaussianBlur2D(mulArrays(ix, ix), cw, ch, patchR * 0.6);
      const syy = gaussianBlur2D(mulArrays(iy, iy), cw, ch, patchR * 0.6);
      const sxy = gaussianBlur2D(mulArrays(ix, iy), cw, ch, patchR * 0.6);
      const sxt = gaussianBlur2D(mulArrays(ix, it), cw, ch, patchR * 0.6);
      const syt = gaussianBlur2D(mulArrays(iy, it), cw, ch, patchR * 0.6);

      const du = new Float32Array(cw * ch);
      const dv = new Float32Array(cw * ch);

      // 6 Gauss-Seidel variational iterations combining patch LK + membrane smoothness
      for (let gs = 0; gs < 6; gs++) {
        for (let y = 1; y < ch - 1; y++) {
          const row = y * cw;
          for (let x = 1; x < cw - 1; x++) {
            const p = row + x;
            const avgU = 0.25 * (du[p - 1] + du[p + 1] + du[p - cw] + du[p + cw]);
            const avgV = 0.25 * (dv[p - 1] + dv[p + 1] + dv[p - cw] + dv[p + cw]);

            const a11 = sxx[p] + alphaSmooth;
            const a12 = sxy[p];
            const a22 = syy[p] + alphaSmooth;
            const b1 = -sxt[p] + alphaSmooth * avgU;
            const b2 = -syt[p] + alphaSmooth * avgV;

            const det = a11 * a22 - a12 * a12;
            if (det > 1e-10) {
              du[p] = clamp((b1 * a22 - b2 * a12) / det, -3.0, 3.0);
              dv[p] = clamp((a11 * b2 - a12 * b1) / det, -3.0, 3.0);
            }
          }
        }
      }

      for (let i = 0; i < cw * ch; i++) {
        flow[i * 2] += du[i];
        flow[i * 2 + 1] += dv[i];
      }
    }
  }

  return flow;
}

function mulArrays(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = a[i] * b[i];
  return out;
}

export function nonrigidWarp(
  refLuma: Float32Array,
  refMask: Uint8Array,
  movLuma: Float32Array,
  movRgb: Float32Array,
  movMask: Uint8Array,
  W: number,
  H: number,
  cfg: PipelineConfig['align']['nonrigid']
): {
  warpedLuma: Float32Array;
  warpedRgb: Float32Array;
  warpedMask: Uint8Array;
  maxDispPx: number;
} {
  const refProxy = buildProxy(refLuma, refMask, W, H, cfg);
  const movProxy = buildProxy(movLuma, movMask, W, H, cfg);

  const ds = clamp(cfg.flow_downscale, 0.05, 1.0);
  let flow: Float32Array;

  if (ds < 0.999) {
    const sw = Math.max(16, Math.round(W * ds));
    const sh = Math.max(16, Math.round(H * ds));
    const rp = resizeFloat(refProxy, W, H, sw, sh, 1);
    const mp = resizeFloat(movProxy, W, H, sw, sh, 1);
    const flowSmall = computeDenseOpticalFlow(rp, mp, sw, sh);
    flow = resizeFloat(flowSmall, sw, sh, W, H, 2);
    const scaleX = W / sw;
    const scaleY = H / sh;
    for (let i = 0; i < W * H; i++) {
      flow[i * 2] *= scaleX;
      flow[i * 2 + 1] *= scaleY;
    }
  } else {
    flow = computeDenseOpticalFlow(refProxy, movProxy, W, H);
  }

  if (cfg.flow_smooth_sigma > 0) {
    flow = gaussianBlurMulti(flow, W, H, 2, cfg.flow_smooth_sigma);
  }

  const maxW = cfg.max_warp_px;
  let maxDisp = 0;
  for (let i = 0; i < W * H; i++) {
    const dx = flow[i * 2];
    const dy = flow[i * 2 + 1];
    const mag = Math.hypot(dx, dy);
    if (mag > maxDisp) maxDisp = mag;
    flow[i * 2] = clamp(dx, -maxW, maxW);
    flow[i * 2 + 1] = clamp(dy, -maxW, maxW);
  }

  const warpedLuma = remapFlowFloat(movLuma, W, H, flow, 1);
  const warpedRgb = remapFlowFloat(movRgb, W, H, flow, 3);
  const warpedMask = remapFlowMask(movMask, W, H, flow);

  return { warpedLuma, warpedRgb, warpedMask, maxDispPx: maxDisp };
}

export function maskAgreement(
  refMask: Uint8Array,
  warpedMasks: Uint8Array[],
  P: number,
  minValidSamples = 3
): { nsamples: Uint8Array; valid: Uint8Array; perSample: Uint8Array[] } {
  const N = warpedMasks.length;
  const nsamples = new Uint8Array(P);
  const valid = new Uint8Array(P);
  for (let i = 0; i < P; i++) {
    let s = 0;
    for (let k = 0; k < N; k++) if (warpedMasks[k][i]) s++;
    nsamples[i] = s;
    valid[i] = refMask[i] && s >= minValidSamples ? 1 : 0;
  }
  return { nsamples, valid, perSample: warpedMasks };
}

/**
 * 2D 3rd-order polynomial flat-field surface fitted to background (platen) pixels (spec §5.3).
 * Uses subsampled background pixels to fit the 10-term cubic polynomial cleanly & fast.
 */
export function estimateFlatFieldFromBackground(
  luma: Float32Array,
  leafMask: Uint8Array,
  W: number,
  H: number,
  order = 3
): Float32Array {
  const P = W * H;
  // Number of polynomial terms for order 3: (3+1)*(3+2)/2 = 10
  const pairs: [number, number][] = [];
  for (let i = 0; i <= order; i++) {
    for (let j = 0; j <= order - i; j++) {
      pairs.push([i, j]);
    }
  }
  const T = pairs.length;

  // Subsample up to ~12,000 background pixels for normal equations A^T A c = A^T z
  const stride = Math.max(1, Math.floor(Math.sqrt(P / 12000)));
  const AtA = new Float64Array(T * T);
  const Atb = new Float64Array(T);
  const basis = new Float64Array(T);
  let bgSamples = 0;

  for (let y = 0; y < H; y += stride) {
    const yn = y / H - 0.5;
    const row = y * W;
    for (let x = 0; x < W; x += stride) {
      const idx = row + x;
      if (leafMask[idx]) continue;
      const z = luma[idx];
      const xn = x / W - 0.5;
      for (let t = 0; t < T; t++) {
        const [pi, pj] = pairs[t];
        basis[t] = Math.pow(xn, pi) * Math.pow(yn, pj);
      }
      for (let r = 0; r < T; r++) {
        const br = basis[r];
        Atb[r] += br * z;
        for (let c = r; c < T; c++) {
          AtA[r * T + c] += br * basis[c];
        }
      }
      bgSamples++;
    }
  }

  if (bgSamples < T * 2) {
    // Fallback if image has almost no background
    const out = new Float32Array(P).fill(1.0);
    return out;
  }

  for (let r = 0; r < T; r++) {
    AtA[r * T + r] += 1e-6; // tiny Tikhonov regularization
    for (let c = 0; c < r; c++) AtA[r * T + c] = AtA[c * T + r];
  }

  const coef = solveLinearSystem(AtA, Atb, T);

  // Evaluate polynomial on full grid (precompute x^i and y^j tables)
  const xPow: Float64Array[] = [];
  const yPow: Float64Array[] = [];
  for (let p = 0; p <= order; p++) {
    const xp = new Float64Array(W);
    for (let x = 0; x < W; x++) xp[x] = Math.pow(x / W - 0.5, p);
    xPow.push(xp);

    const yp = new Float64Array(H);
    for (let y = 0; y < H; y++) yp[y] = Math.pow(y / H - 0.5, p);
    yPow.push(yp);
  }

  const flat = new Float32Array(P);
  for (let y = 0; y < H; y++) {
    const row = y * W;
    // Collapse y-powers into x-polynomial coefficients for this row!
    const cX = new Float64Array(order + 1);
    for (let t = 0; t < T; t++) {
      const [pi, pj] = pairs[t];
      cX[pi] += coef[t] * yPow[pj][y];
    }
    for (let x = 0; x < W; x++) {
      let val = cX[0];
      for (let pi = 1; pi <= order; pi++) val += cX[pi] * xPow[pi][x];
      flat[row + x] = val < 1e-4 ? 1e-4 : val;
    }
  }

  return flat;
}

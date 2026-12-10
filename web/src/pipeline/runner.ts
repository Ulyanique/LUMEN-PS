/**
 * Full LUMEN-PS reconstruction orchestrator (`runPipeline`), running 100% in JavaScript/TypeScript
 * inside a Web Worker. Supports single-object and multi-object square texture-atlas modes.
 */
import {
  estimateFlatFieldFromBackground,
  maskAgreement,
  nonrigidWarp,
  rigidAlign,
  segmentLeaf,
} from './align';
import {
  azimuthForLightSide,
  calibrateFromCorrugated,
  detectLightSide,
  lightSideWarning,
  selfCalibrate,
} from './calibrate';
import { inpaintField, residualRepair } from './cleanup';
import { integrateHeight } from './integrate';
import {
  decodeImageBytesLinear,
  estimateBlackLevel,
  flatFieldCorrectLuma,
  flatFieldCorrectRgb,
  linearToSrgbArray,
  subsurfaceHint,
  toLuminance,
  type LoadedLinearImage,
} from './io';
import { formatLightTable, lightDirections } from './lights';
import {
  clamp,
  fillInvalid,
  gaussianBlur2D,
  morphClose,
  morphDilate,
  morphErode,
  morphOpen,
  percentilesMasked,
  resizeFloat,
} from './math';
import {
  associateObjects,
  cropRgb,
  detectScanObjects,
  nativeCropBox,
  packAtlasMaps,
  renderObjectDetectionPng,
  type RawObjectMaps,
  type ScanDetection,
} from './multiObject';
import { encodeNormal, encodePngFloat, writeOutputs, writeQaOutputs } from './outputs';
import {
  consensusRoughness,
  estimateMicrofacetRoughness,
  retargetBaseline,
  ROUGHNESS_MODELS,
  type MicrofacetModel,
  type RoughnessStats,
} from './roughness';
import { computeColorAlbedo, photometricSolve } from './solve';
import type { OutputFileEntry, PipelineConfig, RunSummary } from './types';

export class CancelledError extends Error {
  constructor() {
    super('Reconstruction cancelled by user.');
    this.name = 'CancelledError';
  }
}

export interface PipelineInputs {
  k0: { name: string; bytes: Uint8Array };
  k1: { name: string; bytes: Uint8Array };
  k2: { name: string; bytes: Uint8Array };
  k3: { name: string; bytes: Uint8Array };
  flat?: { name: string; bytes: Uint8Array } | null;
  calib0?: { name: string; bytes: Uint8Array } | null;
  calib90?: { name: string; bytes: Uint8Array } | null;
}

export interface PipelineRunOutput {
  summary: RunSummary;
  files: OutputFileEntry[];
}

interface InternalSingleResult {
  summary: RunSummary;
  files: OutputFileEntry[];
  rawObjectMaps?: RawObjectMaps;
}

function crop2D(
  arr: Float32Array,
  W: number,
  x0: number,
  x1: number,
  y0: number,
  y1: number,
  channels = 1
): Float32Array<ArrayBuffer> {
  const cw = x1 - x0;
  const ch = y1 - y0;
  const out = new Float32Array(cw * ch * channels);
  for (let y = 0; y < ch; y++) {
    const srcOff = ((y0 + y) * W + x0) * channels;
    const dstOff = y * cw * channels;
    out.set(arr.subarray(srcOff, srcOff + cw * channels), dstOff);
  }
  return out;
}

function cropMask2D(
  arr: Uint8Array,
  W: number,
  x0: number,
  x1: number,
  y0: number,
  y1: number
): Uint8Array<ArrayBuffer> {
  const cw = x1 - x0;
  const ch = y1 - y0;
  const out = new Uint8Array(cw * ch);
  for (let y = 0; y < ch; y++) {
    const srcOff = (y0 + y) * W + x0;
    const dstOff = y * cw;
    out.set(arr.subarray(srcOff, srcOff + cw), dstOff);
  }
  return out;
}

function padToCommonCanvas(
  imgs: { rgb: Float32Array; width: number; height: number }[]
): { rgbStack: Float32Array[]; width: number; height: number } {
  let maxW = 0;
  let maxH = 0;
  for (const im of imgs) {
    if (im.width > maxW) maxW = im.width;
    if (im.height > maxH) maxH = im.height;
  }
  const allSame = imgs.every((im) => im.width === maxW && im.height === maxH);
  if (allSame) {
    return { rgbStack: imgs.map((im) => im.rgb), width: maxW, height: maxH };
  }

  const out: Float32Array[] = [];
  for (const im of imgs) {
    const top = Math.floor((maxH - im.height) / 2);
    const left = Math.floor((maxW - im.width) / 2);
    const canvas = new Float32Array(maxW * maxH * 3);
    for (let y = 0; y < maxH; y++) {
      const sy = clamp(y - top, 0, im.height - 1);
      for (let x = 0; x < maxW; x++) {
        const sx = clamp(x - left, 0, im.width - 1);
        const sOff = (sy * im.width + sx) * 3;
        const dOff = (y * maxW + x) * 3;
        canvas[dOff] = im.rgb[sOff];
        canvas[dOff + 1] = im.rgb[sOff + 1];
        canvas[dOff + 2] = im.rgb[sOff + 2];
      }
    }
    out.push(canvas);
  }
  return { rgbStack: out, width: maxW, height: maxH };
}

function commonContentBbox(
  lumaStack: Float32Array[],
  W: number,
  H: number,
  cfg: PipelineConfig,
  marginFrac = 0.04
): [number, number, number, number] {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  // Coarse 0.25x segmentation for fast ROI detection
  const coarse = Math.min(1.0, 400 / Math.max(W, H));
  const sw = Math.max(16, Math.round(W * coarse));
  const sh = Math.max(16, Math.round(H * coarse));
  const sx = W / sw;
  const sy = H / sh;

  for (const luma of lumaStack) {
    const small = coarse < 0.999 ? resizeFloat(luma, W, H, sw, sh, 1) : luma;
    const mask = segmentLeaf(small, sw, sh, {
      closeRadius: Math.max(1, Math.round(cfg.align.mask.close_radius * coarse)),
      openRadius: Math.max(1, Math.round(cfg.align.mask.open_radius * coarse)),
      keepLargest: cfg.align.mask.keep_largest,
      detectInteriorHoles: cfg.align.mask.detect_interior_holes,
    });
    for (let y = 0; y < sh; y++) {
      const row = y * sw;
      for (let x = 0; x < sw; x++) {
        if (mask[row + x]) {
          if (x * sx < x0) x0 = x * sx;
          if ((x + 1) * sx > x1) x1 = (x + 1) * sx;
          if (y * sy < y0) y0 = y * sy;
          if ((y + 1) * sy > y1) y1 = (y + 1) * sy;
        }
      }
    }
  }

  if (x1 <= x0 || y1 <= y0) return [0, W, 0, H];
  const margin = Math.round(marginFrac * Math.max(W, H));
  return [
    Math.max(0, Math.floor(x0) - margin),
    Math.min(W, Math.ceil(x1) + margin),
    Math.max(0, Math.floor(y0) - margin),
    Math.min(H, Math.ceil(y1) + margin),
  ];
}

function centeredFrame(
  mask: Uint8Array,
  W: number,
  H: number,
  marginFrac = 0.04
): [number, number, number, number] | null {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      if (mask[row + x]) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < minX) return null;
  const bw = maxX - minX + 1;
  const bh = maxY - minY + 1;
  const m = Math.round(marginFrac * Math.max(bw, bh));
  const cx = Math.round((minX + maxX) * 0.5);
  const cy = Math.round((minY + maxY) * 0.5);
  const hw = Math.floor(bw / 2) + m + 1;
  const hh = Math.floor(bh / 2) + m + 1;
  const x0 = Math.max(0, cx - hw);
  const x1 = Math.min(W, cx + hw);
  const y0 = Math.max(0, cy - hh);
  const y1 = Math.min(H, cy + hh);
  if (x0 === 0 && y0 === 0 && x1 === W && y1 === H) return null;
  return [x0, x1, y0, y1];
}

export async function runPipeline(
  cfg: PipelineConfig,
  inputs: PipelineInputs,
  logFn: (line: string) => void = console.log,
  checkCancelled: () => void = () => {}
): Promise<PipelineRunOutput> {
  if (cfg.multi_object.enabled) {
    return runMultiObjectPipeline(cfg, inputs, logFn, checkCancelled);
  }
  const single = await runSingleFromInputs(cfg, inputs, logFn, checkCancelled, false);
  return { summary: single.summary, files: single.files };
}

async function runSingleFromInputs(
  cfg: PipelineConfig,
  inputs: PipelineInputs,
  logFn: (line: string) => void,
  checkCancelled: () => void,
  collectRawMaps: boolean
): Promise<InternalSingleResult> {
  const scale = clamp(cfg.runtime.scale, 0.05, 1.0);
  const isSrgb = cfg.io.input_is_srgb;
  const scanEntries = [inputs.k0, inputs.k1, inputs.k2, inputs.k3];

  logFn(`[compute] Web Worker SIMD/TypedArray engine; scale=${scale.toFixed(2)}`);
  logFn(`[load] 4 scans, scale=${scale}, srgb=${isSrgb}`);

  const loaded: LoadedLinearImage[] = [];
  for (let i = 0; i < 4; i++) {
    checkCancelled();
    const im = await decodeImageBytesLinear(scanEntries[i].bytes, scanEntries[i].name, isSrgb, scale);
    loaded.push(im);
  }

  let flatLoaded: LoadedLinearImage | null = null;
  if (inputs.flat) {
    checkCancelled();
    flatLoaded = await decodeImageBytesLinear(inputs.flat.bytes, inputs.flat.name, isSrgb, scale);
  }

  let calibLoaded: [LoadedLinearImage, LoadedLinearImage] | null = null;
  if (inputs.calib0 && inputs.calib90) {
    checkCancelled();
    const c0 = await decodeImageBytesLinear(inputs.calib0.bytes, inputs.calib0.name, isSrgb, scale);
    const c90 = await decodeImageBytesLinear(inputs.calib90.bytes, inputs.calib90.name, isSrgb, scale);
    calibLoaded = [c0, c90];
  }

  return runSingleLoaded(
    cfg,
    loaded.map((im, i) => ({
      name: scanEntries[i].name,
      rgb: im.rgb,
      width: im.width,
      height: im.height,
      nativeBits: im.nativeBits,
      distinctLevels: im.distinctLevels,
      genuineHighBit: im.genuineHighBit,
    })),
    flatLoaded,
    calibLoaded,
    scale,
    logFn,
    checkCancelled,
    collectRawMaps
  );
}

async function runSingleLoaded(
  cfg: PipelineConfig,
  scans: {
    name: string;
    rgb: Float32Array;
    width: number;
    height: number;
    nativeBits: number;
    distinctLevels: number;
    genuineHighBit: boolean;
  }[],
  flatLoaded: LoadedLinearImage | null,
  calibLoaded: [LoadedLinearImage, LoadedLinearImage] | null,
  effectiveScale: number,
  logFn: (line: string) => void,
  checkCancelled: () => void,
  collectRawMaps: boolean
): Promise<InternalSingleResult> {
  const tStart = performance.now();
  const lw = cfg.io.luma_weights;

  // Normalize variable-size captures to common canvas
  const padded = padToCommonCanvas(scans);
  let rgbStack = padded.rgbStack;
  let W = padded.width;
  let H = padded.height;

  let lumaStack = rgbStack.map((rgb) => toLuminance(rgb, W, H, lw));
  for (let i = 0; i < scans.length; i++) {
    logFn(
      `  scan${i}: ${scans[i].name} (${scans[i].height}x${scans[i].width}) -> (${H}x${W}) native=uint${scans[i].nativeBits} distinct=${scans[i].distinctLevels} genuine_high_bit=${scans[i].genuineHighBit}`
    );
  }

  // Optional auto-ROI crop
  let cropBox: [number, number, number, number] | null = null;
  if (cfg.runtime.auto_crop) {
    const box = commonContentBbox(lumaStack, W, H, cfg);
    if (box[0] > 0 || box[2] > 0 || box[1] < W || box[3] < H) {
      cropBox = box;
      logFn(`[crop] auto-ROI x[${box[0]},${box[1]}] y[${box[2]},${box[3]}]`);
      rgbStack = rgbStack.map((r) => crop2D(r, W, box[0], box[1], box[2], box[3], 3));
      lumaStack = lumaStack.map((l) => crop2D(l, W, box[0], box[1], box[2], box[3], 1));
      W = box[1] - box[0];
      H = box[3] - box[2];
    }
  }
  const P = W * H;

  // Scale morphological radii proportionally when runtime.scale < 1 so physical mask behavior matches full-res
  const maskScale = Math.max(0.35, effectiveScale);
  const maskOpts = {
    closeRadius: Math.max(1, Math.round(cfg.align.mask.close_radius * maskScale)),
    openRadius: Math.max(1, Math.round(cfg.align.mask.open_radius * maskScale)),
    keepLargest: cfg.align.mask.keep_largest,
    detectInteriorHoles: cfg.align.mask.detect_interior_holes,
  };

  checkCancelled();
  const preMasks = lumaStack.map((l) => segmentLeaf(l, W, H, maskOpts));

  // Flat-field & dark correction
  let flats: Float32Array[] | null = null;
  let flatSrc = 'background-fit (no usable blank scan)';
  if (flatLoaded) {
    let fRgb = flatLoaded.rgb;
    let fw = flatLoaded.width;
    let fh = flatLoaded.height;
    if (cropBox && fw >= cropBox[1] && fh >= cropBox[3]) {
      fRgb = crop2D(fRgb, fw, cropBox[0], cropBox[1], cropBox[2], cropBox[3], 3);
      fw = cropBox[1] - cropBox[0];
      fh = cropBox[3] - cropBox[2];
    }
    if (fw === W && fh === H) {
      const fLuma = toLuminance(fRgb, W, H, lw);
      flats = [fLuma, fLuma, fLuma, fLuma];
      flatSrc = 'scan:flat';
    } else {
      logFn(`[flat] blank scan (${fh}x${fw}) does not match capture frame (${H}x${W}); falling back to background fit`);
    }
  }
  if (!flats) {
    flats = lumaStack.map((l, idx) => estimateFlatFieldFromBackground(l, preMasks[idx], W, H, 3));
  }

  const dark =
    cfg.io.black_level === null
      ? estimateBlackLevel(flats[0], cfg.io.black_percentile)
      : cfg.io.black_level;
  logFn(`[flat] source=${flatSrc}  dark=${dark.toFixed(4)}`);

  const ffBlur = cfg.io.flat_field_blur_sigma;
  lumaStack = lumaStack.map((l, i) => flatFieldCorrectLuma(l, flats![i], W, H, dark, ffBlur));
  rgbStack = rgbStack.map((r, i) => flatFieldCorrectRgb(r, flats![i], W, H, dark, ffBlur));

  // Native-frame masks after flat-fielding (saved for light-side penumbra cue)
  const masks = lumaStack.map((l) => segmentLeaf(l, W, H, maskOpts));
  const refLuma = lumaStack[0];
  const refRgb = rgbStack[0];
  const refMask = masks[0];

  // Yield briefly so Worker messages flush to UI
  await Promise.resolve();

  // ---- Stage 4: Rigid alignment ----
  const thetas: number[] = [0.0];
  const alLuma: Float32Array[] = [refLuma];
  const alRgb: Float32Array[] = [refRgb];
  const alMask: Uint8Array[] = [refMask];

  for (let k = 1; k < 4; k++) {
    checkCancelled();
    const res = rigidAlign(refLuma, refMask, lumaStack[k], rgbStack[k], masks[k], W, H, k, cfg.align);
    logFn(`[rigid] scan${k}: theta=${res.thetaDeg >= 0 ? '+' : ''}${res.thetaDeg.toFixed(2)} deg via ${res.method}`);
    thetas.push(res.thetaDeg);
    alLuma.push(res.warpedLuma);
    alRgb.push(res.warpedRgb);
    alMask.push(res.warpedMask);
    await Promise.resolve();
  }

  // ---- Stage 5: Non-rigid proxy optical flow ----
  if (cfg.align.nonrigid.enabled) {
    const scaledNonrigid = {
      ...cfg.align.nonrigid,
      vein_highpass_sigma: Math.max(1.5, cfg.align.nonrigid.vein_highpass_sigma * maskScale),
      max_warp_px: Math.max(15, cfg.align.nonrigid.max_warp_px * effectiveScale),
    };
    for (let k = 1; k < 4; k++) {
      checkCancelled();
      const res = nonrigidWarp(
        refLuma,
        refMask,
        alLuma[k],
        alRgb[k],
        alMask[k],
        W,
        H,
        scaledNonrigid
      );
      logFn(
        `[nonrigid] scan${k}: max_disp=${res.maxDispPx.toFixed(1)}px (clamp ${Math.round(
          scaledNonrigid.max_warp_px
        )})`
      );
      alLuma[k] = res.warpedLuma;
      alRgb[k] = res.warpedRgb;
      alMask[k] = res.warpedMask;
      await Promise.resolve();
    }
  }

  // ---- Stage 6: Mask agreement & sample validity ----
  const { nsamples: rawNsamples, valid: rawValid, perSample } = maskAgreement(
    refMask,
    alMask,
    P,
    cfg.align.mask.min_valid_samples
  );
  let validStack = perSample;
  let nsamples = rawNsamples;

  let refArea = 0;
  let validArea = 0;
  for (let i = 0; i < P; i++) {
    if (refMask[i]) refArea++;
    if (rawValid[i]) validArea++;
  }
  logFn(
    `[valid] ${validArea} pixels valid (${((100 * validArea) / Math.max(1, refArea)).toFixed(1)}% of specimen)`
  );

  // ---- Stage 7: Light calibration ----
  checkCancelled();
  const lightSideMode = cfg.light.side;
  const seedSide = lightSideMode === 'auto' ? 'left' : lightSideMode;
  const azSeed = azimuthForLightSide(seedSide, cfg.light.az0_deg);

  let fittedAz0 = azSeed;
  let el = cfg.light.el_deg;
  let lightSource = 'config';

  if (calibLoaded) {
    const [c0] = calibLoaded;
    const l0 = toLuminance(c0.rgb, c0.width, c0.height, lw);
    let m0 = segmentLeaf(l0, c0.width, c0.height, maskOpts);
    let sumM = 0;
    for (let i = 0; i < m0.length; i++) sumM += m0[i];
    if (sumM / m0.length < 0.05) {
      m0 = new Uint8Array(c0.width * c0.height).fill(1);
    }
    const cal = calibrateFromCorrugated(l0, m0, c0.width, c0.height);
    fittedAz0 = cal.az0;
    el = cal.el;
    lightSource = `cardboard(err=${cal.err.toFixed(4)})`;
    logFn(`[calib] corrugated cardboard fit: az0=${fittedAz0.toFixed(1)} el=${el.toFixed(2)}`);
  } else if (cfg.light.source === 'config') {
    logFn(`[calib] using config az0=${azSeed.toFixed(1)} el=${el.toFixed(1)}`);
  } else {
    logFn('[calib] self-calibrating (Method B, all-samples) on downscaled stack...');
    await Promise.resolve();
    const calFactor = Math.min(0.25, 220 / Math.max(W, H));
    const cw = Math.max(16, Math.round(W * calFactor));
    const ch = Math.max(16, Math.round(H * calFactor));
    const dsI = alLuma.map((img) => resizeFloat(img, W, H, cw, ch, 1));
    const dsV = validStack.map((vm) => {
      const vf = new Float32Array(P);
      for (let i = 0; i < P; i++) vf[i] = vm[i];
      const rf = resizeFloat(vf, W, H, cw, ch, 1);
      const u = new Uint8Array(cw * ch);
      for (let i = 0; i < cw * ch; i++) u[i] = rf[i] > 0.5 ? 1 : 0;
      return u;
    });
    const cal = selfCalibrate(dsI, thetas, dsV, cw, ch, {
      az0Seed: azSeed,
      elSeed: cfg.light.el_deg,
      rejection: 'none',
      minSurviving: cfg.solve.min_surviving,
    });
    fittedAz0 = cal.az0;
    el = cal.el;
    lightSource = `selfcal(res=${cal.residual.toFixed(4)})`;
    logFn(`[calib] final: az0=${fittedAz0.toFixed(2)} deg, el=${el.toFixed(2)} deg (${lightSource})`);
  }

  checkCancelled();
  let az0 = azimuthForLightSide(seedSide, fittedAz0);
  let L = lightDirections(az0, el, thetas);

  // ---- Stage 8: Photometric solve ----
  let solveOut = photometricSolve(alLuma, L, W, H, {
    validStack,
    rejection: cfg.solve.rejection,
    minSurviving: cfg.solve.min_surviving,
    ridgeLambda: cfg.solve.ridge_lambda,
  });

  // Resolve 180-degree scanner light-side ambiguity
  const nativeLumas = lumaStack.map((d) => ({ data: d, width: W, height: H }));
  const nativeMasks = masks.map((d) => ({ data: d, width: W, height: H }));

  let lightSide: 'left' | 'right';
  let lightSideConfidence: number;
  let lightSideSuggested: 'left' | 'right';
  let lightSideDetConf: number;
  let lightSideInfo: unknown;

  if (lightSideMode === 'auto') {
    const det = detectLightSide(nativeLumas, nativeMasks, solveOut.normal, solveOut.valid, W, H);
    lightSide = det.side;
    lightSideConfidence = det.confidence;
    lightSideSuggested = det.side;
    lightSideDetConf = det.confidence;
    lightSideInfo = det.info;

    const resolvedAz0 = azimuthForLightSide(lightSide, fittedAz0);
    const angDiff = Math.abs((((resolvedAz0 - az0 + 180) % 360) + 360) % 360 - 180);
    if (angDiff > 90) {
      for (let i = 0; i < P; i++) {
        solveOut.normal[i * 3] = -solveOut.normal[i * 3];
        solveOut.normal[i * 3 + 1] = -solveOut.normal[i * 3 + 1];
      }
    }
    az0 = resolvedAz0;
    L = lightDirections(az0, el, thetas);
    logFn(
      `[light-side] auto -> ${lightSide} (confidence=${lightSideConfidence.toFixed(
        2
      )}, top-shadow=${det.info.top_shadow.toFixed(4)}, bottom-shadow=${det.info.bottom_shadow.toFixed(
        4
      )}, relief-skew=${det.info.relief_skew >= 0 ? '+' : ''}${det.info.relief_skew.toFixed(
        3
      )}, ${det.info.reason})`
    );
  } else {
    lightSide = lightSideMode;
    lightSideConfidence = 1.0;
    const evNormal = new Float32Array(solveOut.normal);
    if (lightSide === 'right') {
      for (let i = 0; i < P; i++) {
        evNormal[i * 3] = -evNormal[i * 3];
        evNormal[i * 3 + 1] = -evNormal[i * 3 + 1];
      }
    }
    const det = detectLightSide(nativeLumas, nativeMasks, evNormal, solveOut.valid, W, H);
    lightSideSuggested = det.side;
    lightSideDetConf = det.confidence;
    lightSideInfo = det.info;
    logFn(
      `[light-side] manual -> ${lightSide}; ensemble suggests ${lightSideSuggested} (confidence=${lightSideDetConf.toFixed(
        2
      )})`
    );
  }

  const sideWarning = lightSideWarning(
    lightSideMode,
    lightSide,
    lightSideSuggested,
    lightSideDetConf
  );
  if (sideWarning) {
    logFn(`[light-side warning] ${sideWarning}`);
  }
  logFn(formatLightTable(L, thetas, az0, el));

  let solvedCount = 0;
  for (let i = 0; i < P; i++) if (solveOut.valid[i]) solvedCount++;
  logFn(`[solve] rejection=${cfg.solve.rejection} -> ${solvedCount} solved pixels`);
  await Promise.resolve();

  // ---- Stage 8.5: Misregistration selective repair ----
  let repairMap: Uint8Array | null = null;
  let misregFill: Uint8Array | null = null;
  if (cfg.solve.misreg.enabled) {
    checkCancelled();
    const mcfg = cfg.solve.misreg;
    const rep = residualRepair(alLuma, L, solveOut, W, H, {
      validStack,
      flushDeg: mcfg.flush_deg,
      hardRel: mcfg.hard_rel,
      improveDeg: mcfg.improve_deg,
      fillFlushDeg: mcfg.fill_flush_deg,
      fillRel: mcfg.fill_rel,
      refSigma: Math.max(1.5, mcfg.ref_sigma * maskScale),
      albedoFloor: mcfg.albedo_floor,
      minSurviving: cfg.solve.min_surviving,
      ridgeLambda: cfg.solve.ridge_lambda,
    });
    solveOut = rep.out;
    let fillMask = rep.fill;

    let anyFill = false;
    for (let i = 0; i < P; i++) if (fillMask[i]) { anyFill = true; break; }
    if (anyFill) {
      if (mcfg.fill_dilate_px > 0) {
        const dil = morphDilate(fillMask, W, H, mcfg.fill_dilate_px);
        fillMask = new Uint8Array(P);
        for (let i = 0; i < P; i++) fillMask[i] = dil[i] && solveOut.valid[i] ? 1 : 0;
      }
      const inpN = inpaintField(solveOut.normal, fillMask, W, H, 3);
      for (let i = 0; i < P; i++) {
        const nrm = Math.max(1e-8, Math.hypot(inpN[i * 3], inpN[i * 3 + 1], inpN[i * 3 + 2]));
        solveOut.normal[i * 3] = inpN[i * 3] / nrm;
        solveOut.normal[i * 3 + 1] = inpN[i * 3 + 1] / nrm;
        solveOut.normal[i * 3 + 2] = inpN[i * 3 + 2] / nrm;
      }
    }

    misregFill = fillMask;
    repairMap = new Uint8Array(P);
    let repCnt = 0;
    let fillCnt = 0;
    for (let i = 0; i < P; i++) {
      if (rep.repaired[i]) {
        repairMap[i] = 128;
        repCnt++;
      }
      if (fillMask[i]) {
        repairMap[i] = 255;
        fillCnt++;
      }
    }
    logFn(
      `[misreg] repaired=${repCnt}px inpainted=${fillCnt}px (${(
        (100 * (repCnt + fillCnt)) /
        Math.max(1, solvedCount)
      ).toFixed(2)}% of specimen)`
    );
  }

  let normal = solveOut.normal;
  let albedoScalar = solveOut.albedo;
  const valid = solveOut.valid;
  nsamples = solveOut.nsamples;
  let weights = solveOut.weights;

  // ---- Stage 9: Color albedo + Edge trim & silhouette cleanup ----
  checkCancelled();
  let albedoRgb = computeColorAlbedo(alRgb, normal, L, weights, P);
  if (misregFill) {
    let anyFill = false;
    for (let i = 0; i < P; i++) if (misregFill[i]) { anyFill = true; break; }
    if (anyFill) {
      albedoRgb = inpaintField(albedoRgb, misregFill, W, H, 3);
    }
  }

  const trimPx = Math.max(0, Math.round(cfg.output.edge.trim_px * maskScale));
  const smoothPx = Math.max(0, Math.round(cfg.output.edge.smooth_px * maskScale));
  const padPx = Math.max(0, Math.round(cfg.output.edge.pad_px * maskScale));

  let solvedMask = new Uint8Array(P);
  for (let i = 0; i < P; i++) solvedMask[i] = refMask[i] && valid[i] ? 1 : 0;

  let core = solvedMask;
  if (trimPx > 0) {
    const eroded = morphErode(solvedMask, W, H, trimPx);
    // Keep eroded core if non-empty
    let anyCore = false;
    for (let i = 0; i < P; i++) if (eroded[i]) { anyCore = true; break; }
    if (anyCore) core = eroded;
  }
  if (smoothPx > 0) {
    const closed = morphClose(core, W, H, smoothPx);
    const opened = morphOpen(closed, W, H, smoothPx);
    let anyOpen = false;
    for (let i = 0; i < P; i++) if (opened[i]) { anyOpen = true; break; }
    if (anyOpen) core = opened;
  }

  let fillRegion = core;
  if (padPx > 0) {
    fillRegion = morphDilate(core, W, H, padPx);
  }

  normal = fillInvalid(normal, solvedMask, fillRegion, W, H, 3);
  albedoRgb = fillInvalid(albedoRgb, solvedMask, fillRegion, W, H, 3);
  for (let i = 0; i < P; i++) {
    const nrm = Math.hypot(normal[i * 3], normal[i * 3 + 1], normal[i * 3 + 2]);
    if (nrm > 1e-8) {
      normal[i * 3] /= nrm;
      normal[i * 3 + 1] /= nrm;
      normal[i * 3 + 2] /= nrm;
    }
  }

  let outValid = fillRegion;
  let qaValid = solvedMask;

  let alpha: Float32Array | null = null;
  if (cfg.output.alpha.enabled) {
    alpha = new Float32Array(P);
    for (let i = 0; i < P; i++) alpha[i] = core[i] ? 1.0 : 0.0;
    if (cfg.output.alpha.feather_px > 0) {
      alpha = gaussianBlur2D(alpha, W, H, cfg.output.alpha.feather_px * maskScale);
    }
  }

  let coreSum = 0;
  let solvedSum = 0;
  for (let i = 0; i < P; i++) {
    if (core[i]) coreSum++;
    if (solvedMask[i]) solvedSum++;
  }
  logFn(
    `[edge] trim=${trimPx}px pad=${padPx}px  core=${coreSum}px solved=${solvedSum}px  alpha=${
      alpha ? 'on' : 'off'
    }`
  );

  // ---- Stage 9.5: Centered framing ----
  let IStack = alLuma;
  let finalRgb0 = alRgb[0];

  if (cfg.runtime.auto_crop) {
    const frame = centeredFrame(coreSum > 0 ? core : solvedMask, W, H);
    if (frame) {
      const [x0, x1, y0, y1] = frame;
      const nw = x1 - x0;
      const nh = y1 - y0;
      const np = nw * nh;

      normal = crop2D(normal, W, x0, x1, y0, y1, 3);
      albedoRgb = crop2D(albedoRgb, W, x0, x1, y0, y1, 3);
      albedoScalar = crop2D(albedoScalar, W, x0, x1, y0, y1, 1);
      core = cropMask2D(core, W, x0, x1, y0, y1);
      outValid = cropMask2D(outValid, W, x0, x1, y0, y1);
      qaValid = cropMask2D(qaValid, W, x0, x1, y0, y1);
      nsamples = cropMask2D(nsamples, W, x0, x1, y0, y1);
      IStack = IStack.map((arr) => crop2D(arr, W, x0, x1, y0, y1, 1));
      finalRgb0 = crop2D(finalRgb0, W, x0, x1, y0, y1, 3);
      validStack = validStack.map((arr) => cropMask2D(arr, W, x0, x1, y0, y1));

      const newW = new Float32Array(4 * np);
      for (let k = 0; k < 4; k++) {
        const sub = crop2D(weights.subarray(k * P, (k + 1) * P), W, x0, x1, y0, y1, 1);
        newW.set(sub, k * np);
      }
      weights = newW;

      if (alpha) alpha = crop2D(alpha, W, x0, x1, y0, y1, 1);
      if (repairMap) repairMap = cropMask2D(repairMap, W, x0, x1, y0, y1);

      W = nw;
      H = nh;
      logFn(`[frame] centered crop -> ${W}x${H} (x[${x0},${x1}] y[${y0},${y1}])`);
    }
  }

  const finalP = W * H;

  // ---- Stage 10: Roughness recovery ----
  const roughnessOutputs: Record<string, Float32Array> = {};
  const roughnessStats: Record<string, RoughnessStats> = {};
  const extraQaFiles: OutputFileEntry[] = [];

  if (cfg.roughness.enabled) {
    checkCancelled();
    await Promise.resolve();
    const rcfg = cfg.roughness;
    const requested = rcfg.method;
    const models: MicrofacetModel[] =
      requested === 'compare' ? ROUGHNESS_MODELS : [requested as MicrofacetModel];

    const estScale = clamp(rcfg.estimation_scale, 0.1, 1.0);
    let fitW = W;
    let fitH = H;
    let fitI = IStack;
    let fitN = normal;
    let fitCore = core;
    let fitSampleValid = validStack;

    if (estScale < 0.999) {
      fitW = Math.max(8, Math.round(W * estScale));
      fitH = Math.max(8, Math.round(H * estScale));
      fitI = IStack.map((img) => resizeFloat(img, W, H, fitW, fitH, 1));
      fitN = resizeFloat(normal, W, H, fitW, fitH, 3);
      for (let i = 0; i < fitW * fitH; i++) {
        const m = Math.max(1e-8, Math.hypot(fitN[i * 3], fitN[i * 3 + 1], fitN[i * 3 + 2]));
        fitN[i * 3] /= m;
        fitN[i * 3 + 1] /= m;
        fitN[i * 3 + 2] /= m;
      }
      const cf = new Float32Array(finalP);
      for (let i = 0; i < finalP; i++) cf[i] = core[i];
      const rcf = resizeFloat(cf, W, H, fitW, fitH, 1);
      fitCore = new Uint8Array(fitW * fitH);
      for (let i = 0; i < fitW * fitH; i++) fitCore[i] = rcf[i] > 0.98 ? 1 : 0;

      fitSampleValid = validStack.map((vm) => {
        const vf = new Float32Array(finalP);
        for (let i = 0; i < finalP; i++) vf[i] = vm[i];
        const rvf = resizeFloat(vf, W, H, fitW, fitH, 1);
        const u = new Uint8Array(fitW * fitH);
        for (let i = 0; i < fitW * fitH; i++) u[i] = rvf[i] > 0.98 ? 1 : 0;
        return u;
      });
      logFn(`[roughness] pooled estimation grid ${fitW}x${fitH} (${estScale.toFixed(2)}x output)`);
    }

    const fitSigma = rcfg.spatial_sigma * effectiveScale * estScale;
    const baseline = rcfg.baseline;
    const recovered: Record<string, Float32Array> = {};

    for (const model of models) {
      checkCancelled();
      const est = estimateMicrofacetRoughness(fitI, fitN, L, fitCore, fitW, fitH, {
        sampleValid: fitSampleValid,
        model,
        minRoughness: rcfg.min_roughness,
        maxRoughness: rcfg.max_roughness,
        candidates: rcfg.candidates,
        saturation: rcfg.saturation,
        minNDotL: rcfg.min_n_dot_l,
        noiseFloor: rcfg.noise_floor,
      });

      const ret = retargetBaseline(est.raw, est.confidence, fitCore, fitW, fitH, baseline, {
        statistic: rcfg.baseline_statistic,
        detailStrength: rcfg.detail_strength,
        maxDeviation: rcfg.max_deviation,
        spatialSigma: fitSigma,
        geometryGuide: fitN,
        geometrySigma: rcfg.geometry_sigma,
        minConfidence: rcfg.min_confidence,
        minSupportFraction: rcfg.min_support_fraction,
        minRoughness: rcfg.min_roughness,
        maxRoughness: rcfg.max_roughness,
      });

      let mappedFull = ret.map;
      if (estScale < 0.999) {
        mappedFull = resizeFloat(ret.map, fitW, fitH, W, H, 1);
        const lo = Math.max(rcfg.min_roughness, baseline - rcfg.max_deviation);
        const hi = Math.min(rcfg.max_roughness, baseline + rcfg.max_deviation);
        for (let i = 0; i < finalP; i++) mappedFull[i] = clamp(mappedFull[i], lo, hi);
      }

      recovered[model] = fillInvalid(mappedFull, core, outValid, W, H, 1);
      roughnessStats[model] = ret.stats;
      logFn(
        `[roughness] ${model}: baseline=${baseline.toFixed(3)} source=${
          ret.stats.source_center !== null ? ret.stats.source_center.toFixed(3) : 'none'
        } p01..p99=${ret.stats.output_p01.toFixed(3)}..${ret.stats.output_p99.toFixed(
          3
        )} trusted=${(100 * ret.stats.trusted_fraction).toFixed(1)}%`
      );

      if (rcfg.write_raw_qa) {
        let rawQa = new Float32Array(fitW * fitH);
        let confQa = new Float32Array(fitW * fitH);
        for (let i = 0; i < fitW * fitH; i++) {
          rawQa[i] = fitCore[i] && Number.isFinite(est.raw[i]) ? est.raw[i] : baseline;
          confQa[i] = fitCore[i] ? est.confidence[i] : 0;
        }
        if (estScale < 0.999) {
          rawQa = resizeFloat(rawQa, fitW, fitH, W, H, 1);
          confQa = resizeFloat(confQa, fitW, fitH, W, H, 1);
        }
        const rawPng = encodePngFloat(rawQa, W, H, 1, rcfg.bits);
        const confPng = encodePngFloat(confQa, W, H, 1, 8);
        extraQaFiles.push({
          name: `qa/roughness_${model}_raw.png`,
          kind: 'png',
          bytes: rawPng.byteLength,
          width: W,
          height: H,
          bits: rcfg.bits,
          data: rawPng,
          previewData: rcfg.bits === 16 ? encodePngFloat(rawQa, W, H, 1, 8) : undefined,
        });
        extraQaFiles.push({
          name: `qa/roughness_${model}_confidence.png`,
          kind: 'png',
          bytes: confPng.byteLength,
          width: W,
          height: H,
          bits: 8,
          data: confPng,
        });
      }
      await Promise.resolve();
    }

    if (requested === 'compare') {
      const { consensus, agreement } = consensusRoughness(
        models.map((m) => recovered[m]),
        finalP,
        baseline,
        {
          agreementScale: rcfg.consensus_agreement,
          maxDeviation: rcfg.max_deviation,
          minRoughness: rcfg.min_roughness,
          maxRoughness: rcfg.max_roughness,
        }
      );
      const [q01, , q99] = percentilesMasked(consensus, core, [1, 50, 99]);
      roughnessOutputs['roughness.png'] = consensus;
      roughnessOutputs['roughness_consensus.png'] = consensus;
      for (const model of models) {
        roughnessOutputs[`roughness_${model}.png`] = recovered[model];
      }

      const agrMasked = new Float32Array(finalP);
      const dev = Math.max(rcfg.max_deviation, 1e-6);
      const detailPrev = new Float32Array(finalP);
      for (let i = 0; i < finalP; i++) {
        agrMasked[i] = core[i] ? agreement[i] : 0;
        detailPrev[i] = core[i] ? clamp(0.5 + (consensus[i] - baseline) / (2.0 * dev), 0, 1) : 0;
      }
      const agrPng = encodePngFloat(agrMasked, W, H, 1, 8);
      const detPng = encodePngFloat(detailPrev, W, H, 1, 8);
      extraQaFiles.push({
        name: 'qa/roughness_model_agreement.png',
        kind: 'png',
        bytes: agrPng.byteLength,
        width: W,
        height: H,
        bits: 8,
        data: agrPng,
      });
      extraQaFiles.push({
        name: 'qa/roughness_detail_preview.png',
        kind: 'png',
        bytes: detPng.byteLength,
        width: W,
        height: H,
        bits: 8,
        data: detPng,
      });
      logFn(`[roughness] consensus: p01..p99=${q01.toFixed(3)}..${q99.toFixed(3)}`);
    } else {
      roughnessOutputs['roughness.png'] = recovered[requested];
    }
  }

  // ---- Stage 10.5: Height integration (Frankot-Chellappa FFT) ----
  let heightMap: Float32Array | null = null;
  if (cfg.integrate.enabled) {
    checkCancelled();
    await Promise.resolve();
    heightMap = integrateHeight(
      normal,
      W,
      H,
      core,
      cfg.integrate.highpass_sigma > 0 ? cfg.integrate.highpass_sigma * maskScale : 0
    );
    logFn('[integrate] Frankot-Chellappa height computed');
  }

  // ---- Stage 11: Outputs + QA ----
  checkCancelled();
  const materialFiles = writeOutputs({
    normal,
    albedoRgb,
    valid: outValid,
    W,
    H,
    height: heightMap,
    alpha,
    normalBits: cfg.output.normal_bits,
    albedoLinear: cfg.output.albedo_linear,
    albedoSrgb: cfg.output.albedo_srgb,
    roughness: roughnessOutputs,
    roughnessBits: cfg.roughness.bits,
  });

  for (const f of materialFiles) {
    logFn(`[out] ${f.name}`);
  }

  const sub = subsurfaceHint(finalRgb0, W, H);
  const qaBundle = writeQaOutputs({
    IStack,
    normal,
    albedoScalar,
    L,
    valid: qaValid,
    nsamples,
    W,
    H,
    thetas,
    az0,
    el,
    subsurface: sub,
    weights,
    repair: repairMap,
    extraQaFiles,
    extraText: [
      `light_source=${lightSource}  fitted_az0=${fittedAz0.toFixed(3)}  light_side_mode=${lightSideMode}  light_side=${lightSide}  light_side_confidence=${lightSideConfidence.toFixed(3)}`,
      `light_side_suggested=${lightSideSuggested}  light_side_detection_confidence=${lightSideDetConf.toFixed(3)}`,
      `light_side_info=${JSON.stringify(lightSideInfo)}`,
      `light_side_warning=${sideWarning ?? 'none'}`,
      `flat=${flatSrc}`,
    ].join('\n'),
  });

  logFn(
    `[qa] residual means: [${qaBundle.stats.map((s) => s.mean.toFixed(4)).join(', ')}] -> qa/`
  );
  logFn('[done] reconstruction complete');

  let outValidPx = 0;
  for (let i = 0; i < finalP; i++) if (outValid[i]) outValidPx++;

  // Optional raw maps for multi-object atlas packing
  let rawObjectMaps: RawObjectMaps | undefined;
  if (collectRawMaps) {
    const floatMaps = new Map<string, { data: Float32Array; channels: 1 | 3 | 4; bits: 8 | 16 }>();
    const nGl = encodeNormal(normal, outValid, finalP, false);
    const nDx = encodeNormal(normal, outValid, finalP, true);
    floatMaps.set('normal_gl.png', { data: nGl, channels: 3, bits: cfg.output.normal_bits });
    floatMaps.set('normal_dx.png', { data: nDx, channels: 3, bits: cfg.output.normal_bits });

    const albLin = new Float32Array(finalP * 3);
    for (let i = 0; i < finalP * 3; i++) albLin[i] = clamp(albedoRgb[i], 0, 1);
    const albSrgb = linearToSrgbArray(albLin);
    if (cfg.output.albedo_linear) {
      floatMaps.set('albedo.png', { data: albLin, channels: 3, bits: 16 });
    }
    if (cfg.output.albedo_srgb) {
      floatMaps.set('albedo_srgb.png', { data: albSrgb, channels: 3, bits: 8 });
    }
    if (alpha) {
      floatMaps.set('alpha.png', { data: alpha, channels: 1, bits: 8 });
      const albRgba = new Float32Array(finalP * 4);
      const nGlRgba = new Float32Array(finalP * 4);
      for (let i = 0; i < finalP; i++) {
        albRgba[i * 4] = albSrgb[i * 3];
        albRgba[i * 4 + 1] = albSrgb[i * 3 + 1];
        albRgba[i * 4 + 2] = albSrgb[i * 3 + 2];
        albRgba[i * 4 + 3] = alpha[i];
        nGlRgba[i * 4] = nGl[i * 3];
        nGlRgba[i * 4 + 1] = nGl[i * 3 + 1];
        nGlRgba[i * 4 + 2] = nGl[i * 3 + 2];
        nGlRgba[i * 4 + 3] = alpha[i];
      }
      floatMaps.set('albedo_srgb_rgba.png', { data: albRgba, channels: 4, bits: 8 });
      floatMaps.set('normal_gl_rgba.png', { data: nGlRgba, channels: 4, bits: 8 });
    }
    if (heightMap) {
      const [lo, hi] = percentilesMasked(heightMap, outValid, [1, 99]);
      const inv = 1.0 / Math.max(hi - lo, 1e-8);
      const hn = new Float32Array(finalP);
      for (let i = 0; i < finalP; i++) hn[i] = outValid[i] ? clamp((heightMap[i] - lo) * inv, 0, 1) : 0;
      floatMaps.set('height.png', { data: hn, channels: 1, bits: 16 });
    }
    for (const [rName, rArr] of Object.entries(roughnessOutputs)) {
      floatMaps.set(rName, { data: rArr, channels: 1, bits: cfg.roughness.bits });
    }
    floatMaps.set('qa/normal_preview.png', { data: nGl, channels: 3, bits: 8 });
    rawObjectMaps = { width: W, height: H, floatMaps };
  }

  return {
    summary: {
      az0,
      el,
      thetas,
      residual_means: qaBundle.stats.map((s) => s.mean),
      residual: qaBundle.stats,
      valid_px: outValidPx,
      width: W,
      height: H,
      light_side: lightSide,
      light_side_mode: lightSideMode,
      light_side_confidence: lightSideConfidence,
      light_side_suggested: lightSideSuggested,
      light_side_warning: sideWarning,
      duration_ms: Math.round(performance.now() - tStart),
    },
    files: [...materialFiles, ...qaBundle.files],
    rawObjectMaps,
  };
}

async function runMultiObjectPipeline(
  cfg: PipelineConfig,
  inputs: PipelineInputs,
  logFn: (line: string) => void,
  checkCancelled: () => void
): Promise<PipelineRunOutput> {
  const tStart = performance.now();
  const scale = clamp(cfg.runtime.scale, 0.05, 1.0);
  const isSrgb = cfg.io.input_is_srgb;
  const scanEntries = [inputs.k0, inputs.k1, inputs.k2, inputs.k3];

  logFn('[objects] detecting separate subjects in all four scans...');
  const detections: ScanDetection[] = [];
  for (let i = 0; i < 4; i++) {
    checkCancelled();
    const loaded = await decodeImageBytesLinear(scanEntries[i].bytes, scanEntries[i].name, isSrgb, scale);
    const det = detectScanObjects(loaded.rgb, loaded.width, loaded.height, cfg);
    detections.push(det);
    logFn(`[objects] scan${i}: ${det.components.length} objects detected`);
  }

  const { tracks, costsByScan } = associateObjects(
    detections,
    cfg.multi_object.max_match_cost
  );
  const detectionPreviewFile = renderObjectDetectionPng(detections[0]);
  logFn(`[objects] associated ${tracks.length} objects across every rotation`);

  const margin = cfg.multi_object.crop_margin_fraction;
  const cropBoxes: [number, number, number, number][][] = tracks.map(() => []);

  for (let sIdx = 0; sIdx < 4; sIdx++) {
    for (let oIdx = 0; oIdx < tracks.length; oIdx++) {
      cropBoxes[oIdx].push(nativeCropBox(detections[sIdx], tracks[oIdx][sIdx], margin));
    }
  }

  // Reconstruct largest object first when light.side === 'auto', then lock light side
  const requestedSide = cfg.light.side;
  const order = Array.from({ length: tracks.length }, (_, i) => i);
  if (requestedSide === 'auto') {
    let largestIdx = 0;
    for (let i = 1; i < order.length; i++) {
      if (tracks[i][0].area > tracks[largestIdx][0].area) largestIdx = i;
    }
    order.splice(order.indexOf(largestIdx), 1);
    order.unshift(largestIdx);
  }

  const objectCfg: PipelineConfig = structuredClone(cfg);
  objectCfg.multi_object.enabled = false;
  objectCfg.align.mask.keep_largest = true;
  objectCfg.runtime.auto_crop = true;

  const objResults = new Array<InternalSingleResult>(tracks.length);

  let calibLoaded: [LoadedLinearImage, LoadedLinearImage] | null = null;
  if (inputs.calib0 && inputs.calib90) {
    const c0 = await decodeImageBytesLinear(inputs.calib0.bytes, inputs.calib0.name, isSrgb, scale);
    const c90 = await decodeImageBytesLinear(inputs.calib90.bytes, inputs.calib90.name, isSrgb, scale);
    calibLoaded = [c0, c90];
  }

  for (let seq = 0; seq < order.length; seq++) {
    checkCancelled();
    const oIdx = order[seq];
    const num = oIdx + 1;
    logFn(
      `[objects] reconstructing object ${seq + 1}/${tracks.length}` +
        (seq !== oIdx ? ` (atlas cell ${num})` : '')
    );

    const croppedScans = [0, 1, 2, 3].map((k) => {
      const c = cropRgb(detections[k].rgb, detections[k].width, cropBoxes[oIdx][k]);
      return {
        name: `obj${num}_k${k}`,
        rgb: c.rgb,
        width: c.width,
        height: c.height,
        nativeBits: 8,
        distinctLevels: 256,
        genuineHighBit: false,
      };
    });

    const padNum = String(num).padStart(2, '0');
    const res = await runSingleLoaded(
      objectCfg,
      croppedScans,
      null,
      calibLoaded,
      scale,
      (line) => logFn(`[object ${padNum}] ${line}`),
      checkCancelled,
      true
    );
    objResults[oIdx] = res;

    if (seq === 0 && requestedSide === 'auto') {
      objectCfg.light.side = res.summary.light_side;
    }
  }

  checkCancelled();
  const atlas = packAtlasMaps(
    objResults.map((r) => r.rawObjectMaps!),
    cfg.multi_object.atlas_size,
    cfg.multi_object.gutter_fraction,
    cfg.roughness.baseline
  );

  logFn(
    `[atlas] packed ${tracks.length} objects into ${cfg.multi_object.atlas_size}x${cfg.multi_object.atlas_size} maps (${atlas.columns} columns)`
  );

  const manifest = {
    version: 1,
    object_count: tracks.length,
    atlas: {
      size: cfg.multi_object.atlas_size,
      columns: atlas.columns,
      rows: atlas.rows,
      placements: atlas.placements,
      files: atlas.files.map((f) => f.name),
    },
    tracks: tracks.map((_, idx) => ({
      object: idx + 1,
      crop_boxes: cropBoxes[idx],
      match_costs: [0, 1, 2, 3].map((s) => Number(costsByScan[s][idx].toFixed(4))),
    })),
  };

  const manifestBytes = new TextEncoder().encode(JSON.stringify(manifest, null, 2));
  const reportLines = [
    `multi-object atlas: ${tracks.length} objects`,
    `atlas: ${cfg.multi_object.atlas_size}x${cfg.multi_object.atlas_size}  grid=${atlas.columns}x${atlas.rows}`,
    'association cost by object (scan0, scan1, scan2, scan3):',
    ...manifest.tracks.map(
      (t) => `  object ${String(t.object).padStart(2, '0')}: [${t.match_costs.join(', ')}]`
    ),
  ];
  const reportBytes = new TextEncoder().encode(reportLines.join('\n'));

  const files: OutputFileEntry[] = [
    ...atlas.files,
    detectionPreviewFile,
    {
      name: 'qa/report.txt',
      kind: 'txt',
      bytes: reportBytes.byteLength,
      data: reportBytes,
    },
    {
      name: 'multi_object_manifest.json',
      kind: 'json',
      bytes: manifestBytes.byteLength,
      data: manifestBytes,
    },
  ];

  const residual = [0, 1, 2, 3].map((sIdx) => {
    const samples = objResults.map((r) => r.summary.residual[sIdx]);
    return {
      scan: sIdx,
      mean: samples.reduce((a, b) => a + b.mean, 0) / samples.length,
      p95: samples.reduce((a, b) => a + b.p95, 0) / samples.length,
      max: Math.max(...samples.map((s) => s.max)),
    };
  });

  const lead = objResults[order[0]].summary;
  logFn('[done] multi-object atlas complete');

  return {
    summary: {
      az0: objResults.reduce((a, r) => a + r.summary.az0, 0) / objResults.length,
      el: objResults.reduce((a, r) => a + r.summary.el, 0) / objResults.length,
      thetas: objResults[0].summary.thetas,
      residual_means: residual.map((r) => r.mean),
      residual,
      valid_px: objResults.reduce((a, r) => a + r.summary.valid_px, 0),
      width: cfg.multi_object.atlas_size,
      height: cfg.multi_object.atlas_size,
      light_side: lead.light_side,
      light_side_mode: requestedSide,
      light_side_confidence: lead.light_side_confidence,
      light_side_suggested: lead.light_side_suggested,
      light_side_warning: lead.light_side_warning,
      object_count: tracks.length,
      atlas_size: cfg.multi_object.atlas_size,
      duration_ms: Math.round(performance.now() - tStart),
    },
    files,
  };
}

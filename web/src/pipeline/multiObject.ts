/**
 * Multi-object scan tracking, global Hungarian / optimal assignment,
 * and square 2K/4K/8K texture-atlas packing — matching `leafscan/multi_object.py`.
 */
import { segmentObjects, type DetectedObject } from './align';
import { toLuminance } from './io';
import { clamp, resizeFloat } from './math';
import { encodePngFloat, encodePngUint8 } from './outputs';
import type { OutputFileEntry, PipelineConfig } from './types';

export interface ObjectDescriptor {
  hist: Float32Array; // 72-bin HS histogram
  hu: Float64Array; // 7 log-Hu moments
  areaFraction: number;
  aspect: number;
  position: [number, number];
}

export interface TrackedComponent extends DetectedObject {
  descriptor: ObjectDescriptor;
}

export interface ScanDetection {
  rgb: Float32Array;
  width: number;
  height: number;
  previewRgb: Float32Array;
  previewW: number;
  previewH: number;
  scaleX: number;
  scaleY: number;
  components: TrackedComponent[];
}

function rgbToHsv(r: number, g: number, b: number): [number, number, number] {
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const d = max - min;
  let h = 0;
  const s = max === 0 ? 0 : d / max;
  const v = max;
  if (d > 1e-6) {
    if (max === r) h = ((g - b) / d + (g < b ? 6 : 0)) / 6;
    else if (max === g) h = ((b - r) / d + 2) / 6;
    else h = ((r - g) / d + 4) / 6;
  }
  return [h * 180, s * 255, v * 255];
}

function computeHuMoments(mask: Uint8Array, W: number, H: number): Float64Array {
  let m00 = 0;
  let m10 = 0;
  let m01 = 0;
  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      if (mask[row + x]) {
        m00 += 1;
        m10 += x;
        m01 += y;
      }
    }
  }
  if (m00 === 0) return new Float64Array(7);
  const cx = m10 / m00;
  const cy = m01 / m00;

  let mu20 = 0, mu02 = 0, mu11 = 0;
  let mu30 = 0, mu03 = 0, mu21 = 0, mu12 = 0;

  for (let y = 0; y < H; y++) {
    const dy = y - cy;
    const dy2 = dy * dy;
    const row = y * W;
    for (let x = 0; x < W; x++) {
      if (!mask[row + x]) continue;
      const dx = x - cx;
      const dx2 = dx * dx;
      mu20 += dx2;
      mu02 += dy2;
      mu11 += dx * dy;
      mu30 += dx2 * dx;
      mu03 += dy2 * dy;
      mu21 += dx2 * dy;
      mu12 += dx * dy2;
    }
  }

  const inv2 = 1.0 / Math.pow(m00, 2);
  const inv25 = 1.0 / Math.pow(m00, 2.5);
  const n20 = mu20 * inv2;
  const n02 = mu02 * inv2;
  const n11 = mu11 * inv2;
  const n30 = mu30 * inv25;
  const n03 = mu03 * inv25;
  const n21 = mu21 * inv25;
  const n12 = mu12 * inv25;

  const t1 = n20 - n02;
  const t2 = n30 - 3 * n12;
  const t3 = 3 * n21 - n03;
  const t4 = n30 + n12;
  const t5 = n21 + n03;

  const raw = [
    n20 + n02,
    t1 * t1 + 4 * n11 * n11,
    t2 * t2 + t3 * t3,
    t4 * t4 + t5 * t5,
    t2 * t4 * (t4 * t4 - 3 * t5 * t5) + t3 * t5 * (3 * t4 * t4 - t5 * t5),
    t1 * (t4 * t4 - t5 * t5) + 4 * n11 * t4 * t5,
    t3 * t4 * (t4 * t4 - 3 * t5 * t5) - t2 * t5 * (3 * t4 * t4 - t5 * t5),
  ];

  const hu = new Float64Array(7);
  for (let i = 0; i < 7; i++) {
    const s = raw[i] === 0 ? 0 : raw[i] > 0 ? 1 : -1;
    hu[i] = -s * Math.log10(Math.max(Math.abs(raw[i]), 1e-30));
  }
  return hu;
}

export function detectScanObjects(
  rgbLinear: Float32Array,
  W: number,
  H: number,
  cfg: PipelineConfig
): ScanDetection {
  const maxDim = Math.max(256, cfg.multi_object.detection_max_dimension);
  const factor = Math.min(1.0, maxDim / Math.max(W, H));
  const pw = Math.max(16, Math.round(W * factor));
  const ph = Math.max(16, Math.round(H * factor));
  const previewRgb = factor < 0.999 ? resizeFloat(rgbLinear, W, H, pw, ph, 3) : rgbLinear;
  const luma = toLuminance(previewRgb, pw, ph, cfg.io.luma_weights);

  const rawComps = segmentObjects(luma, pw, ph, {
    closeRadius: cfg.align.mask.close_radius,
    openRadius: cfg.align.mask.open_radius,
    detectInteriorHoles: cfg.align.mask.detect_interior_holes,
    minComponentFraction: cfg.multi_object.min_component_fraction,
    maxObjects: cfg.multi_object.max_objects,
  });

  const components: TrackedComponent[] = rawComps.map((comp) => {
    const hist = new Float32Array(12 * 6);
    let hSum = 0;
    for (let i = 0; i < pw * ph; i++) {
      if (!comp.mask[i]) continue;
      // Convert linear RGB back to approx sRGB for HSV color histogram
      const r = Math.sqrt(clamp(previewRgb[i * 3], 0, 1));
      const g = Math.sqrt(clamp(previewRgb[i * 3 + 1], 0, 1));
      const b = Math.sqrt(clamp(previewRgb[i * 3 + 2], 0, 1));
      const [h, s] = rgbToHsv(r, g, b);
      const hb = clamp(Math.floor((h / 180) * 12), 0, 11);
      const sb = clamp(Math.floor((s / 256) * 6), 0, 5);
      hist[hb * 6 + sb] += 1;
      hSum += 1;
    }
    if (hSum > 0) for (let b = 0; b < hist.length; b++) hist[b] /= hSum;

    const hu = computeHuMoments(comp.mask, pw, ph);
    const [, , bw, bh] = comp.bbox;
    return {
      ...comp,
      descriptor: {
        hist,
        hu,
        areaFraction: comp.area / (pw * ph),
        aspect: Math.min(bw, bh) / Math.max(bw, bh, 1),
        position: [comp.centroid[0] / pw, comp.centroid[1] / ph],
      },
    };
  });

  return {
    rgb: rgbLinear,
    width: W,
    height: H,
    previewRgb,
    previewW: pw,
    previewH: ph,
    scaleX: W / pw,
    scaleY: H / ph,
    components,
  };
}

function matchCost(a: ObjectDescriptor, b: ObjectDescriptor): number {
  const area = Math.abs(
    Math.log(Math.max(a.areaFraction, 1e-8) / Math.max(b.areaFraction, 1e-8))
  );
  const aspect = Math.abs(a.aspect - b.aspect);
  let huSum = 0;
  for (let i = 0; i < 7; i++) huSum += Math.min(Math.abs(a.hu[i] - b.hu[i]), 4.0);
  const hu = huSum / 7;
  let color = 0;
  for (let i = 0; i < a.hist.length; i++) color += Math.abs(a.hist[i] - b.hist[i]);
  const pos = Math.hypot(a.position[0] - b.position[0], a.position[1] - b.position[1]);
  return 0.85 * area + 0.8 * aspect + 0.18 * hu + 0.9 * color + 0.2 * pos;
}

/** Exact Kuhn-Munkres / Hungarian algorithm for rectangular N x M cost matrix (N <= M). */
export function linearSumAssignment(cost: number[][]): number[] {
  const n = cost.length;
  const m = cost[0].length;
  const u = new Float64Array(n + 1);
  const v = new Float64Array(m + 1);
  const p = new Int32Array(m + 1);
  const way = new Int32Array(m + 1);

  for (let i = 1; i <= n; i++) {
    p[0] = i;
    let j0 = 0;
    const minv = new Float64Array(m + 1).fill(Infinity);
    const used = new Uint8Array(m + 1);
    do {
      used[j0] = 1;
      const i0 = p[j0];
      let delta = Infinity;
      let j1 = 0;
      for (let j = 1; j <= m; j++) {
        if (used[j]) continue;
        const cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
        if (cur < minv[j]) {
          minv[j] = cur;
          way[j] = j0;
        }
        if (minv[j] < delta) {
          delta = minv[j];
          j1 = j;
        }
      }
      for (let j = 0; j <= m; j++) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] !== 0);

    do {
      const j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 !== 0);
  }

  const assignment = new Array<number>(n).fill(0);
  for (let j = 1; j <= m; j++) {
    if (p[j] > 0) assignment[p[j] - 1] = j - 1;
  }
  return assignment;
}

export function associateObjects(
  detections: ScanDetection[],
  maxMatchCost = 3.0
): { tracks: TrackedComponent[][]; costsByScan: number[][] } {
  if (!detections.length || !detections[0].components.length) {
    throw new Error('No separate objects were detected in the first scan (k0).');
  }
  const ref = detections[0].components;
  const tracks: TrackedComponent[][] = ref.map((c) => [c]);
  const costsByScan: number[][] = [new Array(ref.length).fill(0)];

  for (let sIdx = 1; sIdx < detections.length; sIdx++) {
    const cands = detections[sIdx].components;
    if (cands.length < ref.length) {
      throw new Error(
        `Scan ${sIdx} contains ${cands.length} detected objects; scan 0 contains ${ref.length}. Keep every object separated and visible in all four rotations.`
      );
    }
    const matrix = ref.map((r) => cands.map((c) => matchCost(r.descriptor, c.descriptor)));
    const assign = linearSumAssignment(matrix);
    const scanCosts: number[] = [];
    for (let rIdx = 0; rIdx < ref.length; rIdx++) {
      const cIdx = assign[rIdx];
      const cVal = matrix[rIdx][cIdx];
      if (cVal > maxMatchCost) {
        throw new Error(
          `Object ${rIdx + 1} could not be identified reliably in scan ${sIdx} (match cost ${cVal.toFixed(2)}).`
        );
      }
      tracks[rIdx].push(cands[cIdx]);
      scanCosts.push(cVal);
    }
    costsByScan.push(scanCosts);
  }

  return { tracks, costsByScan };
}

export function nativeCropBox(
  detection: ScanDetection,
  comp: TrackedComponent,
  marginFraction: number
): [number, number, number, number] {
  const [x, y, w, h] = comp.bbox;
  const x0 = x * detection.scaleX;
  const x1 = (x + w) * detection.scaleX;
  const y0 = y * detection.scaleY;
  const y1 = (y + h) * detection.scaleY;
  const cx = 0.5 * (x0 + x1);
  const cy = 0.5 * (y0 + y1);
  const side = Math.max(x1 - x0, y1 - y0) * (1.0 + 2.0 * marginFraction);
  const left = Math.max(0, Math.floor(cx - side * 0.5));
  const top = Math.max(0, Math.floor(cy - side * 0.5));
  const right = Math.min(detection.width, Math.ceil(cx + side * 0.5));
  const bottom = Math.min(detection.height, Math.ceil(cy + side * 0.5));
  return [left, top, right, bottom];
}

export function cropRgb(
  rgb: Float32Array,
  W: number,
  box: [number, number, number, number]
): { rgb: Float32Array; width: number; height: number } {
  const [left, top, right, bottom] = box;
  const cw = Math.max(1, right - left);
  const ch = Math.max(1, bottom - top);
  const out = new Float32Array(cw * ch * 3);
  for (let y = 0; y < ch; y++) {
    const srcOff = ((top + y) * W + left) * 3;
    const dstOff = y * cw * 3;
    out.set(rgb.subarray(srcOff, srcOff + cw * 3), dstOff);
  }
  return { rgb: out, width: cw, height: ch };
}

/** Render detection bounding boxes + 1-based object numbers onto scan 0 preview */
export function renderObjectDetectionPng(detection: ScanDetection): OutputFileEntry {
  const { previewRgb, previewW: W, previewH: H, components } = detection;
  const u8 = new Uint8Array(W * H * 3);
  for (let i = 0; i < W * H * 3; i++) {
    const v = clamp(previewRgb[i], 0, 1);
    const srgb = v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1 / 2.4) - 0.055;
    u8[i] = clamp(Math.round(srgb * 255), 0, 255);
  }

  const setPx = (x: number, y: number) => {
    if (x < 0 || x >= W || y < 0 || y >= H) return;
    const o = (y * W + x) * 3;
    u8[o] = 241;
    u8[o + 1] = 166;
    u8[o + 2] = 74;
  };

  // Minimal crisp 5x7 bitmap digits for numbering detected objects without DOM Canvas font dependency
  const DIGITS: Record<string, string[]> = {
    '0': ['01110', '10001', '10011', '10101', '11001', '10001', '01110'],
    '1': ['00100', '01100', '00100', '00100', '00100', '00100', '01110'],
    '2': ['01110', '10001', '00001', '00110', '01000', '10000', '11111'],
    '3': ['11110', '00001', '00001', '01110', '00001', '00001', '11110'],
    '4': ['00010', '00110', '01010', '10010', '11111', '00010', '00010'],
    '5': ['11111', '10000', '11110', '00001', '00001', '10001', '01110'],
    '6': ['01110', '10000', '11110', '10001', '10001', '10001', '01110'],
    '7': ['11111', '00001', '00010', '00100', '01000', '01000', '01000'],
    '8': ['01110', '10001', '10001', '01110', '10001', '10001', '01110'],
    '9': ['01110', '10001', '10001', '01111', '00001', '00001', '01110'],
  };

  components.forEach((comp, idx) => {
    const [bx, by, bw, bh] = comp.bbox;
    for (let t = 0; t < 3; t++) {
      for (let x = bx; x < bx + bw; x++) {
        setPx(x, by + t);
        setPx(x, by + bh - 1 - t);
      }
      for (let y = by; y < by + bh; y++) {
        setPx(bx + t, y);
        setPx(bx + bw - 1 - t, y);
      }
    }
    const label = String(idx + 1);
    let ox = bx + 6;
    const oy = by + 6;
    for (const ch of label) {
      const glyph = DIGITS[ch];
      if (!glyph) continue;
      for (let gy = 0; gy < 7; gy++) {
        for (let gx = 0; gx < 5; gx++) {
          if (glyph[gy][gx] === '1') {
            for (let sy = 0; sy < 3; sy++) {
              for (let sx = 0; sx < 3; sx++) {
                setPx(ox + gx * 3 + sx, oy + gy * 3 + sy);
              }
            }
          }
        }
      }
      ox += 18;
    }
  });

  const data = encodePngUint8(u8, W, H, 3);
  return {
    name: 'qa/object_detection.png',
    kind: 'png',
    bytes: data.byteLength,
    width: W,
    height: H,
    bits: 8,
    data,
  };
}

export interface RawObjectMaps {
  width: number;
  height: number;
  floatMaps: Map<string, { data: Float32Array; channels: 1 | 3 | 4; bits: 8 | 16 }>;
}

/** Pack per-object float maps into shared square UV layout */
export function packAtlasMaps(
  objects: RawObjectMaps[],
  atlasSize: number,
  gutterFraction: number,
  roughnessBaseline: number
): {
  files: OutputFileEntry[];
  columns: number;
  rows: number;
  placements: { object: number; x: number; y: number; width: number; height: number }[];
} {
  const count = objects.length;
  const columns = Math.ceil(Math.sqrt(count));
  const rows = Math.ceil(count / columns);
  const size = Math.max(512, atlasSize);
  const cellW = Math.floor(size / columns);
  const cellH = Math.floor(size / columns);
  const gutter = Math.round(Math.min(cellW, cellH) * gutterFraction);

  const usableW = Math.max(1, cellW - 2 * gutter);
  const usableH = Math.max(1, cellH - 2 * gutter);
  const maxObjW = Math.max(...objects.map((o) => o.width));
  const maxObjH = Math.max(...objects.map((o) => o.height));
  const globalScale = Math.min(usableW / maxObjW, usableH / maxObjH);

  const placements = objects.map((obj, index) => {
    const row = Math.floor(index / columns);
    const col = index % columns;
    const placedW = Math.max(1, Math.round(obj.width * globalScale));
    const placedH = Math.max(1, Math.round(obj.height * globalScale));
    const x = col * cellW + Math.floor((cellW - placedW) / 2);
    const y = row * cellH + Math.floor((cellH - placedH) / 2);
    return { object: index + 1, x, y, width: placedW, height: placedH };
  });

  // Find common map keys
  const firstKeys = Array.from(objects[0].floatMaps.keys());
  const commonKeys = firstKeys.filter((k) => objects.every((o) => o.floatMaps.has(k)));
  const files: OutputFileEntry[] = [];

  for (const name of commonKeys) {
    const spec = objects[0].floatMaps.get(name)!;
    const { channels, bits } = spec;
    const atlas = new Float32Array(size * size * channels);

    // Fill appropriate neutral background
    if (channels === 1 && (name.startsWith('roughness') || name.includes('/roughness'))) {
      if (!name.includes('confidence') && !name.includes('agreement') && !name.includes('detail')) {
        atlas.fill(roughnessBaseline);
      }
    } else if (name.startsWith('normal_') || name === 'qa/normal_preview.png') {
      for (let i = 0; i < size * size; i++) {
        atlas[i * channels] = 0.5;
        atlas[i * channels + 1] = 0.5;
        atlas[i * channels + 2] = 1.0;
        if (channels === 4) atlas[i * 4 + 3] = 0.0;
      }
    }

    for (let idx = 0; idx < count; idx++) {
      const obj = objects[idx];
      const mapEntry = obj.floatMaps.get(name)!;
      const place = placements[idx];
      const resized = resizeFloat(
        mapEntry.data,
        obj.width,
        obj.height,
        place.width,
        place.height,
        channels
      );

      for (let ry = 0; ry < place.height; ry++) {
        const ay = place.y + ry;
        if (ay < 0 || ay >= size) continue;
        const srcOff = ry * place.width * channels;
        const dstOff = (ay * size + place.x) * channels;
        const copyLen = Math.min(place.width, size - place.x) * channels;
        if (copyLen > 0) {
          atlas.set(resized.subarray(srcOff, srcOff + copyLen), dstOff);
        }
      }
    }

    const data = encodePngFloat(atlas, size, size, channels, bits);
    const previewData = bits === 16 ? encodePngFloat(atlas, size, size, channels, 8) : undefined;
    files.push({
      name,
      kind: 'png',
      bytes: data.byteLength,
      width: size,
      height: size,
      bits,
      data,
      previewData,
    });
  }

  return { files, columns, rows, placements };
}

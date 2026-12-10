/**
 * True 8-bit & 16-bit lossless PNG encoder (grayscale, RGB, RGBA) using `fflate` zlib compression
 * + LUMEN-PS deliverable & QA map writers (`outputs.py` + `qa.py`).
 */
import { zlibSync } from 'fflate';
import { linearToSrgbArray } from './io';
import { clamp, percentilesMasked } from './math';
import { rerender } from './solve';
import type { OutputFileEntry, ResidualStat } from './types';

// Precomputed CRC32 table for PNG chunks
const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(buf: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function makeChunk(type: string, data: Uint8Array): Uint8Array {
  const chunk = new Uint8Array(4 + 4 + data.length + 4);
  const dv = new DataView(chunk.buffer);
  dv.setUint32(0, data.length, false);
  for (let i = 0; i < 4; i++) chunk[4 + i] = type.charCodeAt(i);
  chunk.set(data, 8);
  const crc = crc32(chunk.subarray(4, 8 + data.length));
  dv.setUint32(8 + data.length, crc, false);
  return chunk;
}

/**
 * Encode a [0, 1] Float32Array into an 8-bit or true 16-bit PNG file!
 * `channels`: 1 (Grayscale), 3 (RGB), or 4 (RGBA).
 * Uses Paeth / Sub scanline filtering for compact lossless files.
 */
export function encodePngFloat(
  img01: Float32Array,
  W: number,
  H: number,
  channels: 1 | 3 | 4,
  bits: 8 | 16 = 8
): Uint8Array {
  const colorType = channels === 1 ? 0 : channels === 3 ? 2 : 6;
  const bytesPerSample = bits === 16 ? 2 : 1;
  const bpp = channels * bytesPerSample;
  const rowBytes = W * bpp;
  const rawScanlines = new Uint8Array(H * (1 + rowBytes));

  const maxV = bits === 16 ? 65535 : 255;
  const rowBuf = new Uint8Array(rowBytes);
  const prevRow = new Uint8Array(rowBytes);

  for (let y = 0; y < H; y++) {
    const pixRowOff = y * W * channels;
    if (bits === 8) {
      for (let i = 0; i < W * channels; i++) {
        rowBuf[i] = clamp(Math.round(img01[pixRowOff + i] * maxV), 0, 255);
      }
    } else {
      for (let i = 0; i < W * channels; i++) {
        const v16 = clamp(Math.round(img01[pixRowOff + i] * maxV), 0, 65535);
        rowBuf[i * 2] = (v16 >>> 8) & 0xff;
        rowBuf[i * 2 + 1] = v16 & 0xff;
      }
    }

    // Sub filter (type 1) or Up filter (type 2) — Sub filter (1) is fast and compresses smooth normal/height maps very well
    const outOff = y * (1 + rowBytes);
    rawScanlines[outOff] = 1; // Filter type 1: Sub
    for (let x = 0; x < rowBytes; x++) {
      const left = x >= bpp ? rowBuf[x - bpp] : 0;
      rawScanlines[outOff + 1 + x] = (rowBuf[x] - left) & 0xff;
    }
    prevRow.set(rowBuf);
  }

  const compressed = zlibSync(rawScanlines, { level: 4 });

  const ihdr = new Uint8Array(13);
  const ihdrDv = new DataView(ihdr.buffer);
  ihdrDv.setUint32(0, W, false);
  ihdrDv.setUint32(4, H, false);
  ihdr[8] = bits;
  ihdr[9] = colorType;
  ihdr[10] = 0; // compression
  ihdr[11] = 0; // filter
  ihdr[12] = 0; // interlace

  const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const cIHDR = makeChunk('IHDR', ihdr);
  const cIDAT = makeChunk('IDAT', compressed);
  const cIEND = makeChunk('IEND', new Uint8Array(0));

  const out = new Uint8Array(sig.length + cIHDR.length + cIDAT.length + cIEND.length);
  let pos = 0;
  out.set(sig, pos); pos += sig.length;
  out.set(cIHDR, pos); pos += cIHDR.length;
  out.set(cIDAT, pos); pos += cIDAT.length;
  out.set(cIEND, pos);
  return out;
}

export function encodePngUint8(
  u8: Uint8Array,
  W: number,
  H: number,
  channels: 1 | 3 | 4 = 1
): Uint8Array {
  const colorType = channels === 1 ? 0 : channels === 3 ? 2 : 6;
  const bpp = channels;
  const rowBytes = W * bpp;
  const rawScanlines = new Uint8Array(H * (1 + rowBytes));

  for (let y = 0; y < H; y++) {
    const inOff = y * rowBytes;
    const outOff = y * (1 + rowBytes);
    rawScanlines[outOff] = 1;
    for (let x = 0; x < rowBytes; x++) {
      const left = x >= bpp ? u8[inOff + x - bpp] : 0;
      rawScanlines[outOff + 1 + x] = (u8[inOff + x] - left) & 0xff;
    }
  }

  const compressed = zlibSync(rawScanlines, { level: 4 });
  const ihdr = new Uint8Array(13);
  const ihdrDv = new DataView(ihdr.buffer);
  ihdrDv.setUint32(0, W, false);
  ihdrDv.setUint32(4, H, false);
  ihdr[8] = 8;
  ihdr[9] = colorType;

  const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const cIHDR = makeChunk('IHDR', ihdr);
  const cIDAT = makeChunk('IDAT', compressed);
  const cIEND = makeChunk('IEND', new Uint8Array(0));

  const out = new Uint8Array(sig.length + cIHDR.length + cIDAT.length + cIEND.length);
  let pos = 0;
  out.set(sig, pos); pos += sig.length;
  out.set(cIHDR, pos); pos += cIHDR.length;
  out.set(cIDAT, pos); pos += cIDAT.length;
  out.set(cIEND, pos);
  return out;
}

export function encodeNormal(
  normal: Float32Array,
  valid: Uint8Array,
  P: number,
  directx = false
): Float32Array {
  const out = new Float32Array(P * 3);
  const ySign = directx ? -1 : 1;
  for (let i = 0; i < P; i++) {
    if (valid[i]) {
      out[i * 3] = normal[i * 3] * 0.5 + 0.5;
      out[i * 3 + 1] = normal[i * 3 + 1] * ySign * 0.5 + 0.5;
      out[i * 3 + 2] = normal[i * 3 + 2] * 0.5 + 0.5;
    } else {
      out[i * 3] = 0.5;
      out[i * 3 + 1] = 0.5;
      out[i * 3 + 2] = 1.0;
    }
  }
  return out;
}

function makeFileEntry(
  name: string,
  img01: Float32Array,
  W: number,
  H: number,
  channels: 1 | 3 | 4,
  bits: 8 | 16
): OutputFileEntry {
  const data = encodePngFloat(img01, W, H, channels, bits);
  const previewData = bits === 16 ? encodePngFloat(img01, W, H, channels, 8) : undefined;
  return {
    name,
    kind: 'png',
    bytes: data.byteLength,
    width: W,
    height: H,
    bits,
    data,
    previewData,
  };
}

export function writeOutputs(options: {
  normal: Float32Array;
  albedoRgb: Float32Array;
  valid: Uint8Array;
  W: number;
  H: number;
  height?: Float32Array | null;
  alpha?: Float32Array | null;
  normalBits?: 8 | 16;
  albedoLinear?: boolean;
  albedoSrgb?: boolean;
  roughness?: Record<string, Float32Array>;
  roughnessBits?: 8 | 16;
}): OutputFileEntry[] {
  const {
    normal,
    albedoRgb,
    valid,
    W,
    H,
    height = null,
    alpha = null,
    normalBits = 16,
    albedoLinear = true,
    albedoSrgb = true,
    roughness = {},
    roughnessBits = 16,
  } = options;
  const P = W * H;
  const files: OutputFileEntry[] = [];

  const nGl = encodeNormal(normal, valid, P, false);
  const nDx = encodeNormal(normal, valid, P, true);
  files.push(makeFileEntry('normal_gl.png', nGl, W, H, 3, normalBits));
  files.push(makeFileEntry('normal_dx.png', nDx, W, H, 3, normalBits));

  const albLin = new Float32Array(P * 3);
  for (let i = 0; i < P * 3; i++) albLin[i] = clamp(albedoRgb[i], 0, 1);
  const albSrgb = linearToSrgbArray(albLin);

  if (albedoLinear) {
    files.push(makeFileEntry('albedo.png', albLin, W, H, 3, 16));
  }
  if (albedoSrgb) {
    files.push(makeFileEntry('albedo_srgb.png', albSrgb, W, H, 3, 8));
  }

  if (alpha) {
    const aClamped = new Float32Array(P);
    for (let i = 0; i < P; i++) aClamped[i] = clamp(alpha[i], 0, 1);
    files.push(makeFileEntry('alpha.png', aClamped, W, H, 1, 8));

    const albRgba = new Float32Array(P * 4);
    const nGlRgba = new Float32Array(P * 4);
    for (let i = 0; i < P; i++) {
      albRgba[i * 4] = albSrgb[i * 3];
      albRgba[i * 4 + 1] = albSrgb[i * 3 + 1];
      albRgba[i * 4 + 2] = albSrgb[i * 3 + 2];
      albRgba[i * 4 + 3] = aClamped[i];

      nGlRgba[i * 4] = nGl[i * 3];
      nGlRgba[i * 4 + 1] = nGl[i * 3 + 1];
      nGlRgba[i * 4 + 2] = nGl[i * 3 + 2];
      nGlRgba[i * 4 + 3] = aClamped[i];
    }
    files.push(makeFileEntry('albedo_srgb_rgba.png', albRgba, W, H, 4, 8));
    files.push(makeFileEntry('normal_gl_rgba.png', nGlRgba, W, H, 4, 8));
  }

  if (height) {
    const [lo, hi] = percentilesMasked(height, valid, [1, 99]);
    const inv = 1.0 / Math.max(hi - lo, 1e-8);
    const hn = new Float32Array(P);
    for (let i = 0; i < P; i++) {
      hn[i] = valid[i] ? clamp((height[i] - lo) * inv, 0, 1) : 0;
    }
    files.push(makeFileEntry('height.png', hn, W, H, 1, 16));
  }

  for (const [rawName, rMap] of Object.entries(roughness)) {
    const fname = rawName.endsWith('.png') ? rawName : `${rawName}.png`;
    files.push(makeFileEntry(fname, rMap, W, H, 1, roughnessBits));
  }

  return files;
}

export function colorizeScalar(
  x: Float32Array,
  mask: Uint8Array | null,
  P: number,
  pLo = 1,
  pHi = 99
): Uint8Array {
  const [lo, rawHi] = percentilesMasked(x, mask, [pLo, pHi]);
  const hi = rawHi - lo < 1e-8 ? lo + 1e-8 : rawHi;
  const inv = 1.0 / (hi - lo);
  const out = new Uint8Array(P);
  for (let i = 0; i < P; i++) {
    if (mask && !mask[i]) {
      out[i] = 0;
    } else {
      out[i] = Math.round(clamp((x[i] - lo) * inv, 0, 1) * 255);
    }
  }
  return out;
}

export function writeQaOutputs(options: {
  IStack: Float32Array[];
  normal: Float32Array;
  albedoScalar: Float32Array;
  L: Float32Array;
  valid: Uint8Array;
  nsamples: Uint8Array;
  W: number;
  H: number;
  thetas: number[];
  az0: number;
  el: number;
  subsurface?: Float32Array | null;
  weights?: Float32Array | null;
  repair?: Uint8Array | null;
  extraQaFiles?: OutputFileEntry[];
  extraText?: string;
}): { files: OutputFileEntry[]; stats: ResidualStat[] } {
  const {
    IStack,
    normal,
    albedoScalar,
    L,
    valid,
    nsamples,
    W,
    H,
    thetas,
    az0,
    el,
    subsurface = null,
    weights = null,
    repair = null,
    extraQaFiles = [],
    extraText = '',
  } = options;
  const P = W * H;
  const N = IStack.length;
  const files: OutputFileEntry[] = [];
  const stats: ResidualStat[] = [];

  const pred = rerender(normal, albedoScalar, L, P);

  for (let k = 0; k < N; k++) {
    const resid = new Float32Array(P);
    let sum = 0;
    let count = 0;
    let maxVal = 0;
    for (let i = 0; i < P; i++) {
      const r = Math.abs(pred[k][i] - IStack[k][i]);
      resid[i] = r;
      if (valid[i]) {
        sum += r;
        count++;
        if (r > maxVal) maxVal = r;
      }
    }
    const [p95] = percentilesMasked(resid, valid, [95]);
    stats.push({
      scan: k,
      mean: count > 0 ? sum / count : 0,
      p95,
      max: maxVal,
    });

    const resPng = encodePngUint8(colorizeScalar(resid, valid, P, 1, 99), W, H, 1);
    const obsPng = encodePngUint8(colorizeScalar(IStack[k], valid, P, 1, 99), W, H, 1);
    const prdPng = encodePngUint8(colorizeScalar(pred[k], valid, P, 1, 99), W, H, 1);

    files.push({
      name: `qa/residual_scan${k}.png`,
      kind: 'png',
      bytes: resPng.byteLength,
      width: W,
      height: H,
      bits: 8,
      data: resPng,
    });
    files.push({
      name: `qa/observed_scan${k}.png`,
      kind: 'png',
      bytes: obsPng.byteLength,
      width: W,
      height: H,
      bits: 8,
      data: obsPng,
    });
    files.push({
      name: `qa/predicted_scan${k}.png`,
      kind: 'png',
      bytes: prdPng.byteLength,
      width: W,
      height: H,
      bits: 8,
      data: prdPng,
    });
  }

  // Mask agreement
  let maxS = 1;
  for (let i = 0; i < P; i++) if (nsamples[i] > maxS) maxS = nsamples[i];
  const maskAgr = new Uint8Array(P);
  for (let i = 0; i < P; i++) maskAgr[i] = Math.round((nsamples[i] / maxS) * 255);
  const maskAgrPng = encodePngUint8(maskAgr, W, H, 1);
  files.push({
    name: 'qa/mask_agreement.png',
    kind: 'png',
    bytes: maskAgrPng.byteLength,
    width: W,
    height: H,
    bits: 8,
    data: maskAgrPng,
  });

  // Normal preview
  const nPrev = encodeNormal(normal, valid, P, false);
  files.push(makeFileEntry('qa/normal_preview.png', nPrev, W, H, 3, 8));

  // Subsurface hint
  if (subsurface) {
    files.push(makeFileEntry('qa/subsurface_hint.png', subsurface, W, H, 1, 8));
  }

  // Rejection coverage
  if (weights) {
    const cov = new Float32Array(P);
    const invN = 1.0 / N;
    for (let i = 0; i < P; i++) {
      let s = 0;
      for (let k = 0; k < N; k++) s += weights[k * P + i];
      cov[i] = s * invN;
    }
    const covPng = encodePngUint8(colorizeScalar(cov, valid, P, 0, 100), W, H, 1);
    files.push({
      name: 'qa/rejection_coverage.png',
      kind: 'png',
      bytes: covPng.byteLength,
      width: W,
      height: H,
      bits: 8,
      data: covPng,
    });
  }

  // Misregistration repair coverage
  if (repair) {
    const repPng = encodePngUint8(repair, W, H, 1);
    files.push({
      name: 'qa/misreg_repair.png',
      kind: 'png',
      bytes: repPng.byteLength,
      width: W,
      height: H,
      bits: 8,
      data: repPng,
    });
  }

  files.push(...extraQaFiles);

  // Text report
  let validCount = 0;
  for (let i = 0; i < P; i++) if (valid[i]) validCount++;

  const lines: string[] = [];
  lines.push(`az0 = ${az0.toFixed(3)} deg   el = ${el.toFixed(3)} deg`);
  lines.push(`thetas = [${thetas.map((t) => Number(t.toFixed(3))).join(', ')}]`);
  lines.push('Light vectors L[k]:');
  for (let k = 0; k < N; k++) {
    const lx = L[k * 3];
    const ly = L[k * 3 + 1];
    const lz = L[k * 3 + 2];
    const az = (((Math.atan2(ly, lx) * 180) / Math.PI) % 360 + 360) % 360;
    const fmt = (v: number) => (v >= 0 ? '+' : '') + v.toFixed(4);
    lines.push(
      `  L[${k}] = (${fmt(lx)},${fmt(ly)},${fmt(lz)}) az=${az
        .toFixed(2)
        .padStart(6, ' ')} |L|=${Math.hypot(lx, ly, lz).toFixed(4)}`
    );
  }
  lines.push('Re-render residual (lower = more trustworthy):');
  for (const s of stats) {
    lines.push(
      `  scan${s.scan}: mean=${s.mean.toFixed(4)} p95=${s.p95.toFixed(4)} max=${s.max.toFixed(4)}`
    );
  }
  lines.push(`valid pixels: ${validCount} / ${P}`);
  if (extraText) lines.push(extraText);

  const reportBytes = new TextEncoder().encode(lines.join('\n'));
  files.push({
    name: 'qa/report.txt',
    kind: 'txt',
    bytes: reportBytes.byteLength,
    data: reportBytes,
  });

  return { files, stats };
}

import UPNG from 'upng-js';
import * as UTIF from 'utif';
import { clamp, gaussianBlur2D, percentile, resizeFloat } from './math';

export interface LoadedLinearImage {
  rgb: Float32Array; // W * H * 3, linear [0, 1]
  width: number;
  height: number;
  nativeBits: 8 | 16;
  distinctLevels: number;
  genuineHighBit: boolean;
}

// Fast 8-bit and 16-bit sRGB -> Linear lookup tables
const SRGB8_LUT = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const x = i / 255.0;
  SRGB8_LUT[i] = x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
}

export function srgbScalarToLinear(x: number): number {
  const v = clamp(x, 0, 1);
  return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}

export function linearScalarToSrgb(x: number): number {
  const v = clamp(x, 0, 1);
  return v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1 / 2.4) - 0.055;
}

export function linearToSrgbArray(src: Float32Array): Float32Array {
  const dst = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) {
    const v = clamp(src[i], 0, 1);
    dst[i] = v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1 / 2.4) - 0.055;
  }
  return dst;
}

function toArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  const out = new ArrayBuffer(bytes.byteLength);
  new Uint8Array(out).set(bytes);
  return out;
}

/**
 * Decode PNG (8/16-bit), TIFF (8/16-bit), JPEG, WebP, or BMP bytes into linear float32 RGB.
 * Works both on the main thread and inside a Web Worker (`createImageBitmap` + `OffscreenCanvas`).
 */
export async function decodeImageBytesLinear(
  bytes: Uint8Array,
  filename: string,
  inputIsSrgb = true,
  scale = 1.0
): Promise<LoadedLinearImage> {
  const lower = filename.toLowerCase();
  const isPng =
    lower.endsWith('.png') ||
    (bytes.length > 8 && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47);
  const isTiff =
    lower.endsWith('.tif') ||
    lower.endsWith('.tiff') ||
    (bytes.length > 4 &&
      ((bytes[0] === 0x49 && bytes[1] === 0x49 && bytes[2] === 42) ||
        (bytes[0] === 0x4d && bytes[1] === 0x4d && bytes[3] === 42)));

  let width = 0;
  let height = 0;
  let rgbLinear: Float32Array | null = null;
  let nativeBits: 8 | 16 = 8;
  let distinctLevels = 0;

  if (isPng) {
    try {
      const ab = toArrayBuffer(bytes);
      const img = UPNG.decode(ab);
      width = img.width;
      height = img.height;
      const depth = img.depth;
      const ctype = img.ctype; // 0: gray, 2: rgb, 3: palette, 4: gray+alpha, 6: rgba

      if (depth === 16 && (ctype === 0 || ctype === 2 || ctype === 4 || ctype === 6)) {
        nativeBits = 16;
        const channels = ctype === 0 ? 1 : ctype === 2 ? 3 : ctype === 4 ? 2 : 4;
        const rawBytes =
          img.data instanceof Uint8Array ? img.data : new Uint8Array(img.data as ArrayBuffer);
        const expectedLen = width * height * channels * 2;
        if (rawBytes.byteLength >= expectedLen) {
          const dv = new DataView(rawBytes.buffer, rawBytes.byteOffset, rawBytes.byteLength);
          rgbLinear = new Float32Array(width * height * 3);
          const seen = new Uint8Array(65536);
          for (let i = 0; i < width * height; i++) {
            const base = i * channels * 2;
            const r16 = dv.getUint16(base, false);
            const g16 = channels >= 3 ? dv.getUint16(base + 2, false) : r16;
            const b16 = channels >= 3 ? dv.getUint16(base + 4, false) : r16;
            seen[r16] = 1;
            seen[g16] = 1;
            seen[b16] = 1;
            const rf = r16 / 65535.0;
            const gf = g16 / 65535.0;
            const bf = b16 / 65535.0;
            rgbLinear[i * 3] = inputIsSrgb ? srgbScalarToLinear(rf) : rf;
            rgbLinear[i * 3 + 1] = inputIsSrgb ? srgbScalarToLinear(gf) : gf;
            rgbLinear[i * 3 + 2] = inputIsSrgb ? srgbScalarToLinear(bf) : bf;
          }
          for (let v = 0; v < 65536; v++) distinctLevels += seen[v];
        }
      }

      if (!rgbLinear) {
        const rgbaFrames = UPNG.toRGBA8(img);
        const rgba = new Uint8Array(rgbaFrames[0]);
        rgbLinear = rgba8ToLinear(rgba, width, height, inputIsSrgb);
        distinctLevels = countDistinct8(rgba, width * height);
      }
    } catch {
      // Fallback to browser decoder below
    }
  } else if (isTiff) {
    try {
      const ab = toArrayBuffer(bytes);
      const ifds = UTIF.decode(ab);
      if (ifds.length > 0) {
        UTIF.decodeImage(ab, ifds[0]);
        const ifd = ifds[0];
        width = ifd.width;
        height = ifd.height;
        const bps = ifd.t258?.[0] ?? 8;
        const spp = ifd.t277?.[0] ?? (ifd.t258?.length ?? 3);
        if (bps === 16 && ifd.data.byteLength >= width * height * spp * 2) {
          nativeBits = 16;
          const u16 = new Uint16Array(
            ifd.data.buffer,
            ifd.data.byteOffset,
            width * height * spp
          );
          rgbLinear = new Float32Array(width * height * 3);
          const seen = new Uint8Array(65536);
          for (let i = 0; i < width * height; i++) {
            const r16 = u16[i * spp];
            const g16 = spp >= 3 ? u16[i * spp + 1] : r16;
            const b16 = spp >= 3 ? u16[i * spp + 2] : r16;
            seen[r16] = 1;
            seen[g16] = 1;
            seen[b16] = 1;
            const rf = r16 / 65535.0;
            const gf = g16 / 65535.0;
            const bf = b16 / 65535.0;
            rgbLinear[i * 3] = inputIsSrgb ? srgbScalarToLinear(rf) : rf;
            rgbLinear[i * 3 + 1] = inputIsSrgb ? srgbScalarToLinear(gf) : gf;
            rgbLinear[i * 3 + 2] = inputIsSrgb ? srgbScalarToLinear(bf) : bf;
          }
          for (let v = 0; v < 65536; v++) distinctLevels += seen[v];
        } else {
          const rgba = UTIF.toRGBA8(ifd);
          rgbLinear = rgba8ToLinear(rgba, width, height, inputIsSrgb);
          distinctLevels = countDistinct8(rgba, width * height);
        }
      }
    } catch {
      // Fallback to browser decoder below
    }
  }

  if (!rgbLinear) {
    // Browser native decode (JPEG, WebP, BMP, standard PNG)
    const blob = new Blob([toArrayBuffer(bytes)]);
    const bitmap = await createImageBitmap(blob, { colorSpaceConversion: 'none' }).catch(() =>
      createImageBitmap(blob)
    );
    width = bitmap.width;
    height = bitmap.height;
    let rgba: Uint8ClampedArray;
    if (typeof OffscreenCanvas !== 'undefined') {
      const canvas = new OffscreenCanvas(width, height);
      const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
      ctx.drawImage(bitmap, 0, 0);
      rgba = ctx.getImageData(0, 0, width, height).data;
    } else {
      const canvas = document.createElement('canvas');
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
      ctx.drawImage(bitmap, 0, 0);
      rgba = ctx.getImageData(0, 0, width, height).data;
    }
    bitmap.close();
    rgbLinear = rgba8ToLinear(rgba, width, height, inputIsSrgb);
    distinctLevels = countDistinct8(rgba, width * height);
  }

  if (scale < 0.999 && scale > 0) {
    const nw = Math.max(1, Math.round(width * scale));
    const nh = Math.max(1, Math.round(height * scale));
    rgbLinear = resizeFloat(rgbLinear, width, height, nw, nh, 3);
    width = nw;
    height = nh;
  }

  return {
    rgb: rgbLinear,
    width,
    height,
    nativeBits,
    distinctLevels,
    genuineHighBit: distinctLevels > 256,
  };
}

function rgba8ToLinear(
  rgba: ArrayLike<number>,
  width: number,
  height: number,
  inputIsSrgb: boolean
): Float32Array {
  const n = width * height;
  const out = new Float32Array(n * 3);
  if (inputIsSrgb) {
    for (let i = 0; i < n; i++) {
      out[i * 3] = SRGB8_LUT[rgba[i * 4]];
      out[i * 3 + 1] = SRGB8_LUT[rgba[i * 4 + 1]];
      out[i * 3 + 2] = SRGB8_LUT[rgba[i * 4 + 2]];
    }
  } else {
    const inv = 1 / 255.0;
    for (let i = 0; i < n; i++) {
      out[i * 3] = rgba[i * 4] * inv;
      out[i * 3 + 1] = rgba[i * 4 + 1] * inv;
      out[i * 3 + 2] = rgba[i * 4 + 2] * inv;
    }
  }
  return out;
}

function countDistinct8(rgba: ArrayLike<number>, pixels: number): number {
  const seen = new Uint8Array(256);
  for (let i = 0; i < pixels; i++) {
    seen[rgba[i * 4]] = 1;
    seen[rgba[i * 4 + 1]] = 1;
    seen[rgba[i * 4 + 2]] = 1;
  }
  let c = 0;
  for (let i = 0; i < 256; i++) c += seen[i];
  return c;
}

export function toLuminance(
  rgbLinear: Float32Array,
  W: number,
  H: number,
  weights: [number, number, number] = [0.2126, 0.7152, 0.0722]
): Float32Array {
  const n = W * H;
  const out = new Float32Array(n);
  const [wr, wg, wb] = weights;
  for (let i = 0; i < n; i++) {
    out[i] = rgbLinear[i * 3] * wr + rgbLinear[i * 3 + 1] * wg + rgbLinear[i * 3 + 2] * wb;
  }
  return out;
}

export function subsurfaceHint(rgbLinear: Float32Array, W: number, H: number): Float32Array {
  const n = W * H;
  const diff = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    diff[i] = rgbLinear[i * 3] - rgbLinear[i * 3 + 2];
  }
  const lo = percentile(diff, 1);
  let hi = percentile(diff, 99);
  if (hi - lo < 1e-6) hi = lo + 1e-6;
  const inv = 1 / (hi - lo);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = clamp((diff[i] - lo) * inv, 0, 1);
  }
  return out;
}

export function estimateBlackLevel(flatLinear: Float32Array, p = 1.0): number {
  return percentile(flatLinear, p);
}

export function flatFieldCorrectLuma(
  img: Float32Array,
  flat: Float32Array | null,
  W: number,
  H: number,
  dark = 0.0,
  blurSigma = 0.0
): Float32Array {
  const n = W * H;
  const out = new Float32Array(n);
  if (!flat) {
    for (let i = 0; i < n; i++) out[i] = Math.max(0, img[i] - dark);
    return out;
  }
  const f = blurSigma > 0 ? gaussianBlur2D(flat, W, H, blurSigma) : flat;
  for (let i = 0; i < n; i++) {
    let denom = f[i] - dark;
    if (Math.abs(denom) < 1e-4) denom = 1e-4;
    out[i] = Math.max(0, (img[i] - dark) / denom);
  }
  return out;
}

export function flatFieldCorrectRgb(
  rgb: Float32Array,
  flat: Float32Array | null,
  W: number,
  H: number,
  dark = 0.0,
  blurSigma = 0.0
): Float32Array {
  const n = W * H;
  const out = new Float32Array(n * 3);
  if (!flat) {
    for (let i = 0; i < n * 3; i++) out[i] = Math.max(0, rgb[i] - dark);
    return out;
  }
  const f = blurSigma > 0 ? gaussianBlur2D(flat, W, H, blurSigma) : flat;
  for (let i = 0; i < n; i++) {
    let denom = f[i] - dark;
    if (Math.abs(denom) < 1e-4) denom = 1e-4;
    const inv = 1 / denom;
    out[i * 3] = Math.max(0, (rgb[i * 3] - dark) * inv);
    out[i * 3 + 1] = Math.max(0, (rgb[i * 3 + 1] - dark) * inv);
    out[i * 3 + 2] = Math.max(0, (rgb[i * 3 + 2] - dark) * inv);
  }
  return out;
}

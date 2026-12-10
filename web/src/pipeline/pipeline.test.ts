import { describe, expect, it } from 'vitest';
import UPNG from 'upng-js';
import {
  azimuthForLightSide,
  detectLightSide,
  selfCalibrate,
} from './calibrate';
import { generateSyntheticReliefScans } from './demoSamples';
import { fft1d, frankotChellappa } from './integrate';
import { decodeImageBytesLinear, linearToSrgbArray } from './io';
import { lightDirections } from './lights';
import { distanceTransform2D } from './math';
import { linearSumAssignment } from './multiObject';
import { encodeNormal, encodePngFloat } from './outputs';
import { consensusRoughness, estimateMicrofacetRoughness, retargetBaseline } from './roughness';
import { runPipeline } from './runner';
import { photometricSolve, rerender } from './solve';
import { DEFAULT_CONFIG } from './types';

describe('LUMEN-PS browser pipeline core', () => {
  it('computes exact 1D FFT + IFFT for power-of-2 and prime (Bluestein) lengths', () => {
    for (const N of [16, 37, 64, 101]) {
      const re = new Float64Array(N);
      const im = new Float64Array(N);
      const orig = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        orig[i] = Math.sin((2 * Math.PI * 3 * i) / N) + 0.5 * Math.cos((2 * Math.PI * i) / N);
        re[i] = orig[i];
      }
      fft1d(re, im, false);
      fft1d(re, im, true);
      for (let i = 0; i < N; i++) {
        expect(Math.abs(re[i] - orig[i])).toBeLessThan(1e-9);
        expect(Math.abs(im[i])).toBeLessThan(1e-9);
      }
    }
  });

  it('recovers surface height via Frankot-Chellappa FFT integration', () => {
    const W = 48;
    const H = 40;
    const P = W * H;
    const normal = new Float32Array(P * 3);
    const valid = new Uint8Array(P);

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        const dx = (x - W / 2) / 10;
        const dy = (y - H / 2) / 10;
        const r2 = dx * dx + dy * dy;
        const z = 2.0 * Math.exp(-r2);
        const dzdx = (-2 * dx * z) / 10;
        const dzdy = (-2 * dy * z) / 10;
        const nx = -dzdx;
        const ny = -dzdy;
        const nz = 1.0;
        const nrm = Math.hypot(nx, ny, nz);
        normal[i * 3] = nx / nrm;
        normal[i * 3 + 1] = ny / nrm;
        normal[i * 3 + 2] = nz / nrm;
        if (r2 < 1.8) valid[i] = 1;
      }
    }

    const hMap = frankotChellappa(normal, W, H, valid);
    const center = hMap[Math.floor(H / 2) * W + Math.floor(W / 2)];
    const rim = hMap[Math.floor(H / 2) * W + Math.floor(W / 2) + 12];
    expect(center).toBeGreaterThan(0.85);
    expect(center).toBeGreaterThan(rim + 0.4);
  });

  it('recovers Lambertian normals & albedo with outlier rejection and self-calibrates elevation', () => {
    const W = 16;
    const H = 16;
    const P = W * H;
    const L = lightDirections(90.0, 42.0, [0, 90, 180, 270]);
    const trueN = new Float32Array(P * 3);
    const trueAlb = new Float32Array(P);
    const valid = new Uint8Array(P).fill(1);
    const scans: Float32Array[] = [
      new Float32Array(P),
      new Float32Array(P),
      new Float32Array(P),
      new Float32Array(P),
    ];

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        const nx = (x - 8) / 24;
        const ny = (y - 8) / 24;
        const nz = Math.sqrt(1 - nx * nx - ny * ny);
        trueN[i * 3] = nx;
        trueN[i * 3 + 1] = ny;
        trueN[i * 3 + 2] = nz;
        trueAlb[i] = 0.45;
        for (let k = 0; k < 4; k++) {
          scans[k][i] =
            trueAlb[i] *
            Math.max(0, nx * L[k * 3] + ny * L[k * 3 + 1] + nz * L[k * 3 + 2]);
        }
        // Inject strong specular glint into scan 1 on half the pixels
        if (i % 2 === 0) scans[1][i] = 0.99;
      }
    }

    const res = photometricSolve(scans, L, W, H, {
      validStack: [valid, valid, valid, valid],
      rejection: 'drop_brightest',
    });
    for (let i = 0; i < P; i++) {
      const dot =
        res.normal[i * 3] * trueN[i * 3] +
        res.normal[i * 3 + 1] * trueN[i * 3 + 1] +
        res.normal[i * 3 + 2] * trueN[i * 3 + 2];
      expect(dot).toBeGreaterThan(0.9999);
      expect(Math.abs(res.albedo[i] - 0.45)).toBeLessThan(1e-4);
    }

    // Self-calibration optimizes (az0, el) on unshadowed surface to machine-precision re-render residual
    const Lskew = lightDirections(73.0, 42.0, [0, 90, 180, 270]);
    const cleanScans = rerender(trueN, trueAlb, Lskew, P);
    const cal = selfCalibrate(
      cleanScans,
      [0, 90, 180, 270],
      [valid, valid, valid, valid],
      W,
      H,
      { az0Seed: 90, elSeed: 30, rejection: 'none' }
    );
    expect(cal.residual).toBeLessThan(1e-5);
    expect(cal.el).toBeGreaterThanOrEqual(10);
    expect(cal.el).toBeLessThanOrEqual(70);
  });

  it('encodes lossless 8-bit and 16-bit big-endian PNGs that decode cleanly', async () => {
    const W = 8;
    const H = 6;
    const srgbOrig = new Float32Array(W * H * 3);
    for (let i = 0; i < srgbOrig.length; i++) {
      srgbOrig[i] = i / (srgbOrig.length - 1);
    }

    const png16 = encodePngFloat(srgbOrig, W, H, 3, 16);
    expect(png16[0]).toBe(137);
    expect(png16[1]).toBe(80);
    expect(png16[24]).toBe(16); // IHDR bit-depth = 16

    const decoded = await decodeImageBytesLinear(png16, 'test16.png', true, 1.0);
    expect(decoded.width).toBe(W);
    expect(decoded.height).toBe(H);
    expect(decoded.nativeBits).toBe(16);
    const srgbBack = linearToSrgbArray(decoded.rgb);
    for (let i = 0; i < srgbOrig.length; i++) {
      expect(Math.abs(srgbBack[i] - srgbOrig[i])).toBeLessThan(3 / 65535);
    }

    // Verify GL vs DX normal Y-flip
    const n = new Float32Array([0, 0.5, Math.sqrt(0.75)]);
    const glEnc = encodeNormal(n, new Uint8Array([1]), 1, false);
    const dxEnc = encodeNormal(n, new Uint8Array([1]), 1, true);
    expect(glEnc[1]).toBeCloseTo(0.75, 5);
    expect(dxEnc[1]).toBeCloseTo(0.25, 5);
  });

  it('solves Hungarian linearSumAssignment and exact 2D Euclidean distance transform', () => {
    const cost = [
      [4, 1, 3],
      [2, 0, 5],
      [3, 2, 2],
    ];
    const assign = linearSumAssignment(cost);
    expect(assign).toEqual([1, 0, 2]);
    const total = assign.reduce((acc, col, row) => acc + cost[row][col], 0);
    expect(total).toBe(5);

    const inv = new Uint8Array(25).fill(1);
    inv[12] = 0; // Center (2, 2) is zero
    const { dist } = distanceTransform2D(inv, 5, 5);
    expect(dist[12]).toBe(0);
    expect(dist[0]).toBeCloseTo(Math.hypot(2, 2), 5);
  });

  it('runs the full end-to-end pipeline on generated 4-rotation scans and produces all deliverables', async () => {
    const scans = generateSyntheticReliefScans(96);
    const cfg = structuredClone(DEFAULT_CONFIG);
    cfg.runtime.scale = 1.0;
    cfg.runtime.auto_crop = true;
    cfg.roughness.method = 'compare';

    const logs: string[] = [];
    const { summary, files } = await runPipeline(cfg, scans, (l) => logs.push(l));

    expect(summary.valid_px).toBeGreaterThan(500);
    expect(['left', 'right']).toContain(summary.light_side);
    expect(Math.max(...summary.residual_means)).toBeLessThan(0.08);

    const names = new Set(files.map((f) => f.name));
    expect(names.has('normal_gl.png')).toBe(true);
    expect(names.has('normal_dx.png')).toBe(true);
    expect(names.has('albedo_srgb.png')).toBe(true);
    expect(names.has('albedo.png')).toBe(true);
    expect(names.has('alpha.png')).toBe(true);
    expect(names.has('height.png')).toBe(true);
    expect(names.has('roughness.png')).toBe(true);
    expect(names.has('roughness_consensus.png')).toBe(true);
    expect(names.has('roughness_ggx.png')).toBe(true);
    expect(names.has('qa/report.txt')).toBe(true);

    const preview = files.find((f) => f.name === 'normal_gl.png')!;
    expect(preview.bits).toBe(16);
    expect(preview.previewData).toBeDefined();
    const ab = new ArrayBuffer(preview.previewData!.byteLength);
    new Uint8Array(ab).set(preview.previewData!);
    const parsed = UPNG.decode(ab);
    expect(parsed.width).toBe(summary.width);
    expect(parsed.height).toBe(summary.height);
  });

  it('estimates GGX, Beckmann, Ward and consensus roughness within physical bounds', () => {
    const W = 12;
    const H = 12;
    const P = W * H;
    const L = lightDirections(azimuthForLightSide('left'), 40, [0, 90, 180, 270]);
    const valid = new Uint8Array(P).fill(1);
    const normal = new Float32Array(P * 3);
    const albedo = new Float32Array(P).fill(0.25);
    for (let i = 0; i < P; i++) {
      normal[i * 3 + 2] = 1;
    }
    const scans = rerender(normal, albedo, L, P);
    const rcfg = DEFAULT_CONFIG.roughness;

    const maps = (['ggx', 'beckmann', 'ward'] as const).map((model) => {
      const est = estimateMicrofacetRoughness(scans, normal, L, valid, W, H, { model });
      return retargetBaseline(est.raw, est.confidence, valid, W, H, rcfg.baseline).map;
    });

    const cons = consensusRoughness(maps, P, rcfg.baseline, {
      minRoughness: rcfg.min_roughness,
      maxRoughness: rcfg.max_roughness,
    });
    for (let i = 0; i < P; i++) {
      expect(cons.consensus[i]).toBeGreaterThanOrEqual(rcfg.min_roughness);
      expect(cons.consensus[i]).toBeLessThanOrEqual(rcfg.max_roughness);
    }

    expect(azimuthForLightSide('left')).toBe(90);
    expect(azimuthForLightSide('right')).toBe(270);
    const ls = detectLightSide(
      scans.map((d) => ({ data: d, width: W, height: H })),
      [0, 1, 2, 3].map(() => ({ data: valid, width: W, height: H })),
      normal,
      valid,
      W,
      H
    );
    expect(['left', 'right']).toContain(ls.side);
  });
});

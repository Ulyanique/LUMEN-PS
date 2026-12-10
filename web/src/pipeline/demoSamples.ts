/**
 * Built-in browser demo scan sets:
 *  1. Real Kiwi Leaf 1200-dpi cropped scans from `public/samples/kiwi/k0..k3.jpg`
 *  2. Procedural Synthetic Embossed Botanical Seal (lossless PNG, exact 90-deg scanner cone lights)
 */
import { linearToSrgbArray } from './io';
import { lightDirections } from './lights';
import { clamp, getRotationMatrix2D, warpAffineFloat } from './math';
import { encodePngFloat } from './outputs';
import type { ScanRole } from './types';

export async function fetchKiwiSampleScans(): Promise<Record<'k0' | 'k1' | 'k2' | 'k3', { name: string; bytes: Uint8Array }>> {
  const roles = ['k0', 'k1', 'k2', 'k3'] as const;
  const entries = await Promise.all(
    roles.map(async (role) => {
      const resp = await fetch(`./samples/kiwi/${role}.jpg`);
      if (!resp.ok) throw new Error(`Failed to fetch sample ${role}.jpg (${resp.status})`);
      const buf = await resp.arrayBuffer();
      return [role, { name: `${role}.jpg`, bytes: new Uint8Array(buf) }] as const;
    })
  );
  return Object.fromEntries(entries) as Record<'k0' | 'k1' | 'k2' | 'k3', { name: string; bytes: Uint8Array }>;
}

/**
 * Generates a realistic 4-rotation lossless PNG scan set of an embossed botanical relief medallion
 * on a bright matte scanner platen, lit by a fixed scanner lamp at (az0=90 deg, el=38 deg).
 */
export function generateSyntheticReliefScans(size = 512): Record<'k0' | 'k1' | 'k2' | 'k3', { name: string; bytes: Uint8Array }> {
  const W = size;
  const H = size;
  const P = W * H;

  // 1. Construct subject heightfield, albedo, and mask in subject frame (k0)
  const height = new Float32Array(P);
  const albedo = new Float32Array(P * 3);
  const mask = new Uint8Array(P);

  const cx = W * 0.5;
  const cy = H * 0.5;
  const radius = W * 0.36;

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      const dx = (x - cx) / radius;
      const dy = (y - cy) / radius;
      // Leaf-like cordate / organic silhouette
      const ang = Math.atan2(dy, dx);
      const r = Math.hypot(dx, dy);
      const leafBoundary = 0.88 + 0.12 * Math.cos(3 * ang) + 0.06 * Math.sin(2 * ang);

      if (r <= leafBoundary) {
        mask[i] = 1;
        // Central midrib + branching lateral veins + fine micro-relief
        const midrib = Math.exp(-Math.pow(dx * 16, 2)) * (1.0 - 0.5 * Math.abs(dy)) * 2.8;
        const veinCoord = Math.abs(dx) * 9.0 - dy * 5.5;
        const secVeins =
          Math.pow(Math.max(0, Math.cos(veinCoord * Math.PI)), 10) *
          Math.exp(-r * 0.8) *
          1.4;
        const dome = Math.sqrt(Math.max(0, 1 - (r / leafBoundary) ** 2)) * 3.5;
        const ripple = 0.25 * Math.sin(dx * 28) * Math.cos(dy * 28);
        height[i] = dome + midrib + secVeins + ripple;

        // Organic green-amber botanical coloration
        const veinTint = clamp((midrib + secVeins) * 0.22, 0, 0.35);
        albedo[i * 3] = clamp(0.11 + veinTint * 0.5 + 0.03 * dy, 0.04, 0.8);
        albedo[i * 3 + 1] = clamp(0.22 + veinTint * 0.65 - 0.02 * r, 0.06, 0.85);
        albedo[i * 3 + 2] = clamp(0.06 + veinTint * 0.2, 0.02, 0.5);
      } else {
        // Bright white scanner platen
        albedo[i * 3] = 0.94;
        albedo[i * 3 + 1] = 0.94;
        albedo[i * 3 + 2] = 0.93;
      }
    }
  }

  // Compute subject-space surface normals from height gradients
  const normal = new Float32Array(P * 3);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (!mask[i]) {
        normal[i * 3 + 2] = 1.0;
        continue;
      }
      const xl = x > 0 ? x - 1 : x;
      const xr = x + 1 < W ? x + 1 : x;
      const yu = y > 0 ? y - 1 : y;
      const yd = y + 1 < H ? y + 1 : y;
      const dzdx = (height[y * W + xr] - height[y * W + xl]) * 0.5;
      const dzdy = (height[yd * W + x] - height[yu * W + x]) * 0.5;
      const nx = -dzdx;
      const ny = -dzdy;
      const nz = 1.0;
      const nrm = Math.hypot(nx, ny, nz);
      normal[i * 3] = nx / nrm;
      normal[i * 3 + 1] = ny / nrm;
      normal[i * 3 + 2] = nz / nrm;
    }
  }

  // Render 4 scans at rotations [0, 90, 180, 270] with light fixed in scanner frame (az0=90, el=38)
  const thetas = [0, 90, 180, 270];
  const L = lightDirections(90.0, 38.0, thetas);
  const roles: ('k0' | 'k1' | 'k2' | 'k3')[] = ['k0', 'k1', 'k2', 'k3'];
  const out = {} as Record<'k0' | 'k1' | 'k2' | 'k3', { name: string; bytes: Uint8Array }>;

  for (let k = 0; k < 4; k++) {
    const lx = L[k * 3];
    const ly = L[k * 3 + 1];
    const lz = L[k * 3 + 2];

    // Half vector for subtle GGX sheen along veins
    const hx = lx;
    const hy = ly;
    const hz = lz + 1.0;
    const hn = Math.hypot(hx, hy, hz);

    const subjectLin = new Float32Array(P * 3);
    for (let i = 0; i < P; i++) {
      if (!mask[i]) {
        subjectLin[i * 3] = albedo[i * 3];
        subjectLin[i * 3 + 1] = albedo[i * 3 + 1];
        subjectLin[i * 3 + 2] = albedo[i * 3 + 2];
        continue;
      }
      const nx = normal[i * 3];
      const ny = normal[i * 3 + 1];
      const nz = normal[i * 3 + 2];
      const ndotl = Math.max(0, nx * lx + ny * ly + nz * lz);
      const ndoth = Math.max(0, (nx * hx + ny * hy + nz * hz) / hn);
      const spec = 0.025 * Math.pow(ndoth, 18) * ndotl;

      subjectLin[i * 3] = clamp(albedo[i * 3] * ndotl + spec, 0, 1);
      subjectLin[i * 3 + 1] = clamp(albedo[i * 3 + 1] * ndotl + spec, 0, 1);
      subjectLin[i * 3 + 2] = clamp(albedo[i * 3 + 2] * ndotl + spec, 0, 1);
    }

    // Physical rotation on scanner bed: rotate subject by +k*90 deg (with realistic 0.4 deg hand-offset)
    const handOffsets = [0, 90.35, 179.7, 270.25];
    let scannedLin = subjectLin;
    if (k > 0) {
      const M = getRotationMatrix2D(cx, cy, -handOffsets[k], 1.0);
      // Fill border with platen white
      scannedLin = warpAffineFloat(subjectLin, W, H, M, W, H, 3, true);
      for (let i = 0; i < P; i++) {
        if (
          scannedLin[i * 3] === 0 &&
          scannedLin[i * 3 + 1] === 0 &&
          scannedLin[i * 3 + 2] === 0
        ) {
          scannedLin[i * 3] = 0.94;
          scannedLin[i * 3 + 1] = 0.94;
          scannedLin[i * 3 + 2] = 0.93;
        }
      }
    }

    const srgb = linearToSrgbArray(scannedLin);
    const pngBytes = encodePngFloat(srgb, W, H, 3, 8);
    out[roles[k]] = { name: `${roles[k]}.png`, bytes: pngBytes };
  }

  return out;
}

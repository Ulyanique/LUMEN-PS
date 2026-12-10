/**
 * Light-direction bookkeeping — spec §6.3.
 *
 * az_subject[k] = az0 - theta_k
 * el_subject[k] = el
 * L[k] = (cos(el)*cos(az_k), cos(el)*sin(az_k), sin(el))
 */

export function lightDirection(azDeg: number, elDeg: number): [number, number, number] {
  const az = (azDeg * Math.PI) / 180;
  const el = (elDeg * Math.PI) / 180;
  const c = Math.cos(el);
  return [c * Math.cos(az), c * Math.sin(az), Math.sin(el)];
}

/** Returns flat Float32Array of length N*3 for light vectors L[k] */
export function lightDirections(
  az0Deg: number,
  elDeg: number,
  thetasDeg: number[]
): Float32Array {
  const N = thetasDeg.length;
  const L = new Float32Array(N * 3);
  const el = (elDeg * Math.PI) / 180;
  const c = Math.cos(el);
  const s = Math.sin(el);
  for (let k = 0; k < N; k++) {
    const az = ((az0Deg - thetasDeg[k]) * Math.PI) / 180;
    L[k * 3] = c * Math.cos(az);
    L[k * 3 + 1] = c * Math.sin(az);
    L[k * 3 + 2] = s;
  }
  return L;
}

export function formatLightTable(
  L: Float32Array,
  thetasDeg?: number[],
  az0Deg?: number,
  elDeg?: number
): string {
  const lines = ['Light vectors L[k] (subject frame):'];
  if (az0Deg !== undefined && elDeg !== undefined) {
    lines.push(`  az0 = ${az0Deg.toFixed(3)} deg   el = ${elDeg.toFixed(3)} deg`);
  }
  const N = L.length / 3;
  for (let k = 0; k < N; k++) {
    const lx = L[k * 3];
    const ly = L[k * 3 + 1];
    const lz = L[k * 3 + 2];
    const norm = Math.hypot(lx, ly, lz);
    const az = (((Math.atan2(ly, lx) * 180) / Math.PI) % 360 + 360) % 360;
    const th =
      thetasDeg !== undefined
        ? `  theta=${thetasDeg[k] >= 0 ? '+' : ''}${thetasDeg[k].toFixed(2)}`
        : '';
    const fmt = (v: number) => (v >= 0 ? '+' : '') + v.toFixed(4);
    lines.push(
      `  L[${k}] = (${fmt(lx)}, ${fmt(ly)}, ${fmt(lz)})  |L|=${norm.toFixed(4)}  az=${az
        .toFixed(2)
        .padStart(6, ' ')}${th}`
    );
  }
  return lines.join('\n');
}

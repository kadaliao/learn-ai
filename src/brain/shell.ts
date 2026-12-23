// 大脑外壳：几个椭球与脑干的平滑并集，从中心向各方向求最外层交点，再叠加沟回。启动时算一次。
import * as THREE from 'three'
import { SimplexNoise } from 'three/addons/math/SimplexNoise.js'
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js'

type V = [number, number, number]
const PARTS: { c: V; r: V; k: number }[] = [ // k: 0 大脑皮层 1 小脑
  { c: [-33, 4, 16], r: [36, 34, 27], k: 0 }, { c: [4, 13, 18], r: [47, 35, 31], k: 0 }, { c: [40, 4, 15], r: [30, 27, 25], k: 0 },
  { c: [-9, -19, 32], r: [35, 14.5, 15], k: 0 }, { c: [42, -29, 11], r: [21, 13.5, 20], k: 1 },
]
const smin = (a: number, b: number, k: number) => { const h = Math.max(k - Math.abs(a - b), 0) / k; return Math.min(a, b) - h * h * k * 0.25 }
function sdf(x: number, y: number, z: number): [number, number] {
  let d = 1e9, cer = 1e9; const side = Math.abs(z)
  for (const p of PARTS) {
    const a = x - p.c[0], b = y - p.c[1], c = side - p.c[2], r = p.r
    const k0 = Math.hypot(a / r[0], b / r[1], c / r[2]), k1 = Math.hypot(a / r[0] ** 2, b / r[1] ** 2, c / r[2] ** 2) || 1e-6, e = k0 * (k0 - 1) / k1
    if (p.k) cer = Math.min(cer, e); else d = d > 1e8 ? e : smin(d, e, 9)
  }
  const t = Math.min(1, Math.max(0, (-24 - y) / 40)), stem = Math.hypot(x - (17 + t * 9), y - (-24 - t * 40), z) - (8.5 - t * 2.8)
  const body = smin(cer, stem, 5); return [smin(d, body, 2.5), d < body ? 0 : cer < stem ? 1 : 2]
}
export function bakeShell(detail = 58): THREE.BufferGeometry {
  let s = 1943; const noise = new SimplexNoise({ random: () => { s = (s * 16807) % 2147483647; return s / 2147483647 } })
  const n3 = (x: number, y: number, z: number) => noise.noise3d(x, y, z)
  let g: THREE.BufferGeometry = new THREE.IcosahedronGeometry(1, detail); g.deleteAttribute('normal'); g.deleteAttribute('uv'); g = mergeVertices(g, 1e-5)
  const p = g.getAttribute('position'), groove = new Float32Array(p.count), O: V = [4, -8, 0]
  for (let i = 0; i < p.count; i++) {
    const dx = p.getX(i), dy = p.getY(i), dz = p.getZ(i); let t = 92, kind = 0
    for (let k = 0; k < 46; k++) { const [d, q] = sdf(O[0] + dx * t, O[1] + dy * t, O[2] + dz * t); kind = q; if (Math.abs(d) < 0.04 || t < 6) break; t -= d * 0.8 }
    const x = O[0] + dx * t, y = O[1] + dy * t, z = O[2] + dz * t; let a = 0
    if (kind === 0) { const w = 0.046, u = n3(x * 0.03, y * 0.03, z * 0.03 + 7) * 0.7, v = n3(x * 0.03 + 20, y * 0.03, z * 0.03) * 0.7; const r1 = 1 - Math.abs(n3(x * w + u, y * w + v, z * w)), r2 = 1 - Math.abs(n3(x * w * 1.9 + v, y * w * 1.9 + u, z * w * 1.9)); a = r1 * r1 * 0.7 + r2 * r2 * 0.3; t += (0.5 - a) * 4.6 }  // 噪声过零处是沟
    else if (kind === 1) { a = 0.5 + 0.5 * Math.sin(y * 1.55 + n3(x * 0.05, y * 0.05, z * 0.05) * 2.2); t += (0.5 - a) * 1.3; a *= 0.85 }
    groove[i] = a; p.setXYZ(i, O[0] + dx * t, O[1] + dy * t, O[2] + dz * t)
  }
  g.setAttribute('groove', new THREE.BufferAttribute(groove, 1)); g.computeVertexNormals(); return g
}

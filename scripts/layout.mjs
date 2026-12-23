// 两套布局。脑：按功能区放进大脑外形；树：依赖深度即高度。全部确定性，改图才会变。
// 坐标系：x 前(-)→后(+)，y 下→上，z 左右半球。
export const BRAIN = { a: 66, b: 47, c: 50 }
const LOBE = { // 真实脑功能的呼应：视觉在枕叶，语言在颞叶，决策在额叶，根基在小脑与脑干
  roots: [[30, -36, 0], [14, -26, -16], [16, -28, 17]],
  learning: [[4, 32, -14], [18, 14, 0], [10, 30, 20]],
  senses: [[50, 10, 18], [46, 2, -20], [34, 26, -4]],
  language: [[2, 0, 38], [-18, -10, 34], [-10, 14, 32]],
  mind: [[-40, 10, 14], [-48, 14, -10], [-32, -10, 0]],
  horizon: [[-24, 32, -8], [-14, 6, -34], [12, 4, -38]],
}
const rng = s => () => { s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
export function layout({ regions, nodes, by }) {
  const r = rng(1943), out = new Map(), idx = {}, center = {}
  for (const [id, reg] of Object.entries(regions)) { const k = (idx[reg.lobe] = (idx[reg.lobe] ?? -1) + 1); center[id] = LOBE[reg.lobe][k] }
  // ---- 脑 ----
  const P = nodes.map(n => center[n.region].map(v => v + (r() - 0.5) * 22))
  const at = new Map(nodes.map((n, i) => [n.id, i]))
  const inside = p => {
    const y = p[1] < 0 ? p[1] * 1.12 : p[1]
    const d = Math.hypot(p[0] / BRAIN.a, y / BRAIN.b, p[2] / BRAIN.c)
    if (d > 0.9) for (let k = 0; k < 3; k++) p[k] *= 0.9 / d
  }
  for (let it = 0; it < 420; it++) {
    const cool = 1 - it / 460, F = P.map(() => [0, 0, 0])
    for (let i = 0; i < P.length; i++) {
      for (let j = i + 1; j < P.length; j++) {
        const d = [0, 1, 2].map(k => P[i][k] - P[j][k]), L = Math.hypot(...d) || 0.01
        const same = nodes[i].region === nodes[j].region, R = same ? 11.5 : 15
        if (L < R) for (let k = 0; k < 3; k++) { const f = (d[k] / L) * (R - L) * 0.32; F[i][k] += f; F[j][k] -= f }
      }
      const c = center[nodes[i].region]
      for (let k = 0; k < 3; k++) F[i][k] += (c[k] - P[i][k]) * 0.035
      for (const p of nodes[i].prereqs) { const j = at.get(p); for (let k = 0; k < 3; k++) { const f = (P[j][k] - P[i][k]) * 0.004; F[i][k] += f; F[j][k] -= f } }
    }
    P.forEach((p, i) => { for (let k = 0; k < 3; k++) p[k] += F[i][k] * cool; inside(p) })
  }
  // ---- 树 ----
  const kids = new Map(nodes.map(n => [n.id, []])), parent = new Map()
  for (const n of nodes) {
    const c = n.prereqs.map(p => by.get(p)).sort((a, b) => (b.region === n.region) - (a.region === n.region) || b.depth - a.depth)
    parent.set(n.id, c[0]?.id ?? null); if (c[0]) kids.get(c[0].id).push(n.id)
  }
  const load = new Map(), size = id => { const s = 1 + kids.get(id).reduce((a, k) => a + size(k), 0); load.set(id, s); return s }
  const roots = nodes.filter(n => !parent.get(n.id)); roots.forEach(n => size(n.id))
  const lobeOrder = Object.keys(LOBE)
  const total = nodes.length, ang = new Map(); let cur = 0
  const walk = id => { // 每棵子树占一段与其规模成比例的扇区
    const a0 = cur; cur += 0.6 / total
    kids.get(id).sort((a, b) => lobeOrder.indexOf(by.get(a).lobe) - lobeOrder.indexOf(by.get(b).lobe) || by.get(a).year - by.get(b).year).forEach(walk)
    cur += 0.4 / total; ang.set(id, ((a0 + cur) / 2) * Math.PI * 2)
  }
  roots.sort((a, b) => load.get(b.id) - load.get(a.id)).forEach(n => walk(n.id))
  const maxD = Math.max(...nodes.map(n => n.depth))
  const T = nodes.map(n => {
    const h = n.depth / maxD, a = ang.get(n.id) + (r() - 0.5) * 0.12
    const spread = Math.pow(Math.sin(Math.min(1, h * 0.86 + 0.09) * Math.PI), 0.72)
    const leaf = 1 / Math.sqrt(load.get(n.id))         // 枝头往外伸，主干留在中间
    const rad = (4 + 60 * spread) * (0.28 + 0.72 * leaf)
    return [Math.cos(a) * rad, -52 + 108 * Math.pow(h, 0.86) + (r() - 0.5) * 5, Math.sin(a) * rad]
  })
  for (let it = 0; it < 160; it++) for (let i = 0; i < T.length; i++) for (let j = i + 1; j < T.length; j++) {
    const d = [0, 1, 2].map(k => T[i][k] - T[j][k]), L = Math.hypot(...d) || 0.01
    if (L < 11) { const f = ((11 - L) / L) * 0.22; for (const k of [0, 1, 2]) { const w = k === 1 ? 0.35 : 1; T[i][k] += d[k] * f * w; T[j][k] -= d[k] * f * w } }
  }
  const round = v => v.map(x => Math.round(x * 100) / 100)
  nodes.forEach((n, i) => out.set(n.id, { brain: round(P[i]), tree: round(T[i]), parent: parent.get(n.id), load: load.get(n.id) }))
  return out
}

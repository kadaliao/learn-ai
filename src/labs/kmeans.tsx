import { useMemo, useRef, useState } from 'react'
import { C, gauss, LabFrame, reducedMotion, rng, Slider, useCanvas, useLoop } from './kit'
import './kmeans.css'

export type P = [number, number]
const A = .62 // 舞池：宽 1，高 0.62
const COL = [C.cyan, C.orange, C.green, C.pink, C.yellow, C.violet, '#7df0e6', '#ff9ce0']
const d2 = (a: P, b: P) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
export const assign = (pts: P[], cs: P[]) => pts.map(p => cs.reduce((b, c, i) => d2(p, c) < d2(p, cs[b]) ? i : b, 0))
export const update = (pts: P[], cs: P[], as: number[]): P[] => cs.map((c, k) => { let x = 0, y = 0, n = 0; pts.forEach((p, i) => { if (as[i] === k) { x += p[0]; y += p[1]; n++ } }); return n ? [x / n, y / n] : c })
export const sse = (pts: P[], cs: P[], as: number[]) => pts.reduce((s, p, i) => s + d2(p, cs[as[i]]), 0)
export function plusplus(pts: P[], k: number, r: () => number): P[] { const cs: P[] = [[...pts[Math.floor(r() * pts.length)]]]; while (cs.length < k) { const w = pts.map(p => Math.min(...cs.map(c => d2(p, c)))), t = w.reduce((a, b) => a + b); let u = r() * t, i = 0; while (i < pts.length - 1 && (u -= w[i]) > 0) i++; cs.push([...pts[i]]) } return cs }
export function lloyd(pts: P[], cs: P[]) { let as = assign(pts, cs); for (let t = 0; t < 100; t++) { cs = update(pts, cs, as); const n = assign(pts, cs); if (n.every((v, i) => v === as[i])) break; as = n } return { cs, as, e: sse(pts, cs, as) } }
/** 半平面裁剪得到精确的 Voronoi 多边形 */
function voronoi(cs: P[], k: number) {
  let poly: P[] = [[0, 0], [1, 0], [1, A], [0, A]]
  cs.forEach((o, j) => { if (j === k || d2(o, cs[k]) < 1e-12) return; const s = (p: P) => d2(p, o) - d2(p, cs[k]), out: P[] = []; poly.forEach((p, i) => { const q = poly[(i + 1) % poly.length], a = s(p), b = s(q); if (a >= 0) out.push(p); if (a * b < 0) { const t = a / (a - b); out.push([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]) } }); poly = out })
  return poly
}
const clamp = (p: P): P => [Math.max(.02, Math.min(.98, p[0])), Math.max(.02, Math.min(A - .02, p[1]))]
const blobs = (cs: P[], n: number, s: number, seed: number) => { const r = rng(seed); return cs.flatMap(c => Array.from({ length: n }, () => clamp([c[0] + s * gauss(r), c[1] + s * gauss(r)]))) }
interface Scene { name: string; pts: P[]; init: P[] }
export const SCENES: Scene[] = [
  { name: '坏的开场', pts: blobs([[.17, .3], [.6, .14], [.84, .3], [.62, .5]], 26, .043, 5), init: [[.13, .2], [.2, .4], [.7, .3], [.12, .34]] },
  { name: '好的开场', pts: blobs([[.17, .3], [.6, .14], [.84, .3], [.62, .5]], 26, .043, 5), init: [[.35, .3], [.5, .06], [.92, .42], [.45, .56]] },
  { name: '两弯月牙', pts: (() => { const r = rng(8); return Array.from({ length: 110 }, (_, i): P => { const a = r() * Math.PI, up = i % 2; return clamp([(up ? .4 : .6) + .24 * Math.cos(a) + .014 * gauss(r), (up ? .36 : .27) + (up ? -1 : 1) * .22 * Math.sin(a) + .014 * gauss(r)]) }) })(), init: [[.3, .1], [.7, .5]] },
  { name: '空舞池', pts: [], init: [[.3, .3], [.7, .3], [.5, .5]] },
]

export default function Kmeans() {
  const [si, setSi] = useState(0), [pts, setPts] = useState(SCENES[0].pts), [cs, setCs] = useState<P[]>(SCENES[0].init), [as, setAs] = useState<number[]>([]), [phase, setPhase] = useState<0 | 1 | 2>(0) // 0 该分配 1 该更新 2 已收敛
  const [auto, setAuto] = useState(false), [hist, setHist] = useState<number[]>([]), [mv, setMv] = useState(false), [rounds, setRounds] = useState(0)
  const view = useRef<P[]>(cs), acc = useRef(0), hold = useRef(-1), seed = useRef(11), [, tick] = useState(0)
  const k = cs.length, labels = as.length === pts.length ? as : []
  const best = useMemo(() => { if (pts.length < k) return 0; const r = rng(77); return Math.min(...Array.from({ length: 24 }, () => lloyd(pts, plusplus(pts, k, r)).e)) }, [pts, k])
  const moveTo = (n: P[]) => { setCs(n); if (reducedMotion() || n.length !== view.current.length) { view.current = n; tick(v => v + 1) } else setMv(true) }
  const fresh = (p: P[], c: P[]) => { setPts(p); view.current = c; setCs(c); setAs([]); setPhase(0); setHist([]); setAuto(false); setRounds(0); setMv(false) }
  const doAssign = (c = cs) => { const n = assign(pts, c), same = labels.length > 0 && n.every((v, i) => v === labels[i]); setAs(n); setHist(h => [...h, sse(pts, c, n)]); setPhase(same ? 2 : 1); if (same) setAuto(false); return n }
  const step = () => { if (!pts.length) return; if (phase === 1) { const n = update(pts, cs, labels); moveTo(n); setHist(h => [...h, sse(pts, n, labels)]); setPhase(0); setRounds(r => r + 1) } else doAssign() }
  const reinit = (pp: boolean) => { if (pts.length < k) return; const r = rng(seed.current++); fresh(pts, pp ? plusplus(pts, k, r) : Array.from({ length: k }, () => clamp([r(), r() * A]))) }
  const setK = (n: number) => { const r = rng(seed.current++); fresh(pts, Array.from({ length: n }, (_, i) => cs[i] ?? clamp([.1 + .8 * r(), A * (.1 + .8 * r())]))) }
  const { ref } = useCanvas(w => Math.round(w * A), (c, w) => {
    const v = view.current
    if (labels.length) v.forEach((_, i) => { const q = voronoi(v, i); if (!q.length) return; c.beginPath(); q.forEach((p, j) => j ? c.lineTo(p[0] * w, p[1] * w) : c.moveTo(p[0] * w, p[1] * w)); c.closePath(); c.globalAlpha = .13; c.fillStyle = COL[i]; c.fill(); c.globalAlpha = .5; c.strokeStyle = COL[i]; c.lineWidth = 1; c.stroke(); c.globalAlpha = 1 })
    if (labels.length) pts.forEach((p, i) => { const o = v[labels[i]]; if (!o) return; c.globalAlpha = .3; c.strokeStyle = COL[labels[i]]; c.lineWidth = 1; c.beginPath(); c.moveTo(p[0] * w, p[1] * w); c.lineTo(o[0] * w, o[1] * w); c.stroke(); c.globalAlpha = 1 })
    const r = w < 420 ? 3.4 : 4.4; pts.forEach((p, i) => { c.fillStyle = labels.length ? COL[labels[i]] : C.haze; c.beginPath(); c.arc(p[0] * w, p[1] * w, r, 0, 7); c.fill() })
    v.forEach((p, i) => { const x = p[0] * w, y = p[1] * w; c.shadowColor = COL[i]; c.shadowBlur = 18; c.fillStyle = COL[i]; c.beginPath(); for (let q = 0; q < 8; q++) { const a = q / 8 * Math.PI * 2 - Math.PI / 2, R = q % 2 ? 6 : 14; c.lineTo(x + Math.cos(a) * R, y + Math.sin(a) * R) } c.closePath(); c.fill(); c.shadowBlur = 0; c.strokeStyle = C.field; c.lineWidth = 2; c.stroke(); c.fillStyle = C.field; c.beginPath(); c.arc(x, y, 2.6, 0, 7); c.fill() })
    if (!pts.length) { c.fillStyle = C.haze; c.font = '15px "Noto Sans SC Variable", sans-serif'; c.textAlign = 'center'; c.fillText('点一下撒一小撮客人，拖动可以连着撒', w / 2, w * A * .2); c.textAlign = 'left' }
  }, [pts, as, cs, view.current])
  const chart = useCanvas(82, (c, w, h) => {
    const top = Math.max(best * 1.2, ...hist) || 1, X = (i: number) => 4 + i / Math.max(10, hist.length - 1) * (w - 12), Y = (e: number) => h - 24 - e / top * (h - 32); c.font = '12px "Noto Sans SC Variable", sans-serif'
    if (best) { c.strokeStyle = C.yellow; c.setLineDash([4, 5]); c.beginPath(); c.moveTo(0, Y(best)); c.lineTo(w, Y(best)); c.stroke(); c.setLineDash([]) }
    c.strokeStyle = C.glow; c.lineWidth = 2; c.beginPath(); hist.forEach((e, i) => i ? c.lineTo(X(i), Y(e)) : c.moveTo(X(i), Y(e))); c.stroke(); hist.forEach((e, i) => { c.fillStyle = i % 2 ? C.orange : C.cyan; c.beginPath(); c.arc(X(i), Y(e), 3.5, 0, 7); c.fill() })
    c.fillStyle = C.haze; c.fillText('总距离平方（虚线：重开 24 次里最好的成绩）', 0, h - 3)
  }, [hist, best])
  useLoop(dt => {
    let far = 0; const q = 1 - Math.exp(-dt * 9)
    view.current = view.current.map((p, i) => { const t = cs[i] ?? p; far = Math.max(far, d2(p, t)); return [p[0] + (t[0] - p[0]) * q, p[1] + (t[1] - p[1]) * q] })
    if (far < 1e-6) { view.current = cs; setMv(false) } tick(n => n + 1)
  }, mv, ref)
  useLoop(dt => { acc.current += dt; if (acc.current > (reducedMotion() ? .3 : .65)) { acc.current = 0; step() } }, auto && phase < 2, ref)
  const pt = (e: React.PointerEvent): P => { const r = ref.current!.getBoundingClientRect(); return clamp([(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.width]) }
  const spray = (p: P) => { const n = 3, add = Array.from({ length: n }, () => clamp([p[0] + .018 * gauss(Math.random), p[1] + .018 * gauss(Math.random)])); setPts(o => [...o, ...add].slice(-400)); setAs([]); setHist([]); setPhase(0); setRounds(0) }
  const last = useRef<P>([0, 0])
  const down = (e: React.PointerEvent<HTMLCanvasElement>) => { e.currentTarget.setPointerCapture(e.pointerId); const p = pt(e), i = cs.findIndex(c => d2(c, p) < .0016); hold.current = i >= 0 ? i : 99; last.current = p; setAuto(false); if (i < 0) spray(p) }
  const move = (e: React.PointerEvent) => {
    if (hold.current < 0) return; const p = pt(e)
    if (hold.current === 99) { if (d2(p, last.current) > .0016) { last.current = p; spray(p) } return }
    const n = cs.map((c, i) => i === hold.current ? p : c); view.current = n; setCs(n); if (pts.length) { setAs(assign(pts, n)); setHist([]); setPhase(1); setRounds(0) }
  }
  const e = hist.at(-1) ?? 0
  const say = () => {
    if (!pts.length) return '舞池空着。先在上面点几下撒些客人，再让领舞（星形）开始找位置。'
    if (!labels.length) return `${k} 位领舞已经站好，客人还没选边。点“下一步”，每个人都会走向离自己最近的那位。`
    if (phase === 2) {
      if (si === 2 && k === 2) return '收敛了，月牙却被拦腰切断。K 均值只认“离谁近”，边界永远是直线，看不懂弯弯的形状。'
      return e > best * 1.15 ? `舞步停了，但停错了地方：总距离是最好成绩的 ${(e / best).toFixed(1)} 倍。有的领舞在抢同一群人，有的一人带两群。它只会越走越好，不会回头重来，所以开场站位很要命。` : `${rounds} 轮就稳定了，而且是能找到的最好结果。再走一步，谁也不会动。`
    }
    return phase === 1 ? '分配：每个点跟了最近的领舞，直线就是各家地盘的边界。下一步，领舞要走到自己人的正中间。' : '更新：领舞挪到了重心。可他们一动，有些客人发现另一位更近了，得重新选。'
  }
  return <LabFrame title="K 均值舞会" hint="星星是领舞，圆点是客人。只有两个动作反复跳：客人选最近的领舞，领舞走到自己人中间。点空白处加客人，星星可以拖。">
    <div className="km-row">{SCENES.map((s, i) => <button key={s.name} className="lab-btn" aria-pressed={si === i} onClick={() => { setSi(i); fresh(s.pts, s.init) }}>{s.name}</button>)}</div>
    <canvas ref={ref} className="km-cv" role="img" aria-label={`${pts.length} 个点，${k} 个聚类中心`} onPointerDown={down} onPointerMove={move} onPointerUp={() => { hold.current = -1 }} onPointerCancel={() => { hold.current = -1 }} />
    <p className="km-say">{say()}</p>
    <canvas ref={chart.ref} role="img" aria-label="总距离平方随步骤下降" style={{ touchAction: 'pan-y' }} />
    <div className="lab-controls">
      <button className="lab-btn primary" disabled={!pts.length || phase === 2} onClick={() => { setAuto(false); step() }}>{phase === 2 ? '已经稳定' : phase === 1 ? '下一步：领舞走到中间' : '下一步：客人选领舞'}</button>
      <button className="lab-btn" disabled={!pts.length || phase === 2} onClick={() => setAuto(!auto)}>{auto ? '暂停' : '一直跳到停'}</button>
      <button className="lab-btn" disabled={pts.length < k} onClick={() => reinit(false)}>随机重站</button><button className="lab-btn" disabled={pts.length < k} onClick={() => reinit(true)}>用 K-means++ 站位</button>
      <Slider label="领舞人数 K" value={k} min={1} max={8} onChange={setK} />
    </div>
  </LabFrame>
}

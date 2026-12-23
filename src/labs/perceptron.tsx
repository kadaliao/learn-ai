import { useMemo, useRef, useState } from 'react'
import { C, gauss, LabFrame, rng, useCanvas, useLoop } from './kit'
import './perceptron.css'

type V = [number, number]
export interface Pt { x: V; y: 1 | -1 }
type W3 = [number, number, number] // w1 w2 b
const X = 2, Y = 1.3
export const act = (w: W3, p: Pt) => w[0] * p.x[0] + w[1] * p.x[1] + w[2]
const bad = (w: W3, p: Pt) => act(w, p) * p.y <= 0
export const learn = (w: W3, p: Pt): W3 => [w[0] + p.y * p.x[0], w[1] + p.y * p.x[1], w[2] + p.y]
/** 两类点的凸包是否能被一条直线严格分开（分离轴定理） */
export function separable(pts: Pt[]) {
  const A = pts.filter(p => p.y > 0).map(p => p.x), B = pts.filter(p => p.y < 0).map(p => p.x); if (!A.length || !B.length) return true
  const axes: V[] = []; const all = [...A, ...B]
  for (let i = 0; i < all.length; i++) for (let j = i + 1; j < all.length; j++) { const d: V = [all[j][0] - all[i][0], all[j][1] - all[i][1]]; if (Math.hypot(...d) > 1e-9) axes.push([-d[1], d[0]], d) }
  return axes.some(n => { const f = (S: V[]) => S.map(p => p[0] * n[0] + p[1] * n[1]), a = f(A), b = f(B); return Math.min(...a) > Math.max(...b) + 1e-9 || Math.min(...b) > Math.max(...a) + 1e-9 })
}
const cloud = (seed: number): Pt[] => { const r = rng(seed); return Array.from({ length: 22 }, (_, i): Pt => { const y = i % 2 ? 1 : -1; return { x: [y * .78 + .34 * gauss(r), y * .42 + .3 * gauss(r)], y } }).map(p => ({ ...p, x: [Math.max(-1.9, Math.min(1.9, p.x[0])), Math.max(-1.2, Math.min(1.2, p.x[1]))] as V })).filter(p => p.y * (p.x[0] + .7 * p.x[1]) > .16) }
const XOR: Pt[] = [{ x: [1, 1], y: -1 }, { x: [1, -1], y: 1 }, { x: [-1, 1], y: 1 }, { x: [-1, -1], y: -1 }]
const AND: Pt[] = [{ x: [1, 1], y: 1 }, { x: [1, -1], y: -1 }, { x: [-1, 1], y: -1 }, { x: [-1, -1], y: -1 }]
const START: W3 = [-.7, 1.1, .3]
interface S { w: W3; prev: W3 | null; hit: number; at: number; n: number; seen: Map<string, number>; loop: [number, number] | null; hist: number[] }
const init = (w: W3): S => ({ w, prev: null, hit: -1, at: 0, n: 0, seen: new Map(), loop: null, hist: [] })
export function next(s: S, pts: Pt[]): S {
  const k = pts.findIndex((_, i) => bad(s.w, pts[(s.at + i) % pts.length])); if (k < 0) return { ...s, hit: -1, prev: null }
  const i = (s.at + k) % pts.length, w = learn(s.w, pts[i]), at = (i + 1) % pts.length, key = [...w.map(v => v.toFixed(8)), at].join(), n = s.n + 1
  const seen = new Map(s.seen), was = seen.get(key); if (was === undefined && seen.size < 3000) seen.set(key, n)
  return { w, prev: s.w, hit: i, at, n, seen, loop: s.loop ?? (was !== undefined ? [was, n] : null), hist: [...s.hist, pts.filter(p => bad(w, p)).length].slice(-400) }
}

export default function Perceptron() {
  const [preset, setPreset] = useState(0), [pts, setPts] = useState(() => cloud(4)), [s, setS] = useState(() => init(START)), [cls, setCls] = useState<1 | -1>(1), [auto, setAuto] = useState(false), acc = useRef(0), drag = useRef(-1)
  const sep = useMemo(() => separable(pts), [pts]), errs = pts.filter(p => bad(s.w, p)).length, done = errs === 0
  const load = (i: number) => { setPreset(i); setPts([cloud(4), AND, XOR][i]); setS(init(i ? [0, 0, 0] : START)); setAuto(false) }
  const step = () => { const n = next(s, pts); setS(n); if (!pts.some(p => bad(n.w, p))) setAuto(false) }
  const { ref } = useCanvas(w => Math.round(w * Y / X), (c, w, h) => {
    const u = w / 2 / X, P = (x: number, y: number): V => [w / 2 + x * u, h / 2 - y * u], n = Math.hypot(s.w[0], s.w[1])
    const half = (v: W3): V[] => { // 正侧半平面与画面的交
      const box: V[] = [[-X, -Y], [X, -Y], [X, Y], [-X, Y]], f = (p: V) => v[0] * p[0] + v[1] * p[1] + v[2], o: V[] = []
      box.forEach((p, i) => { const q = box[(i + 1) % 4], a = f(p), b = f(q); if (a >= 0) o.push(p); if (a * b < 0) { const t = a / (a - b); o.push([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]) } }); return o
    }
    const poly = (o: V[]) => { c.beginPath(); o.forEach((p, i) => i ? c.lineTo(...P(...p)) : c.moveTo(...P(...p))); c.closePath() }
    c.fillStyle = 'rgba(255,157,69,.12)'; c.fillRect(0, 0, w, h); const hp = half(s.w); if (hp.length) { poly(hp); c.fillStyle = C.field; c.fill(); c.fillStyle = 'rgba(92,200,255,.15)'; c.fill() }
    c.strokeStyle = 'rgba(109,99,156,.35)'; c.lineWidth = 1; c.beginPath(); c.moveTo(...P(-X, 0)); c.lineTo(...P(X, 0)); c.moveTo(...P(0, -Y)); c.lineTo(...P(0, Y)); c.stroke()
    const bound = (v: W3, col: string, lw: number, dash: number[]) => { const m = Math.hypot(v[0], v[1]); if (m < 1e-9) return; const px = -v[2] * v[0] / m / m, py = -v[2] * v[1] / m / m, dx = -v[1] / m * 9, dy = v[0] / m * 9; c.setLineDash(dash); c.strokeStyle = col; c.lineWidth = lw; c.beginPath(); c.moveTo(...P(px - dx, py - dy)); c.lineTo(...P(px + dx, py + dy)); c.stroke(); c.setLineDash([]) }
    if (s.prev) bound(s.prev, C.mist, 1.5, [5, 6]); c.shadowColor = C.glow; c.shadowBlur = 8; bound(s.w, C.glow, 2.5, []); c.shadowBlur = 0
    if (n > 1e-9) { // 权重向量：立在分界线上，垂直指向“蓝”的一侧
      let bx = -s.w[2] * s.w[0] / n / n, by = -s.w[2] * s.w[1] / n / n; bx = Math.max(-X * .8, Math.min(X * .8, bx)); by = Math.max(-Y * .8, Math.min(Y * .8, by))
      const L = .32 + .12 * Math.min(4, n), q = P(bx + s.w[0] / n * L, by + s.w[1] / n * L), a = Math.atan2(-s.w[1], s.w[0]); c.strokeStyle = c.fillStyle = C.yellow; c.lineWidth = 3; c.beginPath(); c.moveTo(...P(bx, by)); c.lineTo(...q); c.stroke()
      c.beginPath(); c.moveTo(q[0] + 9 * Math.cos(a), q[1] + 9 * Math.sin(a)); c.lineTo(q[0] + 7 * Math.cos(a + 2.3), q[1] + 7 * Math.sin(a + 2.3)); c.lineTo(q[0] + 7 * Math.cos(a - 2.3), q[1] + 7 * Math.sin(a - 2.3)); c.fill()
    }
    pts.forEach((p, i) => {
      const [x, y] = P(...p.x), r = 6.5; c.fillStyle = p.y > 0 ? C.cyan : C.orange; c.beginPath(); if (p.y > 0) c.arc(x, y, r, 0, 7); else c.rect(x - r + 1, y - r + 1, 2 * r - 2, 2 * r - 2); c.fill()
      if (bad(s.w, p)) { c.strokeStyle = C.pink; c.lineWidth = 2; c.beginPath(); c.arc(x, y, 11, 0, 7); c.stroke() }
      if (i === s.hit) { c.strokeStyle = C.yellow; c.lineWidth = 2; c.beginPath(); c.arc(x, y, 16, 0, 7); c.stroke() }
    })
  }, [pts, s])
  useLoop(dt => { acc.current += dt; if (acc.current > .22) { acc.current = 0; step() } }, auto, ref)
  const pt = (e: React.PointerEvent): V => { const r = ref.current!.getBoundingClientRect(); return [((e.clientX - r.left) / r.width * 2 - 1) * X, (1 - (e.clientY - r.top) / r.height * 2) * Y] }
  const change = (p: Pt[]) => { setPts(p); setPreset(-1); setS(o => ({ ...init(o.w) })) }
  const down = (e: React.PointerEvent<HTMLCanvasElement>) => { e.currentTarget.setPointerCapture(e.pointerId); const q = pt(e), i = pts.findIndex(p => Math.hypot(p.x[0] - q[0], p.x[1] - q[1]) < .16); if (i >= 0) drag.current = i; else { drag.current = pts.length; change([...pts, { x: q, y: cls }]) } }
  const move = (e: React.PointerEvent) => { if (drag.current < 0) return; const q = pt(e), cl: V = [Math.max(-1.93, Math.min(1.93, q[0])), Math.max(-1.23, Math.min(1.23, q[1]))]; change(pts.map((p, i) => i === drag.current ? { ...p, x: cl } : p)) }
  const nextBad = pts.length ? pts.findIndex((_, i) => bad(s.w, pts[(s.at + i) % pts.length])) : -1, focus = s.hit >= 0 ? pts[s.hit] : nextBad >= 0 ? pts[(s.at + nextBad) % pts.length] : pts[0], wv = s.hit >= 0 && s.prev && !done ? s.prev : s.w, z = focus ? act(wv, focus) : 0
  const say = () => {
    if (!pts.length) return '还没有教材。选一种颜色，在图上点几下。'
    if (s.loop) return `看，第 ${s.loop[1]} 步之后的权重和第 ${s.loop[0]} 步之后一模一样。它在转圈，永远学不会。1969 年明斯基和佩珀特在《感知机》里指出了这类局限，浇凉了一代人的热情。`
    if (!sep && s.n > 30) return `改了 ${s.n} 次还是有错。两类点互相交错，没有任何一条直线能分开；感知机不会认输，只会一直改下去。`
    if (done) return s.n ? `学会了，一共挨了 ${s.n} 次纠正。只要数据能用直线分开，感知机保证在有限步内停下来。往对面的地盘里丢个点，再考考它。` : '一上来就全对，没有什么可学的。它只从错误里学习。'
    if (s.hit < 0) return `现在有 ${errs} 个点站错了边（粉圈）。点“纠正一次”，它会挑一个错点，把黄色的权重箭头朝正确方向掰一下。`
    return `刚才${pts[s.hit]?.y > 0 ? '这个蓝点被判成了橙，所以把它的坐标加到权重上，箭头朝它转过去' : '这个橙点被判成了蓝，所以从权重里减去它的坐标，箭头从它身边转开'}。虚线是改之前的分界。还剩 ${errs} 个错。`
  }
  const wid = (v: number) => 1 + Math.min(7, Math.abs(v) * 2), col = (v: number) => v >= 0 ? C.cyan : C.orange, f = (v: number) => v.toFixed(2)
  return <LabFrame title="教一个神经元" hint="蓝圆是一类，橙方是另一类。点图加点，拖动可以挪点。神经元只会画一条直线，判错一个就改一次。">
    <div className="pc-row">{['两堆点', '与（AND）', '异或（XOR）'].map((n, i) => <button key={n} className="lab-btn" aria-pressed={preset === i} onClick={() => load(i)}>{n}</button>)}</div>
    <canvas ref={ref} className="pc-cv" role="img" aria-label={`${pts.length} 个点，其中 ${errs} 个被判错`} onPointerDown={down} onPointerMove={move} onPointerUp={() => { drag.current = -1 }} onPointerCancel={() => { drag.current = -1 }} />
    <p className="pc-say">{say()}</p>
    {focus && <svg className="pc-net" viewBox="0 0 420 150" role="img" aria-label={`对当前点的计算：加权和 ${f(z)}`}>
      {[focus.x[0], focus.x[1], 1].map((v, i) => { const y = 26 + i * 49; return <g key={i}><path d={`M66 ${y}C130 ${y} 150 75 206 75`} fill="none" stroke={col(wv[i])} strokeWidth={wid(wv[i])} opacity=".8" /><circle cx="48" cy={y} r="19" fill={C.raised} /><text x="48" y={y + 4.5} textAnchor="middle">{i < 2 ? f(v) : '1'}</text><text x="78" y={y + (i === 2 ? 20 : -7)} className="dim">{['w₁', 'w₂', 'b'][i]} = {f(wv[i])}</text></g> })}
      <circle cx="228" cy="75" r="25" fill={C.raised} stroke={C.glow} /><text x="228" y="79" textAnchor="middle">{f(z)}</text><text x="228" y="120" textAnchor="middle" className="dim">加权和</text>
      <path d="M253 75H318" stroke={col(z)} strokeWidth="3" /><path d="M274 88h12v-26h12" fill="none" stroke={C.haze} strokeWidth="1.5" />
      <circle cx="338" cy="75" r="17" fill={z > 0 ? C.cyan : C.orange} /><text x="338" y="120" textAnchor="middle" className="dim">它说{z > 0 ? '蓝' : '橙'}，其实{focus.y > 0 ? '蓝' : '橙'}</text></svg>}
    <div className="lab-readout"><span>纠正次数<b>{s.n}</b></span><span>还错着<b>{errs} / {pts.length}</b></span><span>能否用直线分开<b>{sep ? '能' : '不能'}</b></span></div>
    <div className="lab-controls">
      <button className="lab-btn primary" disabled={done} onClick={() => { setAuto(false); step() }}>纠正一次</button><button className="lab-btn" disabled={done} onClick={() => setAuto(!auto)}>{auto ? '暂停' : '一直教下去'}</button>
      <button className="lab-btn" onClick={() => { setS(init(preset > 0 ? [0, 0, 0] : START)); setAuto(false) }}>让它忘光</button>
      <button className="lab-btn" aria-pressed={cls === 1} onClick={() => setCls(1)}><i className="pc-dot" style={{ '--c': C.cyan } as React.CSSProperties} />加蓝点</button><button className="lab-btn" aria-pressed={cls === -1} onClick={() => setCls(-1)}><i className="pc-dot sq" style={{ '--c': C.orange } as React.CSSProperties} />加橙点</button><button className="lab-btn" onClick={() => { change([]); setAuto(false) }}>清空</button>
    </div>
  </LabFrame>
}

import { useEffect, useMemo, useRef, useState } from 'react'
import { C, gauss, LabFrame, rng, Slider, useCanvas, useLoop } from './kit'
import './polynomial-fit.css'

export type P2 = [number, number]
const MAXD = 14, NOISE = .22, f0 = (x: number) => .85 * Math.sin(2.6 * x + .3) + .25 * x
/** 切比雪夫基：和 1,x,x²… 张成同一个空间，数值上稳得多 */
const basis = (x: number, d: number) => { const o = [1, x]; for (let k = 2; k <= d; k++) o.push(2 * x * o[k - 1] - o[k - 2]); return o.slice(0, d + 1) }
/** 岭回归：对 [Φ; √λ·I] 做两遍 Gram-Schmidt QR，不惩罚常数项 */
export function fit(pts: P2[], d: number, lam: number) {
  const n = pts.length, A = pts.map(p => basis(p[0], d)), y = pts.map(p => p[1])
  if (lam > 0) for (let k = 1; k <= d; k++) { A.push(Array.from({ length: d + 1 }, (_, j) => j === k ? Math.sqrt(lam * n) * k : 0)); y.push(0) } // 次数越高罚得越重
  const m = d + 1, Q: number[][] = [], R = Array.from({ length: m }, () => Array<number>(m).fill(0))
  for (let j = 0; j < m; j++) {
    const v = A.map(r => r[j]), n0 = Math.hypot(...v)
    for (let pass = 0; pass < 2; pass++) for (let i = 0; i < j; i++) { const s = Q[i].reduce((a, q, k) => a + q * v[k], 0); R[i][j] += s; for (let k = 0; k < v.length; k++) v[k] -= s * Q[i][k] }
    const nn = Math.hypot(...v), ok = nn > 1e-10 * n0; R[j][j] = ok ? nn : 0; Q.push(v.map(q => ok ? q / nn : 0))
  }
  const w = Array<number>(m).fill(0), b = Q.map(q => q.reduce((a, v, k) => a + v * y[k], 0))
  for (let j = m - 1; j >= 0; j--) if (R[j][j]) { let s = b[j]; for (let k = j + 1; k < m; k++) s -= R[j][k] * w[k]; w[j] = s / R[j][j] }
  return w
}
export const ev = (w: number[], x: number) => basis(x, Math.max(1, w.length - 1)).reduce((s, b, i) => s + b * (w[i] ?? 0), 0)
export const mse = (w: number[], p: P2[]) => p.reduce((s, [x, y]) => s + (ev(w, x) - y) ** 2, 0) / p.length
export const sample = (n: number, seed: number): P2[] => { const r = rng(seed); return Array.from({ length: n }, (_, i) => { const x = Math.max(-1, Math.min(1, -1 + 2 * (i + .5 + (r() - .5) * .8) / n)); return [x, f0(x) + NOISE * gauss(r)] }) }
const TEST = sample(200, 9999)

export default function PolynomialFit() {
  const [deg, setDeg] = useState(9), [lamE, setLamE] = useState(-7), [n, setN] = useState(15), [seed, setSeed] = useState(3), [pts, setPts] = useState(() => sample(15, 3)), [ghost, setGhost] = useState(false), [show, setShow] = useState(false)
  const hold = useRef(-1), acc = useRef(0), lam = lamE <= -7 ? 0 : 10 ** lamE
  const w = useMemo(() => fit(pts, deg, lam), [pts, deg, lam])
  const curve = useMemo(() => Array.from({ length: MAXD }, (_, i) => { const v = fit(pts, i + 1, lam); return [mse(v, pts), mse(v, TEST)] }), [pts, lam])
  const others = useMemo(() => ghost ? Array.from({ length: 24 }, (_, i) => fit(sample(n, 5000 + i), deg, lam)) : [], [ghost, n, deg, lam])
  const [tr, te] = curve[deg - 1], best = curve.reduce((b, v, i) => v[1] < curve[b][1] ? i : b, 0) + 1
  const reseed = (k: number, s: number) => { setN(k); setSeed(s); setPts(sample(k, s)) }
  const YM = 1.75, sx = (x: number, W: number) => 14 + (x + 1) / 2 * (W - 28), sy = (y: number, h: number) => (1 - y / YM) / 2 * h
  const path = (c: CanvasRenderingContext2D, W: number, h: number, g: (x: number) => number) => { c.beginPath(); for (let i = 0; i <= 300; i++) { const x = -1 + i / 150, y = Math.max(-300, Math.min(h + 300, sy(g(x), h))); i ? c.lineTo(sx(x, W), y) : c.moveTo(sx(x, W), y) } c.stroke() }
  const main = useCanvas(W => Math.round(Math.min(340, W * .62)), (c, W, h) => {
    c.save(); c.beginPath(); c.rect(0, 0, W, h); c.clip()
    c.fillStyle = 'rgba(255,157,69,.34)'; for (const [x, y] of TEST) { c.beginPath(); c.arc(sx(x, W), sy(y, h), 2, 0, 7); c.fill() }
    c.strokeStyle = 'rgba(177,140,255,.3)'; c.lineWidth = 1.2; others.forEach(o => path(c, W, h, x => ev(o, x)))
    c.setLineDash([5, 6]); c.strokeStyle = C.haze; c.lineWidth = 1.5; path(c, W, h, f0); c.setLineDash([])
    c.strokeStyle = 'rgba(92,200,255,.45)'; c.lineWidth = 1; for (const [x, y] of pts) { c.beginPath(); c.moveTo(sx(x, W), sy(y, h)); c.lineTo(sx(x, W), sy(ev(w, x), h)); c.stroke() }
    c.strokeStyle = C.glow; c.shadowColor = C.violet; c.shadowBlur = 12; c.lineWidth = 2.6; path(c, W, h, x => ev(w, x)); c.shadowBlur = 0
    c.fillStyle = C.cyan; for (const [x, y] of pts) { c.beginPath(); c.arc(sx(x, W), sy(y, h), pts.length > 40 ? 4 : 5.5, 0, 7); c.fill() }
    c.restore()
  }, [pts, w, others])
  const err = useCanvas(150, (c, W, h) => {
    const L = 40, bot = h - 34, X = (d: number) => L + (d - 1) / (MAXD - 1) * (W - L - 12), lo = -3, hi = 1.5, Y = (v: number) => 6 + (hi - Math.max(lo, Math.min(hi, Math.log10(Math.max(1e-12, v))))) / (hi - lo) * (bot - 6)
    c.font = '11.5px "Noto Sans SC Variable", sans-serif'
    for (const e of [1, 0, -1, -2]) { c.strokeStyle = C.line; c.lineWidth = 1; c.beginPath(); c.moveTo(L, Y(10 ** e)); c.lineTo(W, Y(10 ** e)); c.stroke(); c.fillStyle = C.haze; c.fillText(String(10 ** e), 2, Y(10 ** e) + 4) }
    c.strokeStyle = C.yellow; c.setLineDash([3, 4]); c.beginPath(); c.moveTo(X(best), 6); c.lineTo(X(best), bot); c.stroke(); c.setLineDash([])
    c.fillStyle = 'rgba(236,232,255,.12)'; c.fillRect(X(deg) - 9, 2, 18, bot)
    ;[C.cyan, C.orange].forEach((col, k) => { c.strokeStyle = col; c.lineWidth = 2.2; c.beginPath(); curve.forEach((v, i) => i ? c.lineTo(X(i + 1), Y(v[k])) : c.moveTo(X(1), Y(v[k]))); c.stroke(); c.fillStyle = col; c.beginPath(); c.arc(X(deg), Y(curve[deg - 1][k]), 5, 0, 7); c.fill() })
    c.textAlign = 'center'; c.fillStyle = C.haze; for (let d = 1; d <= MAXD; d++) if (d % 2 || W > 420) { c.fillStyle = d === deg ? C.glow : C.haze; c.fillText(String(d), X(d), bot + 14) } c.fillStyle = C.haze; c.fillText('多项式次数（误差是均方误差，对数刻度）', (W + L) / 2, h - 4); c.textAlign = 'left'
  }, [curve, deg, best])
  useLoop(dt => { acc.current += dt; if (acc.current > .55) { acc.current = 0; if (deg >= MAXD) setShow(false); else setDeg(deg + 1) } }, show, main.ref)
  useEffect(() => { if (show) { acc.current = -.3; setDeg(1) } }, [show])
  const grab = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top; let b = -1, bd = 26
    pts.forEach((p, i) => { const d = Math.hypot(sx(p[0], r.width) - x, sy(p[1], r.height) - y); if (d < bd) { bd = d; b = i } }); hold.current = b; if (b >= 0) e.currentTarget.setPointerCapture(e.pointerId)
  }
  const drag = (e: React.PointerEvent) => { if (hold.current < 0) return; const r = main.ref.current!.getBoundingClientRect(), y = Math.max(-YM, Math.min(YM, (1 - (e.clientY - r.top) / r.height * 2) * YM)); setPts(pts.map((p, i) => i === hold.current ? [p[0], y] : p)) }
  const pickDeg = (e: React.PointerEvent) => { const r = err.ref.current!.getBoundingClientRect(); setShow(false); setDeg(Math.max(1, Math.min(MAXD, Math.round(1 + (e.clientX - r.left - 40) / (r.width - 52) * (MAXD - 1))))) }
  const say = () => {
    const x = te / tr
    if (deg <= 2 && te > curve[best - 1][1] * 1.6) return `${deg === 1 ? '一条直线' : '一个浅弯'}，对谁都不肯多看一眼。训练和测试都错得厉害：这是欠拟合。`
    if (deg + 1 >= pts.length && !lam) return `${pts.length} 个点，${deg + 1} 个系数：曲线刚好穿过每个训练点，训练误差几乎是零，测试误差却有 ${te > 99 ? Math.round(te).toLocaleString() : te.toFixed(2)}。它把噪声也背下来了。`
    if (x > 4 && te > 2.2 * NOISE ** 2) return `训练误差只有 ${tr.toFixed(3)}，测试误差是它的 ${x > 99 ? '上百' : x.toFixed(0)} 倍。为了讨好每个蓝点，曲线在没有点的地方开始抽搐。` + (n < 30 ? '试试拧一点正则，或者多给些数据。' : '')
    if (lam >= 1) return '正则拧太紧了，高次项全被压扁，14 次多项式也只能画出一条懒洋洋的线。'
    if (deg === best) return `这里是测试误差的谷底。训练误差还能继续降，但再往右，降下去的都是假成绩。`
    if (deg > 8 && lam) return `次数高达 ${deg}，曲线却很冷静：正则让每个系数都为自己的大小付费，没用的抖动就不划算了。`
    if (deg > 8) return `数据有 ${n} 个点时，${deg} 次多项式也折腾不出大乱子。数据本身就是一种约束。`
    return `还算稳当。测试误差 ${te.toFixed(3)}，最低点在 ${best} 次。灰色虚线是真相，平时你可看不到它。`
  }
  return <LabFrame title="过拟合剧场" hint="蓝点是给模型看的，橙色小点是藏起来的考题。把次数往上拧，看曲线从迟钝到聪明，再到神经质。蓝点可以上下拖。">
    <canvas ref={main.ref} className="pf-cv" role="img" aria-label={`${deg} 次多项式拟合，训练误差 ${tr.toFixed(3)}，测试误差 ${te.toFixed(3)}`} onPointerDown={grab} onPointerMove={drag} onPointerUp={() => { hold.current = -1 }} onPointerCancel={() => { hold.current = -1 }} />
    <div className="pf-key"><span><i style={{ background: C.cyan }} />训练误差<b>{tr < .0005 ? tr.toExponential(0) : tr.toFixed(3)}</b></span><span><i style={{ background: C.orange }} />测试误差<b>{te > 99 ? Math.round(te).toLocaleString() : te.toFixed(3)}</b></span><span><i style={{ background: C.yellow }} />测试最好的次数<b>{best}</b></span></div>
    <p className="pf-say">{say()}</p>
    <canvas ref={err.ref} className="pf-u" role="img" aria-label="训练与测试误差随多项式次数的变化" onPointerDown={e => { e.currentTarget.setPointerCapture(e.pointerId); pickDeg(e) }} onPointerMove={e => e.currentTarget.hasPointerCapture(e.pointerId) && pickDeg(e)} />
    <div className="lab-controls">
      <Slider label="多项式次数" value={deg} min={1} max={MAXD} onChange={v => { setShow(false); setDeg(v) }} />
      <Slider label="正则强度 λ" value={lamE} min={-7} max={1} step={.25} onChange={setLamE} format={v => v <= -7 ? '不加' : (10 ** v).toPrecision(1)} />
      <Slider label="训练点数量" value={n} min={8} max={80} onChange={v => reseed(v, seed)} />
      <button className="lab-btn primary" onClick={() => setShow(!show)}>{show ? '停' : '从 1 次演到 14 次'}</button><button className="lab-btn" onClick={() => reseed(n, seed + 1)}>重新采一批点</button><button className="lab-btn" aria-pressed={ghost} onClick={() => setGhost(!ghost)}>叠上 24 个平行世界</button>
    </div>
    {ghost && <p className="lab-hint" style={{ margin: '12px 0 0' }}>每条紫线都是同一个模型、换一批训练点拟合出来的。它们越散，方差越大；它们整体偏离虚线，就是偏差。</p>}
  </LabFrame>
}

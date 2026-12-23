// 在梦里练习：真实双摆用 RK4 积分；“世界模型”是从带噪经历里岭回归学出来的加速度函数，再用它自己往前滚。
import { useMemo, useRef, useState } from 'react'
import { C, LabFrame, Slider, gauss, rng, useCanvas, useLoop } from './kit'
import './double-pendulum-wm.css'

type S4 = number[]; type Acc = (s: S4) => readonly [number, number]
const G = 9.8, DT = .01, T = 12, STEPS = T / DT, LIMIT = .3
const truth: Acc = ([a, b, u, v]) => { const d = a - b, c = Math.cos(d), n = Math.sin(d), D = 3 - Math.cos(2 * d); return [(-3 * G * Math.sin(a) - G * Math.sin(a - 2 * b) - 2 * n * (v * v + u * u * c)) / D, 2 * n * (2 * u * u + 2 * G * Math.cos(a) + v * v * c) / D] }
function rk4(s: S4, f: Acc, h: number): S4 {
  const F = (q: S4) => { const [x, y] = f(q); return [q[2], q[3], x, y] }, add = (q: S4, k: S4, c: number) => q.map((z, i) => z + k[i] * c), a = F(s), b = F(add(s, a, h / 2)), c = F(add(s, b, h / 2)), d = F(add(s, c, h))
  return s.map((z, i) => { const v = z + h / 6 * (a[i] + 2 * b[i] + 2 * c[i] + d[i]); return i > 1 ? Math.max(-30, Math.min(30, v)) : v })
}
const WAVES: [number, number][] = []; for (let m = 0; m <= 5; m++) for (let n = -5; n <= 5; n++) if ((m > 0 || n > 0) && m + Math.abs(n) <= 6) WAVES.push([m, n])
const K = WAVES.length * 3
const phi = (s: S4) => { const o = new Float64Array(K), u = s[2] * s[2] * .1, v = s[3] * s[3] * .1; for (let i = 0; i < WAVES.length; i++) { const q = Math.sin(WAVES[i][0] * s[0] + WAVES[i][1] * s[1]); o[i * 3] = q; o[i * 3 + 1] = q * u; o[i * 3 + 2] = q * v } return o }
/** 看 N 帧（约 0.04 秒一帧）真实双摆，用岭回归拟合加速度 */
function learn(N: number, seed: number): Acc {
  const r = rng(seed * 17), A = Array.from({ length: K }, () => new Float64Array(K)), y = [new Float64Array(K), new Float64Array(K)]; let s: S4 = []
  for (let n = 0; n < N; n++) {
    if (n % 25 === 0) s = [(r() * 2 - 1) * 2.8, (r() * 2 - 1) * 2.8, (r() * 2 - 1) * 3, (r() * 2 - 1) * 3]
    for (let k = 0; k < 4; k++) s = rk4(s, truth, DT)
    const f = phi(s), t = truth(s).map(v => v + gauss(r) * .1)
    for (let i = 0; i < K; i++) { y[0][i] += f[i] * t[0]; y[1][i] += f[i] * t[1]; const row = A[i]; for (let j = 0; j <= i; j++) row[j] += f[i] * f[j] }
  }
  for (let i = 0; i < K; i++) A[i][i] += .01
  for (let i = 0; i < K; i++) for (let j = 0; j <= i; j++) { let q = A[i][j]; for (let k = 0; k < j; k++) q -= A[i][k] * A[j][k]; A[i][j] = i === j ? Math.sqrt(Math.max(q, 1e-12)) : q / A[j][j] }
  const [w0, w1] = y.map(b => { const x = b.slice(); for (let i = 0; i < K; i++) { for (let k = 0; k < i; k++) x[i] -= A[i][k] * x[k]; x[i] /= A[i][i] } for (let i = K - 1; i >= 0; i--) { for (let k = i + 1; k < K; k++) x[i] -= A[k][i] * x[k]; x[i] /= A[i][i] } return x })
  return q => { const f = phi(q); let a = 0, b = 0; for (let i = 0; i < K; i++) { a += f[i] * w0[i]; b += f[i] * w1[i] } return [a, b] }
}
const tip = (s: S4) => [Math.sin(s[0]) + Math.sin(s[1]), Math.cos(s[0]) + Math.cos(s[1])]
const DATA = [30, 60, 100, 200, 300, 600, 1000, 2000, 3000, 6000], GAPS = [.25, .5, 1, 1.5, 2, 3, 4, 6, Infinity]
const POSES: [string, S4][] = [['轻轻一推', [.4, .55, 0, 0]], ['拉到一边', [1.3, 1.7, 0, 0]], ['举过头顶', [2.3, 2.7, 0, 0]]]

export default function DoublePendulumWm() {
  const [start, setStart] = useState<S4>(POSES[1][1]), [di, setDi] = useState(3), [gi, setGi] = useState(8), [perfect, setPerfect] = useState(false), [seed, setSeed] = useState(1), [run, setRun] = useState(false)
  const clock = useRef(2.4), [t, setT] = useState(2.4), grab = useRef(0)
  const model = useMemo(() => learn(DATA[di], seed), [di, seed]), gap = GAPS[gi]
  const sim = useMemo(() => {
    const f = perfect ? truth : model, off = perfect ? .001 : 0, look = (s: S4) => [s[0] + off, s[1], s[2], s[3]], every = Math.round(gap / DT)
    let a = start, b = look(a); const real = [a], dream = [b], err = [0]; let lost = -1, ok = 0
    for (let i = 1; i <= STEPS; i++) { a = rk4(a, truth, DT); b = i % every === 0 ? look(a) : rk4(b, f, DT); const p = tip(a), q = tip(b), e = Math.hypot(p[0] - q[0], p[1] - q[1]); real.push(a); dream.push(b); err.push(e); if (e > LIMIT && lost < 0) lost = i * DT; if (e <= LIMIT) ok++ }
    return { real, dream, err, lost, ok: ok / STEPS }
  }, [start, model, gap, perfect])
  const at = Math.min(STEPS, Math.round(t / DT)), geo = (w: number, h: number) => ({ cx: w / 2, cy: h * .47, u: Math.min(h * .235, w * .23) })
  const { ref } = useCanvas(w => Math.min(330, Math.round(w * .8)), (c, w, h) => {
    const { cx, cy, u } = geo(w, h); c.lineCap = c.lineJoin = 'round'
    c.fillStyle = C.field; c.beginPath(); c.roundRect(0, 0, w, h, [4, 22, 4, 22]); c.fill()
    const body = (list: S4[], col: string, dash: number[]) => {
      for (let i = Math.max(1, at - 130); i <= at; i++) { const p = tip(list[i - 1]), q = tip(list[i]); c.globalAlpha = .6 * (1 - (at - i) / 130); c.strokeStyle = col; c.lineWidth = 2; c.beginPath(); c.moveTo(cx + p[0] * u, cy + p[1] * u); c.lineTo(cx + q[0] * u, cy + q[1] * u); c.stroke() }
      c.globalAlpha = 1; const s = list[at], x = cx + Math.sin(s[0]) * u, y = cy + Math.cos(s[0]) * u, [tx, ty] = tip(s); c.setLineDash(dash); c.lineWidth = 3; c.beginPath(); c.moveTo(cx, cy); c.lineTo(x, y); c.lineTo(cx + tx * u, cy + ty * u); c.stroke(); c.setLineDash([])
      for (const [a, b, r] of [[x, y, 8], [cx + tx * u, cy + ty * u, 11]]) { c.beginPath(); c.arc(a, b, r, 0, 7); c.fillStyle = dash.length ? C.field : col; c.fill(); c.stroke() }
    }
    body(sim.dream, C.pink, [5, 6]); body(sim.real, C.cyan, []); c.fillStyle = C.glow; c.beginPath(); c.arc(cx, cy, 4, 0, 7); c.fill()
  }, [sim, at])
  const { ref: ec } = useCanvas(130, (c, w, h) => {
    const L = 8, B = 22, X = (i: number) => L + i / STEPS * (w - L - 8), Y = (e: number) => h - B - Math.min(1, Math.sqrt(e / 4)) * (h - B - 20)
    c.font = '12px sans-serif'; c.textAlign = 'left'; c.fillStyle = C.haze; c.fillText('梦与现实差多远', L, 12); c.textAlign = 'center'; for (const s of [3, 6, 9]) c.fillText(s + ' 秒', X(s / DT), h - 5)
    if (gap < T) { c.strokeStyle = C.green; c.globalAlpha = .6; c.lineWidth = 1; c.beginPath(); for (let s = gap; s < T; s += gap) { c.moveTo(X(s / DT), h - B); c.lineTo(X(s / DT), h - B - 8) } c.stroke(); c.globalAlpha = 1 }
    c.strokeStyle = C.haze; c.setLineDash([3, 5]); c.lineWidth = 1; c.beginPath(); c.moveTo(L, Y(LIMIT)); c.lineTo(w - 8, Y(LIMIT)); c.stroke(); c.setLineDash([])
    const line = (to: number, col: string, lw: number) => { c.strokeStyle = col; c.lineWidth = lw; c.beginPath(); for (let i = 0; i <= to; i += 4) c.lineTo(X(i), Y(sim.err[i])); c.stroke() }
    line(STEPS, '#5b3560', 1.5); line(at, C.pink, 2.5); c.fillStyle = C.pink; c.beginPath(); c.arc(X(at), Y(sim.err[at]), 4.5, 0, 7); c.fill()
  }, [sim, at, gap])
  const go = (v: number) => { clock.current = v; setT(v) }
  useLoop(dt => { const v = clock.current + dt; if (v >= T) { go(T); setRun(false) } else go(v) }, run, ref)
  const pull = (e: React.PointerEvent, first: boolean) => {
    const b = ref.current!.getBoundingClientRect(), { cx, cy, u } = geo(b.width, b.height), x = (e.clientX - b.left - cx) / u, y = (e.clientY - b.top - cy) / u, cur = first ? sim.real[at] : start, jx = Math.sin(cur[0]), jy = Math.cos(cur[0])
    if (first) grab.current = Math.hypot(x - jx, y - jy) < Math.hypot(x - tip(cur)[0], y - tip(cur)[1]) ? 1 : 2
    setRun(false); go(0); setStart(grab.current === 1 ? [Math.atan2(x, y), cur[1], 0, 0] : [cur[0], Math.atan2(x - jx, y - jy), 0, 0])
  }
  const lost = sim.lost, gapped = gap < T
  const say = perfect ? (lost < 0 ? (gapped ? '方程完美，又经常睁眼看看，梦和现实贴得严丝合缝。' : '方程完美，摆得也温和，千分之一弧度的误差一直没长大。把它举过头顶再试。') : `方程一个字都没错，只是起点差了千分之一弧度，${lost.toFixed(1)} 秒后照样分道扬镳。这是混沌，不是模型的错，只能靠重新观测来救。`)
    : lost < 0 ? `整整 ${T} 秒，梦都没有走样。${gapped ? '每次睁眼都把误差清零，来不及越滚越大。' : di > 6 ? '经历够多，动作又温和，可以放心在梦里练。' : ''}`
      : gapped ? `每隔 ${gap} 秒睁一次眼，梦有 ${Math.round(sim.ok * 100)}% 的时间可信。${sim.ok < .8 ? '还不够，要么多看几眼，要么先把模型练好。' : '模型不用完美，只要睁眼的间隔短于它走样的时间。'}`
        : `只看过 ${DATA[di]} 帧的模型，闭着眼能准 ${lost.toFixed(1)} 秒，之后就是胡编。${lost < 1 ? '每一步的小错会喂给下一步，越滚越大。' : '在梦里练习时，只该信这一段。'}`
  return <LabFrame title="在梦里练习" hint="蓝色是真实的双摆；粉色虚线是模型闭着眼想象的双摆，它只看过一些经历，自己学出了运动规律。拖动摆锤换个起点。">
    <div className="dp-stage"><canvas ref={ref} role="img" aria-label="真实双摆与想象中的双摆" onPointerDown={e => { e.currentTarget.setPointerCapture(e.pointerId); pull(e, true) }} onPointerMove={e => { if (grab.current) pull(e, false) }} onPointerUp={() => { grab.current = 0; setRun(true) }} onPointerCancel={() => { grab.current = 0 }} /></div>
    <p className="dp-key"><span style={{ '--c': C.cyan } as React.CSSProperties}>现实</span><span style={{ '--c': C.pink, '--s': 'dashed' } as React.CSSProperties}>梦</span><span style={{ '--c': C.haze, '--s': 'dotted' } as React.CSSProperties}>超过这条线就算走样</span>{gapped && <span style={{ '--c': C.green } as React.CSSProperties}>睁眼的时刻</span>}</p>
    <canvas ref={ec} style={{ touchAction: 'pan-y' }} role="img" aria-label="误差随时间变化" />
    <p className="dp-say">{say}</p>
    <div className="lab-controls" style={{ marginTop: 0 }}>
      <button className="lab-btn primary" onClick={() => { if (!run && t >= T) go(0); setRun(!run) }}>{run ? '暂停' : t >= T ? '从头再放' : '放开它'}</button>
      <Slider label="时间" value={t} min={0} max={T} step={.05} onChange={v => { setRun(false); go(v) }} format={v => v.toFixed(1) + ' 秒'} />
    </div>
    <div className="dp-row">{POSES.map(([n, s]) => <button key={n} className="lab-btn" aria-pressed={start === s} onClick={() => { setStart(s); go(0); setRun(true) }}>{n}</button>)}</div>
    <div className="lab-controls">
      <Slider label="模型看过的经历" value={di} min={0} max={DATA.length - 1} onChange={v => { setDi(v); setPerfect(false) }} format={v => perfect ? '不需要' : DATA[v] + ' 帧'} />
      <Slider label="多久睁眼看一次现实" value={gi} min={0} max={GAPS.length - 1} onChange={setGi} format={v => GAPS[v] < T ? GAPS[v] + ' 秒' : '从不'} />
    </div>
    <div className="dp-row"><button className="lab-btn" disabled={perfect} onClick={() => setSeed(seed + 1)}>换一批经历重新学</button><button className="lab-btn" aria-pressed={perfect} onClick={() => setPerfect(!perfect)}>给它完美方程，起点差 0.001 弧度</button></div>
    <div className="lab-readout"><span>此刻偏差<b>{sim.err[at].toFixed(2)} 个摆长</b></span><span>可信的时间<b>{Math.round(sim.ok * 100)}%</b></span></div>
  </LabFrame>
}

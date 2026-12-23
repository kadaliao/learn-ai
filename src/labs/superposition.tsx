// 叠加：x → W x（2 维）→ ReLU(WᵀW x + b)，用 Adam 在浏览器里现场训练（Elhage 等 2022 的玩具模型）。
import { useRef, useState } from 'react'
import { C, LabFrame, Slider, gauss, reducedMotion, rng, useCanvas, useLoop } from './kit'
import './superposition.css'

const F = 5, NAMES = ['猫', '法语', '括号', '反话', '星期二'], COL = [C.cyan, C.yellow, C.pink, C.green, C.orange], GOAL = 2600
interface Net { r: () => number; p: Float64Array; m: Float64Array; v: Float64Array; t: number; loss: number }
const make = (seed: number): Net => { const r = rng(seed); return { r, p: Float64Array.from({ length: 15 }, (_, i) => i < 10 ? gauss(r) * .3 : 0), m: new Float64Array(15), v: new Float64Array(15), t: 0, loss: 0 } }
function train(s: Net, S: number, imp: number, steps: number) {
  const { p, r } = s, g = new Float64Array(15), x = new Float64Array(F), e = new Float64Array(F), B = 256
  for (let k = 0; k < steps; k++) {
    g.fill(0); let L = 0
    for (let b = 0; b < B; b++) {
      let h0 = 0, h1 = 0, q0 = 0, q1 = 0
      for (let i = 0; i < F; i++) { x[i] = r() < S ? 0 : r(); h0 += p[i] * x[i]; h1 += p[5 + i] * x[i] }
      for (let i = 0; i < F; i++) { const z = p[i] * h0 + p[5 + i] * h1 + p[10 + i], d = Math.max(0, z) - x[i], w = imp ** i; L += w * d * d; e[i] = z > 0 ? 2 * w * d : 0; q0 += e[i] * p[i]; q1 += e[i] * p[5 + i] }
      for (let i = 0; i < F; i++) { g[i] += e[i] * h0 + q0 * x[i]; g[5 + i] += e[i] * h1 + q1 * x[i]; g[10 + i] += e[i] }
    }
    s.t++
    for (let i = 0; i < 15; i++) { const G = g[i] / B / (1.02 - S); s.m[i] = .9 * s.m[i] + .1 * G; s.v[i] = .999 * s.v[i] + .001 * G * G; p[i] -= .01 * (s.m[i] / (1 - .9 ** s.t)) / (Math.sqrt(s.v[i] / (1 - .999 ** s.t)) + 1e-8) }
    s.loss = s.loss ? s.loss * .98 + .02 * L / B : L / B
  }
}
const norm = (p: Float64Array, i: number) => Math.hypot(p[i], p[5 + i]), dot = (p: Float64Array, i: number, j: number) => p[i] * p[j] + p[5 + i] * p[5 + j]
/** 换了数据之后，给已经放弃的特征一点随机扰动，让它有机会重新争取位置 */
const kick = (s: Net) => { for (let i = 0; i < F; i++) if (norm(s.p, i) < .4) { s.p[i] = gauss(s.r) * .25; s.p[5 + i] = gauss(s.r) * .25; s.p[10 + i] = 0 } s.m.fill(0); s.v.fill(0); s.t = 0; s.loss = 0 }

export default function Superposition() {
  const ref = useRef<Net>(null); if (!ref.current) { ref.current = make(2); train(ref.current, .95, .9, GOAL) }
  const [S, setS] = useState(.95), [imp, setImp] = useState(.9), [sel, setSel] = useState(0), [run, setRun] = useState(false), [seed, setSeed] = useState(2), [, force] = useState(0), left = useRef(0), ui = useRef(0)
  const p = ref.current.p
  const { ref: cv, repaint } = useCanvas(w => Math.round((w - 18) * .524), (c, w, h) => {
    const p = ref.current!.p, S1 = h, cx = S1 / 2, cy = S1 / 2, u = S1 * .32
    c.fillStyle = C.field; c.beginPath(); c.arc(cx, cy, S1 / 2, 0, 7); c.fill()
    c.strokeStyle = C.line; c.lineWidth = 1; c.beginPath(); c.moveTo(cx - S1 * .46, cy); c.lineTo(cx + S1 * .46, cy); c.moveTo(cx, cy - S1 * .46); c.lineTo(cx, cy + S1 * .46); c.stroke(); c.setLineDash([3, 5]); c.beginPath(); c.arc(cx, cy, u, 0, 7); c.stroke(); c.setLineDash([])
    // 选中特征在其他方向上的投影
    for (let i = 0; i < F; i++) {
      const x = cx + p[i] * u, y = cy - p[5 + i] * u, on = i === sel, n = norm(p, i)
      c.strokeStyle = c.fillStyle = COL[i]; c.lineCap = 'round'; c.lineWidth = on ? 5 : 3; c.globalAlpha = on ? 1 : .8; c.beginPath(); c.moveTo(cx, cy); c.lineTo(x, y); c.stroke(); c.beginPath(); c.arc(x, y, on ? 7 : 5, 0, 7); c.fill(); c.globalAlpha = 1
      if (n > .35) { c.font = `${on ? 600 : 400} 13px sans-serif`; c.textAlign = 'center'; const half = c.measureText(NAMES[i]).width / 2 + 2; c.fillText(NAMES[i], Math.max(half, Math.min(S1 - half, cx + p[i] / n * (n * u + 20))), Math.max(13, Math.min(S1 - 5, cy - p[5 + i] / n * (n * u + 17) + 4))) }
    }
    const ox = S1 + 18 + 14, s = Math.min((w - ox) / F, h / F * .94), oy = (h - s * F) / 2 + 4
    c.textAlign = 'center'
    for (let i = 0; i < F; i++) { c.fillStyle = COL[i]; c.beginPath(); c.arc(ox - 8, oy + (i + .5) * s, 3.5, 0, 7); c.arc(ox + (i + .5) * s, oy - 8, 3.5, 0, 7); c.fill()
      for (let j = 0; j < F; j++) { const v = dot(p, i, j), m = Math.min(1, Math.abs(v)); c.fillStyle = C.field; c.fillRect(ox + j * s + 1, oy + i * s + 1, s - 2, s - 2); c.globalAlpha = m; c.fillStyle = v < 0 ? C.pink : C.green; c.fillRect(ox + j * s + 1, oy + i * s + 1, s - 2, s - 2); c.globalAlpha = 1; if (s > 30 && m > .12) { c.fillStyle = m > .55 ? C.field : C.glow; c.font = '11px sans-serif'; c.fillText(v.toFixed(1).replace('-', '−'), ox + (j + .5) * s, oy + (i + .5) * s + 4) } } }
    c.strokeStyle = C.glow; c.lineWidth = 1.5; c.strokeRect(ox + sel * s, oy, s, s * F)
  }, [sel, seed])
  const start = () => { left.current = GOAL; if (reducedMotion()) { train(ref.current!, S, imp, GOAL); left.current = 0; repaint(); force(n => n + 1) } else setRun(true) }
  const change = (s: number, im: number) => { setS(s); setImp(im); kick(ref.current!); left.current = GOAL; if (reducedMotion()) { train(ref.current!, s, im, GOAL); repaint(); force(n => n + 1) } else setRun(true) }
  useLoop(dt => { train(ref.current!, S, imp, 14); left.current -= 14; repaint(); if ((ui.current += dt) > .2 || left.current <= 0) { ui.current = 0; force(n => n + 1) } if (left.current <= 0) setRun(false) }, run, cv)

  const alive = [0, 1, 2, 3, 4].filter(i => norm(p, i) > .5), dead = [0, 1, 2, 3, 4].filter(i => !alive.includes(i))
  let pairs = 0; alive.forEach((i, a) => alive.slice(a + 1).forEach(j => { if (dot(p, i, j) / norm(p, i) / norm(p, j) < -.93) pairs++ }))
  const out = NAMES.map((_, j) => Math.max(0, dot(p, sel, j) + p[10 + j])), ghost = out.reduce((b, v, j) => j !== sel && v > (b < 0 ? .04 : out[b]) ? j : b, -1)
  const shape = run ? '正在重新训练，看箭头怎么推来推去…' : alive.length <= 2 ? `特征几乎总是同时出现，挤在一起会互相串味。网络选择只学最重要的 ${alive.length} 个，一个神经元方向给一个，${dead.map(i => NAMES[i]).join('、')}直接放弃。`
    : alive.length === 5 ? `5 个特征挤进了 2 个神经元，摆成五边形，彼此离得尽量远。因为它们各有 ${Math.round(S * 100)}% 的时间不出现，很少撞车，偶尔串一点味也划算。`
      : pairs >= 1 ? `学会了 ${alive.length} 个，其中 ${pairs} 对正好背对背。相反方向的两个特征只要不同时出现，ReLU 就能把串过来的负值削成 0。` : `学会了 ${alive.length} 个，${dead.map(i => NAMES[i]).join('、')}没挤进来。`
  return <LabFrame title="一个神经元，几件事" hint="让一个只有 2 个神经元的小网络记住 5 个特征，再原样还原。每根箭头是一个特征在两个神经元上的写法。它就在你的浏览器里训练。">
    <div className="sp-names"><span>横轴是神经元 1，纵轴是神经元 2</span><span>两两重叠（绿正粉负）</span></div>
    <canvas ref={cv} style={{ touchAction: 'pan-y' }} role="img" aria-label={`学会了 ${alive.length} 个特征`} onClick={e => { const b = e.currentTarget.getBoundingClientRect(), h = b.height, x = (e.clientX - b.left - h / 2) / (h * .32), y = -(e.clientY - b.top - h / 2) / (h * .32); let k = -1, d = .35; for (let i = 0; i < F; i++) { const q = Math.hypot(x - p[i], y - p[5 + i]); if (q < d) { d = q; k = i } } if (k >= 0) setSel(k) }} />
    <p className="sp-say">{shape}</p>
    <div className="lab-controls" style={{ marginTop: 0 }}>
      <Slider label="特征缺席的时间" value={S} min={0} max={.98} step={.02} onChange={v => change(v, imp)} format={v => Math.round(v * 100) + '%'} />
      <Slider label="重要性逐个打折" value={imp} min={.5} max={1} step={.05} onChange={v => change(S, v)} format={v => v === 1 ? '一样重要' : `前一个的 ${Math.round(v * 100)}%`} />
      <button className="lab-btn" onClick={() => { ref.current = make(seed + 1); setSeed(seed + 1); start() }}>换个随机起点重练</button>
    </div>
    <div className="sp-feats">{NAMES.map((n, i) => <button key={n} className="lab-btn" style={{ '--c': COL[i] } as React.CSSProperties} aria-pressed={sel === i} onClick={() => setSel(i)}>只点亮“{n}”</button>)}</div>
    <div className="sp-out">{NAMES.map((n, j) => [<span key={n}>{n}</span>, <div key={n + 1}><i style={{ width: `${Math.min(1, out[j]) * 100}%`, background: COL[j] }} /></div>, <output key={n + 2}>{out[j].toFixed(2)}</output>])}</div>
    <p className="sp-say" style={{ marginBottom: 0 }}>{norm(p, sel) < .5 ? `输入只有“${NAMES[sel]}”，网络还原不出来：它没给这个特征留位置。` : ghost >= 0 && norm(p, ghost) < .5 ? `“${NAMES[ghost]}”没学会，网络只好不管看到什么，都报一个它的平均值 ${out[ghost].toFixed(2)}。这样平均起来错得最少。` : ghost >= 0 ? `输入明明只有“${NAMES[sel]}”，还原时“${NAMES[ghost]}”也亮了 ${out[ghost].toFixed(2)}。这就是叠加的代价，也是单看一个神经元读不懂模型的原因。` : `只点亮“${NAMES[sel]}”，还原出来也基本只有它。偏置和 ReLU 把轻微的串味挡掉了。`}</p>
    <div className="lab-readout"><span>学会的特征<b>{alive.length} / 5</b></span><span>神经元<b>2</b></span><span>加权还原误差<b>{ref.current.loss.toFixed(4)}</b></span></div>
  </LabFrame>
}

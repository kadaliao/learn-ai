// 卷积显微镜：输出图上每个像素都是 3×3 窗口的真实乘加。
import { useEffect, useMemo, useRef, useState } from 'react'
import { C, LabFrame, reducedMotion, useCanvas, useLoop } from './kit'
import './convolution-kernel.css'

const N = 24
type Img = number[]
const make = (f: (x: number, y: number) => number): Img => Array.from({ length: N * N }, (_, i) => f(i % N, Math.floor(i / N)))
const art = (rows: string[]): Img => { const h = rows.length, w = rows[0].length, ox = (N - w) >> 1, oy = (N - h) >> 1; return make((x, y) => { const c = rows[y - oy]?.[x - ox]; return c === '#' ? 1 : c === '+' ? .5 : 0 }) }
const PICS: { n: string; f: () => Img }[] = [
  { n: '小猫', f: () => art(['##..............##', '###............###', '####..........####', '##################', '##################', '##################', '####..######..####', '####..######..####', '####..######..####', '##################', '++#####+..+#####++', '########..########', '++####.####.####++', '.######....######.', '..##############..', '....##########....']) },
  { n: '圆与方', f: () => make((x, y) => Math.hypot(x - 7.5, y - 8) < 5.5 ? 1 : x > 12 && x < 21 && y > 11 && y < 20 ? .7 : 0) },
  { n: '条纹', f: () => make((x, y) => y < 8 ? (x >> 1) % 2 : y < 16 ? (y >> 1) % 2 : ((x + y) >> 1) % 2) },
  { n: '渐变', f: () => make(x => x / (N - 1)) },
  { n: '白纸', f: () => make(() => 0) },
]
const S9 = (v: number) => Array(9).fill(v) as number[]
const KS: { n: string; k: number[]; div?: number; t: string }[] = [
  { n: '竖边缘', k: [-1, 0, 1, -2, 0, 2, -1, 0, 1], t: '左右亮度一样时，正负抵消得 0；只有左暗右亮（橙）或左亮右暗（蓝）的地方才有反应，所以只剩竖着的轮廓。' },
  { n: '横边缘', k: [-1, -2, -1, 0, 0, 0, 1, 2, 1], t: '同一组数转了 90 度，现在只对上下变化有反应，竖着的线全消失了。' },
  { n: '模糊', k: S9(1), div: 9, t: '九个格子取平均，尖锐的变化被邻居摊平。多叠几次，图会糊成一团雾。' },
  { n: '锐化', k: [0, -1, 0, -1, 5, -1, 0, -1, 0], t: '把自己放大 5 倍，再减去四个邻居。平坦的地方不变，边界处的反差被夸大。' },
  { n: '轮廓', k: [-1, -1, -1, -1, 8, -1, -1, -1, -1], t: '中心减去周围一圈。和邻居一样的像素全变成 0，任何方向的边都会亮。' },
  { n: '平移', k: [1, 0, 0, 0, 0, 0, 0, 0, 0], t: '只抄左上角那一格，整张图就往右下挪了一格。卷积核里 1 的位置，就是它往哪儿看。' },
]
const at = (a: Img, x: number, y: number) => x < 0 || y < 0 || x >= N || y >= N ? 0 : a[y * N + x]
const conv = (a: Img, k: number[], div: number, relu: boolean): Img => make((x, y) => { let s = 0; for (let j = 0; j < 9; j++) s += k[j] * at(a, x - 1 + j % 3, y - 1 + Math.floor(j / 3)); s /= div; return relu ? Math.max(0, s) : s })
const f1 = (v: number) => (Math.abs(v) < .05 ? 0 : v).toFixed(1).replace(/\.0$/, '')

export default function ConvolutionKernel() {
  const [img, setImg] = useState<Img>(() => PICS[0].f()), [k, setK] = useState(KS[0].k), [relu, setRelu] = useState(false), [depth, setDepth] = useState(1)
  const [at0, setAt] = useState({ x: 5, y: 9 }), [scan, setScan] = useState(false), [brush, setBrush] = useState(1)
  const preset = KS.find(p => p.k.every((v, i) => v === k[i])), div = preset?.div ?? 1
  const maps = useMemo(() => { const m = [img]; for (let i = 0; i < depth; i++) m.push(conv(m[i], k, div, relu)); return m }, [img, k, div, relu, depth])
  const src = maps[depth - 1], out = maps[depth]
  const still = useRef(reducedMotion()).current
  const front = useRef(still ? N * N : 0), drag = useRef<number | null>(null), prev = useRef({ x: 0, y: 0 }), wrap = useRef<HTMLDivElement>(null)
  const geo = useRef({ s: 10, ox: 0 })
  const mx = Math.max(1, ...out.map(Math.abs)), sx = Math.max(1, ...src.map(Math.abs))

  const cv = useCanvas(w => Math.floor((w - 16) / 2 / N * 2) / 2 * N + 24, (c, w) => {
    const s = Math.floor((w - 16) / 2 / N * 2) / 2, side = s * N, ox = w - side; geo.current = { s, ox }
    c.font = '12px "Noto Sans SC Variable","PingFang SC",sans-serif'; c.fillStyle = C.haze; c.textBaseline = 'middle'
    c.fillText(depth > 1 ? `第 ${depth - 1} 次的输出` : '输入，可以涂', 0, 9); c.fillText(depth > 1 ? `第 ${depth} 次的输出` : '输出（特征图）', ox, 9)
    c.save(); c.translate(0, 22)
    c.fillStyle = C.field; c.fillRect(0, 0, side, side); c.fillRect(ox, 0, side, side)
    const put = (x0: number, v: number, m: number, i: number) => { const a = Math.min(1, Math.abs(v) / m); if (a < .01) return; c.globalAlpha = a; c.fillStyle = v < 0 ? C.cyan : relu || Math.min(...k) >= 0 || x0 === 0 && depth === 1 ? C.glow : C.orange; c.fillRect(x0 + (i % N) * s, Math.floor(i / N) * s, s, s) }
    src.forEach((v, i) => put(0, v, sx, i)); out.forEach((v, i) => i <= front.current && put(ox, v, mx, i)); c.globalAlpha = 1
    const p = front.current < N * N ? { x: Math.floor(front.current) % N, y: Math.floor(front.current / N) } : at0
    c.strokeStyle = C.yellow; c.lineWidth = 2
    const x0 = (p.x - 1) * s, y0 = (p.y - 1) * s
    c.save(); c.beginPath(); c.rect(0, 0, side, side); c.clip(); c.strokeRect(x0, y0, 3 * s, 3 * s); c.restore()
    c.strokeRect(ox + p.x * s, p.y * s, s, s)
    c.lineWidth = 1; c.globalAlpha = .5; c.beginPath(); c.moveTo(Math.min(side, x0 + 3 * s), Math.max(0, y0)); c.lineTo(ox + p.x * s, p.y * s); c.moveTo(Math.min(side, x0 + 3 * s), Math.min(side, y0 + 3 * s)); c.lineTo(ox + p.x * s, (p.y + 1) * s); c.stroke()
    c.restore()
  }, [maps, at0, scan])
  useLoop(dt => {
    if (front.current >= N * N) return
    const prev = Math.floor(front.current / 6); front.current = Math.min(N * N, front.current + dt * 210)
    if (front.current >= N * N) { setScan(false); setAt({ x: 3, y: 9 }) }
    else if (prev !== Math.floor(front.current / 6)) { const f = Math.min(N * N - 1, Math.floor(front.current)); setAt({ x: f % N, y: Math.floor(f / N) }) }
    cv.repaint()
  }, true, wrap)
  const stop = () => { front.current = N * N; setScan(false) }
  const cell = (e: React.PointerEvent) => { const r = e.currentTarget.getBoundingClientRect(), { s, ox } = geo.current, px = e.clientX - r.left, py = e.clientY - r.top - 22, right = px >= ox - 8, x = Math.floor((px - (right ? ox : 0)) / s), y = Math.floor(py / s); return { x: Math.max(0, Math.min(N - 1, x)), y: Math.max(0, Math.min(N - 1, y)), right } }
  const paint = (x: number, y: number, v: number) => setImg(a => a.map((o, i) => { const d = Math.hypot(i % N - x, Math.floor(i / N) - y); return d < .5 ? v : d < 1.1 ? (v ? Math.max(o, .6) : Math.min(o, .2)) : o }))
  const win = Array.from({ length: 9 }, (_, j) => at(src, at0.x - 1 + j % 3, at0.y - 1 + Math.floor(j / 3)))
  const raw = win.reduce((s, v, j) => s + v * k[j], 0) / div, sum = k.reduce((s, v) => s + v, 0)
  const lit = out.filter(v => Math.abs(v) > .15 * mx).length / (N * N)
  const say = !img.some(v => v > .05) ? '白纸卷什么都是 0。在左边画几笔，右边会立刻跟着变。'
    : preset ? preset.t : sum === 0 ? `你自己配的核，九个数加起来是 0，所以平坦区域一定输出 0，它是个“找变化”的探测器。现在有 ${Math.round(lit * 100)}% 的像素有反应。` : `你自己配的核，九个数加起来是 ${f1(sum)}，平坦的地方会被放大 ${f1(sum)} 倍，${Math.abs(sum) > 1.5 ? '整体更亮，细节容易糊在一起' : '整体亮度大致保住了'}。`

  return <LabFrame title="卷积显微镜" hint="一扇 3×3 的小窗在图上滑动，每停一处就做九次乘法、一次加总，写下一个数。在左图上涂画，或在右图上移动，看窗口在算什么。">
    <div className="ck-bar" role="group" aria-label="图案">{PICS.map(p => <button key={p.n} className="lab-btn" onClick={() => { setImg(p.f()); setDepth(1) }}>{p.n}</button>)}
      <button className="lab-btn" aria-pressed={brush === 0} onClick={() => setBrush(1 - brush)}>橡皮</button></div>
    <div ref={wrap}><canvas ref={cv.ref} tabIndex={0} role="application" aria-label="左边输入，右边输出。方向键移动窗口，空格涂黑白" style={{ cursor: 'crosshair' }}
      onPointerDown={e => { stop(); e.currentTarget.setPointerCapture(e.pointerId); const p = cell(e); setAt({ x: p.x, y: p.y }); if (!p.right) { setDepth(1); drag.current = brush; prev.current = p; paint(p.x, p.y, brush) } }}
      onPointerMove={e => { const p = cell(e); if (drag.current !== null) { if (!p.right) { const q = prev.current, n = Math.max(1, Math.abs(p.x - q.x), Math.abs(p.y - q.y)); for (let i = 1; i <= n; i++) paint(Math.round(q.x + (p.x - q.x) * i / n), Math.round(q.y + (p.y - q.y) * i / n), drag.current); prev.current = p; setAt({ x: p.x, y: p.y }) } } else if (front.current >= N * N) setAt({ x: p.x, y: p.y }) }}
      onPointerUp={() => { drag.current = null }} onPointerCancel={() => { drag.current = null }}
      onKeyDown={e => { const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key]; if (d) { e.preventDefault(); stop(); setAt(a => ({ x: Math.max(0, Math.min(N - 1, a.x + d[0])), y: Math.max(0, Math.min(N - 1, a.y + d[1])) })) } if (e.key === ' ') { e.preventDefault(); stop(); setDepth(1); paint(at0.x, at0.y, at(img, at0.x, at0.y) > .5 ? 0 : 1) } }} /></div>
    <div className="ck-math">
      <div className="ck-grid" aria-hidden="true">{win.map((v, i) => <i key={i} style={{ background: `color-mix(in oklab, ${v < 0 ? C.cyan : C.glow} ${Math.min(1, Math.abs(v) / sx) * 75}%, ${C.field})`, color: Math.abs(v) / sx > .5 ? C.field : C.glow }}>{f1(v)}</i>)}</div><b>×</b>
      <div className="ck-grid">{k.map((v, i) => <input key={i} type="number" step={1} aria-label={`卷积核第 ${Math.floor(i / 3) + 1} 行第 ${i % 3 + 1} 列`} value={v} style={{ color: v > 0 ? C.orange : v < 0 ? C.cyan : C.haze }} onChange={e => { const n = Math.max(-9, Math.min(9, +e.target.value || 0)); setK(k.map((o, j) => j === i ? n : o)) }} />)}</div>
      <div className="ck-sum"><span>{div > 1 ? `加总后除以 ${div}` : '九个乘积加总'}</span><strong style={{ color: raw < 0 ? C.cyan : C.yellow }}>{raw.toFixed(2)}</strong>{relu && raw < 0 && <span>ReLU 把它变成 0</span>}</div>
    </div>
    <div className="ck-bar" role="group" aria-label="卷积核">{KS.map(p => <button key={p.n} className="lab-btn" aria-pressed={p === preset} onClick={() => { setK(p.k); setDepth(1) }}>{p.n}</button>)}</div>
    <p className="ck-say" aria-live="polite">{say}{depth > 1 && ` 已经连卷 ${depth} 次，现在右图一个像素背后是原图 ${2 * depth + 1}×${2 * depth + 1} 的一块，这就是“感受野”变大。`}</p>
    <div className="lab-controls">
      <button className="lab-btn primary" onClick={() => { if (still) return stop(); front.current = 0; setScan(true) }}>慢慢扫一遍</button>
      <button className="lab-btn" disabled={depth >= 6} onClick={() => { stop(); setDepth(depth + 1) }}>拿输出再卷一次</button>
      {depth > 1 && <button className="lab-btn" onClick={() => setDepth(1)}>回到第一次</button>}
      <button className="lab-btn" aria-pressed={relu} onClick={() => setRelu(!relu)}>ReLU：负数归零</button>
    </div>
  </LabFrame>
}

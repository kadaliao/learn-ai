// 从噪声里长出形状：数据分布是以采样点为中心的高斯混合，得分有解析式，反向过程用真实的 DDPM / DDIM 更新。
import { useEffect, useMemo, useRef, useState } from 'react'
import { C, gauss, LabFrame, reducedMotion, rng, Slider, useCanvas, useLoop } from './kit'
import './diffusion-2d.css'

const NC = 260, NP = 620, SIG = .035, FT = 40
type Pts = Float64Array
const fit = (p: number[][]): Pts => { // 归一到零均值、单位尺度
  const mx = p.reduce((s, a) => s + a[0], 0) / p.length, my = p.reduce((s, a) => s + a[1], 0) / p.length
  const sd = Math.sqrt(p.reduce((s, a) => s + (a[0] - mx) ** 2 + (a[1] - my) ** 2, 0) / p.length / 2) || 1
  return Float64Array.from(p.flatMap(a => [(a[0] - mx) / sd, (a[1] - my) / sd]))
}
function glyph(ch: string): Pts {
  const s = 72, cv = document.createElement('canvas'); cv.width = cv.height = s
  const c = cv.getContext('2d', { willReadFrequently: true })!; c.font = `600 56px "Noto Sans SC Variable","PingFang SC","Microsoft YaHei",sans-serif`; c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillText(ch, s / 2, s / 2 + 3)
  const d = c.getImageData(0, 0, s, s).data, on: number[][] = []
  for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) if (d[(y * s + x) * 4 + 3] > 130) on.push([x, y])
  if (on.length < 5) return SHAPES.spiral()
  const r = rng(5), pick: number[][] = []
  while (pick.length < NC) { let b = on[0], bd = -1; for (let t = 0; t < 14; t++) { const q = on[Math.floor(r() * on.length)]; let m = 1e9; for (const p of pick) m = Math.min(m, (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2); if (m > bd) { bd = m; b = q } } pick.push(b) }
  return fit(pick)
}
const line = (f: (t: number) => number[]) => fit(Array.from({ length: NC }, (_, i) => f(i / (NC - 1))))
const SHAPES: Record<string, () => Pts> = {
  spiral: () => line(t => { const a = 1 + Math.sqrt(t) * 12; return [a * Math.cos(a), a * Math.sin(a)] }),
  heart: () => line(t => { const a = t * 2 * Math.PI; return [16 * Math.sin(a) ** 3, -(13 * Math.cos(a) - 5 * Math.cos(2 * a) - 2 * Math.cos(3 * a) - Math.cos(4 * a))] }),
}
const abar = (u: number) => Math.min(.9999, Math.max(1e-4, Math.cos((u + .008) / 1.008 * Math.PI / 2) ** 2)) // 余弦日程
/** 后验均值 E[x0 | xt]，等价于知道了得分 ∇log p_t */
function denoise(cen: Pts, x: number, y: number, ab: number, o: number[]) {
  const s = Math.sqrt(ab), v = 1 - ab + ab * SIG * SIG; let mx = -Infinity
  const n = cen.length / 2
  for (let i = 0; i < n; i++) { const dx = x - s * cen[2 * i], dy = y - s * cen[2 * i + 1], l = -(dx * dx + dy * dy) / (2 * v); buf[i] = l; if (l > mx) mx = l }
  let z = 0, ax = 0, ay = 0
  for (let i = 0; i < n; i++) { const w = Math.exp(buf[i] - mx); z += w; ax += w * cen[2 * i]; ay += w * cen[2 * i + 1] }
  ax /= z; ay /= z; const g = s * SIG * SIG / v
  o[0] = ax + g * (x - s * ax); o[1] = ay + g * (y - s * ay)
}
const buf = new Float64Array(NC)
function reverse(cen: Pts, x0: Pts, steps: number, eta: number, seed: number) {
  const r = rng(seed), fr = [x0], o = [0, 0]
  for (let k = steps; k > 0; k--) {
    const a = abar(k / steps), b = k === 1 ? 1 : abar((k - 1) / steps), sg = eta * Math.sqrt((1 - b) / (1 - a) * (1 - a / b)), dir = Math.sqrt(Math.max(0, 1 - b - sg * sg)), X = fr[fr.length - 1], Y = new Float64Array(X.length)
    for (let i = 0; i < X.length; i += 2) {
      denoise(cen, X[i], X[i + 1], a, o)
      for (let d = 0; d < 2; d++) { const e = (X[i + d] - Math.sqrt(a) * o[d]) / Math.sqrt(1 - a); Y[i + d] = Math.sqrt(b) * o[d] + dir * e + (sg ? sg * gauss(r) : 0) }
    }
    fr.push(Y)
  }
  return fr
}
const noise = (seed: number) => { const r = rng(seed); return Float64Array.from({ length: NP * 2 }, () => gauss(r)) }

export default function Diffusion2D() {
  const [shape, setShape] = useState('heart'), [ch, setCh] = useState('光'), [eta, setEta] = useState(1), [steps, setSteps] = useState(40)
  const [seed, setSeed] = useState(11), [walk, setWalk] = useState(100), [t, setT] = useState(.74), [play, setPlay] = useState(false), [arrows, setArrows] = useState(false)
  const still = useRef(reducedMotion()).current, wrap = useRef<HTMLDivElement>(null)
  const cen = useMemo(() => shape === 'char' ? glyph([...ch.trim()][0] ?? '光') : SHAPES[shape](), [shape, ch])
  const start = useMemo(() => { const r = rng(9); return Float64Array.from({ length: NP * 2 }, (_, i) => cen[(i >> 1) * 7 % NC * 2 + i % 2] + SIG * gauss(r)) }, [cen])
  const eps = useMemo(() => noise(3), [])
  const x0 = useMemo(() => noise(seed), [seed])
  const fr = useMemo(() => reverse(cen, x0, steps, eta, walk), [cen, x0, steps, eta, walk])
  const [ghost, setGhost] = useState<{ end: Pts; key: string } | null>(null)
  const key = `${shape}${ch}${steps}${eta}${seed}`
  const gh = ghost?.key === key ? ghost.end : null
  // t ∈ [-1,1]：负半边加噪，正半边去噪
  const cur = useMemo(() => {
    if (t <= 0) { const u = 1 + t, a = u < .001 ? 1 : abar(u); return start.map((v, i) => Math.sqrt(a) * v + Math.sqrt(1 - a) * eps[i]) }
    const f = t * steps, i = Math.min(steps - 1, Math.floor(f)), w = f - i; return fr[i].map((v, j) => v + (fr[i + 1][j] - v) * w)
  }, [t, fr, start, eps, steps])
  const u = t <= 0 ? 1 + t : 1 - t, ab = u < .001 ? 1 : abar(u)

  const cv = useCanvas(w => Math.min(w * .8, 400), (c, w, h) => {
    const dye = getComputedStyle(c.canvas).getPropertyValue('--dye').trim() || C.violet
    c.fillStyle = C.field; c.beginPath(); c.roundRect(0, 0, w, h, [4, 20, 4, 20]); c.fill(); c.save(); c.clip()
    const s = h / 5.6, X = (x: number) => w / 2 + x * s, Y = (y: number) => h / 2 + y * s
    if (arrows && u > .02) { // 得分场
      const o = [0, 0], st = 30; c.strokeStyle = C.mist; c.lineWidth = 1.1
      for (let y = st / 2; y < h; y += st) for (let x = (w % st) / 2 + st / 2; x < w; x += st) {
        const px = (x - w / 2) / s, py = (y - h / 2) / s; denoise(cen, px, py, ab, o); const gx = Math.sqrt(ab) * o[0] - px, gy = Math.sqrt(ab) * o[1] - py, m = Math.hypot(gx, gy) || 1, L = Math.min(12, 3 + m * 9), ux = gx / m, uy = gy / m
        c.beginPath(); c.moveTo(x, y); c.lineTo(x + ux * L, y + uy * L); c.moveTo(x + ux * L - (ux + uy) * 3, y + uy * L - (uy - ux) * 3); c.lineTo(x + ux * L, y + uy * L); c.lineTo(x + ux * L - (ux - uy) * 3, y + uy * L - (uy + ux) * 3); c.stroke()
      }
    }
    if (gh && t > .5) { c.fillStyle = C.pink; c.globalAlpha = .55; for (let i = 0; i < NP; i++) { c.beginPath(); c.arc(X(gh[2 * i]), Y(gh[2 * i + 1]), 1.4, 0, 7); c.fill() } }
    if (t > 0) { // 几个粒子的完整足迹
      const f = t * steps
      for (let q = 0; q < 7; q++) { const i = q * 53 + 4; c.strokeStyle = C.yellow; c.globalAlpha = .55; c.lineWidth = 1.1; c.beginPath(); for (let k = Math.max(0, Math.floor(f) - Math.ceil(steps * .3)); k <= Math.floor(f); k++) c.lineTo(X(fr[k][2 * i]), Y(fr[k][2 * i + 1])); c.lineTo(X(cur[2 * i]), Y(cur[2 * i + 1])); c.stroke() }
    }
    for (let i = 0; i < NP; i++) { const hl = t > 0 && (i - 4) % 53 === 0 && i < 330; c.globalAlpha = hl ? 1 : .8; c.fillStyle = hl ? C.yellow : dye; c.beginPath(); c.arc(X(cur[2 * i]), Y(cur[2 * i + 1]), hl ? 3 : 1.9, 0, 7); c.fill() }
    c.restore(); c.globalAlpha = 1
  }, [cur, arrows, gh])
  useLoop(dt => { if (play) { const n = Math.min(1, t + dt * .3); setT(n); if (n >= 1) setPlay(false) } }, play, wrap)
  useEffect(() => { document.fonts?.load('600 56px "Noto Sans SC Variable"', '脑').catch(() => {}) }, [])
  const run = () => { if (still) return setT(1); if (t >= 1) setT(0); setPlay(true) }
  const again = () => { setGhost({ end: fr[steps], key }); setWalk(walk + 1); if (still) setT(1); else { setT(0); setPlay(true) } }
  const diff = gh ? Array.from({ length: NP }, (_, i) => Math.hypot(gh[2 * i] - fr[steps][2 * i], gh[2 * i + 1] - fr[steps][2 * i + 1])).reduce((a, b) => a + b, 0) / NP : 0
  const miss = useMemo(() => { const e = fr[steps]; let s = 0; for (let i = 0; i < NP; i++) { let m = 9; for (let j = 0; j < NC; j++) m = Math.min(m, Math.hypot(e[2 * i] - cen[2 * j], e[2 * i + 1] - cen[2 * j + 1])); s += m > .16 ? 1 : 0 } return s / NP }, [fr, cen, steps])
  const nm = eta ? 'DDPM' : 'DDIM'
  const say = t < -.02 ? (t <= -.98 ? '这是原来的数据。往右拖，每一步都掺进一点高斯噪声。' : `形状正在溶解，原信号只剩 ${Math.round(Math.sqrt(ab) * 100)}%。加噪不用学，一行公式就能做完。`)
    : t <= .02 ? '最深处只剩一团高斯噪声，看不出曾经是什么。所有生成都从这里起步。'
      : t < .98 ? `每个点都在顺着“哪边更像数据”的方向挪（打开得分箭头可以看见）。${eta ? 'DDPM 每步还会再掷一次骰子，黄色足迹抖来抖去。' : 'DDIM 不掷骰子，黄色足迹平滑得像流水。'}`
        : gh ? (eta ? `同一团噪声，这次的点平均落在离上次（粉色）${diff.toFixed(2)} 远的地方。形状一样，每个点的去处全换了。` : `同一团噪声，这次和上次分毫不差（平均距离 ${diff.toFixed(2)}）。DDIM 里噪声就是种子，所以能做插值和反演。`)
          : miss > .08 ? `只走 ${steps} 步，步子太大，约 ${Math.round(miss * 100)}% 的点没踩到形状上。${eta ? '换成 DDIM 看看，步数少时它通常更稳。' : '多给几步试试。'}` : `${steps} 步走完，形状长出来了。这里的得分绝对精确，所以每个点最后都贴着某个原数据点。真实网络学不到这么准，恰恰因此能画出训练集里没有的东西。`

  return <LabFrame title="从噪声里长出形状" hint="拖动时间轴：左半程把数据一点点毁成噪声，右半程再把它找回来。真实模型要用神经网络去估计得分，这里的数据是已知的高斯混合，得分可以直接算出精确值。">
    <div className="df-bar">
      <span role="group" aria-label="形状">{[['heart', '心形'], ['spiral', '螺旋'], ['char', '一个字']].map(([k, n]) => <button key={k} className="lab-btn" aria-pressed={shape === k} onClick={() => setShape(k)}>{n}</button>)}</span>
      {shape === 'char' && <input type="text" value={ch} aria-label="用哪个字" onFocus={e => e.target.select()} onChange={e => setCh(e.target.value)} />}
      <span role="group" aria-label="采样方法">{[1, 0].map(e => <button key={e} className="lab-btn" aria-pressed={eta === e} onClick={() => setEta(e)}>{e ? 'DDPM 随机' : 'DDIM 确定'}</button>)}</span>
    </div>
    <div ref={wrap}><canvas ref={cv.ref} style={{ touchAction: 'pan-y' }} role="img" aria-label={say} /></div>
    <div className="df-time">
      <input type="range" aria-label="时间轴" min={-1} max={1} step={.005} value={t} onChange={e => { setPlay(false); setT(+e.target.value) }} aria-valuetext={t < 0 ? `加噪 ${Math.round((1 + t) * 100)}%` : `去噪 ${Math.round(t * 100)}%`} />
      <div><span>数据</span><span>纯噪声</span><span>生成</span></div>
    </div>
    <p className="df-say" aria-live="polite">{say}</p>
    <div className="lab-controls">
      <button className="lab-btn primary" onClick={() => play ? setPlay(false) : run()}>{play ? '暂停' : t < 0 ? '毁掉再找回' : '从噪声生成'}</button>
      <button className="lab-btn" onClick={again}>同一团噪声再来一次</button>
      <button className="lab-btn" onClick={() => { setSeed(seed + 1); setT(0); if (still) setT(1); else setPlay(true) }}>换一团噪声</button>
      <button className="lab-btn" aria-pressed={arrows} onClick={() => setArrows(!arrows)}>得分箭头</button>
      <Slider label={`${nm} 步数`} min={2} max={FT * 2} value={steps} onChange={v => { setSteps(v); if (t > 0) { setPlay(false); setT(1) } }} />
    </div>
  </LabFrame>
}

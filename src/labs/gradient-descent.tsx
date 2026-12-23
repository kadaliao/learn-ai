import { useEffect, useRef, useState } from 'react'
import { C, gauss, LabFrame, reducedMotion, rng, Slider, useCanvas, useLoop } from './kit'
import './gradient-descent.css'

type V = [number, number]
interface Terrain { id: string; name: string; f: (x: number, y: number) => number; g: (x: number, y: number) => V; start: V; top: number }
const X = 3, Y = 1.8, MAX = 300
export const TERRAINS: Terrain[] = [
  { id: 'canyon', name: '狭长峡谷', start: [-2.6, 1.15], top: 24, f: (x, y) => 0.5 * (x * x + 12 * y * y), g: (x, y) => [x, 12 * y] },
  { id: 'saddle', name: '马鞍', start: [-2.5, 0], top: 9, f: (x, y) => 0.6 * x * x + 1.2 * (y ** 4 / 4 - 1.21 * y * y / 2) + 0.43923, g: (x, y) => [1.2 * x, 1.2 * (y ** 3 - 1.21 * y)] },
  { id: 'pits', name: '坑坑洼洼', start: [2.7, 1.45], top: 3.6, f: (x, y) => 0.15 * x * x + 0.22 * y * y + 0.35 * (2 - Math.cos(3 * x) - Math.cos(3 * y)), g: (x, y) => [0.3 * x + 1.05 * Math.sin(3 * x), 0.44 * y + 1.05 * Math.sin(3 * y)] },
]
const OPTS = [{ name: 'SGD', c: C.cyan }, { name: 'Momentum', c: C.orange }, { name: 'Adam', c: C.green }]
interface Ball { p: V; v: V; m: V; s: V; trail: V[]; loss: number[]; gone: boolean }
const ball = (p: V, f: number): Ball => ({ p: [...p], v: [0, 0], m: [0, 0], s: [0, 0], trail: [[...p]], loss: [f], gone: false })
export function advance(b: Ball, kind: number, g: V, lr: number, beta: number, t: number) {
  for (const i of [0, 1] as const) {
    if (kind === 0) b.p[i] -= lr * g[i]
    else if (kind === 1) { b.v[i] = beta * b.v[i] + g[i]; b.p[i] -= lr * b.v[i] }
    else {
      b.m[i] = 0.9 * b.m[i] + 0.1 * g[i]; b.s[i] = 0.999 * b.s[i] + 0.001 * g[i] * g[i]
      b.p[i] -= lr * (b.m[i] / (1 - 0.9 ** t)) / (Math.sqrt(b.s[i] / (1 - 0.999 ** t)) + 1e-8)
    }
  }
}

/** 山影 + 等高线，画一次缓存起来 */
function relief(T: Terrain, w: number, h: number) {
  const r = Math.min(2, devicePixelRatio || 1), cv = document.createElement('canvas'); cv.width = w * r; cv.height = h * r
  const c = cv.getContext('2d')!, nx = 160, ny = 96, im = new ImageData(nx, ny)
  const lev = (x: number, y: number) => Math.sqrt(Math.max(0, T.f(x, y)) / T.top)
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const x = (i / (nx - 1) * 2 - 1) * X, y = (1 - j / (ny - 1) * 2) * Y, t = Math.min(1, lev(x, y))
    const e = 0.02, sx = (lev(x + e, y) - lev(x - e, y)) / (2 * e), sy = (lev(x, y + e) - lev(x, y - e)) / (2 * e)
    const lit = 0.75 + 0.55 * (sx * 0.7 - sy * 0.7) / Math.sqrt(0.25 + sx * sx + sy * sy), k = (j * nx + i) * 4
    im.data[k] = (12 + 88 * t) * lit; im.data[k + 1] = (8 + 62 * t) * lit; im.data[k + 2] = (38 + 140 * t) * lit; im.data[k + 3] = 255
  }
  const s = document.createElement('canvas'); s.width = nx; s.height = ny; s.getContext('2d')!.putImageData(im, 0, 0)
  c.imageSmoothingQuality = 'high'; c.drawImage(s, 0, 0, cv.width, cv.height); c.scale(r, r)
  // marching squares
  const gx = 110, gy = 66, at = (i: number, j: number) => lev((i / gx * 2 - 1) * X, (1 - j / gy * 2) * Y)
  c.strokeStyle = 'rgba(200,180,255,.26)'; c.lineWidth = 1; c.beginPath()
  for (let L = 0.06; L < 1.6; L += 0.075) for (let j = 0; j < gy; j++) for (let i = 0; i < gx; i++) {
    const a = at(i, j) - L, b = at(i + 1, j) - L, d = at(i + 1, j + 1) - L, e = at(i, j + 1) - L, q: V[] = []
    if (a * b < 0) q.push([i + a / (a - b), j]); if (b * d < 0) q.push([i + 1, j + b / (b - d)])
    if (e * d < 0) q.push([i + e / (e - d), j + 1]); if (a * e < 0) q.push([i, j + a / (a - e)])
    for (let k = 0; k + 1 < q.length; k += 2) { c.moveTo(q[k][0] / gx * w, q[k][1] / gy * h); c.lineTo(q[k + 1][0] / gx * w, q[k + 1][1] / gy * h) }
  }
  c.stroke(); return cv
}

export default function GradientDescent() {
  const [ti, setTi] = useState(0), [lrE, setLrE] = useState(-0.85), [beta, setBeta] = useState(0.85), [noise, setNoise] = useState(0)
  const [on, setOn] = useState([true, true, true]), [run, setRun] = useState(true), [drag, setDrag] = useState(false), [, tick] = useState(0)
  const T = TERRAINS[ti], lr = 10 ** lrE, start = useRef<V>([...T.start]), rand = useRef(rng(7)), acc = useRef(0), bg = useRef<{ k: string; cv: HTMLCanvasElement } | null>(null)
  const balls = useRef<Ball[]>([]), step = useRef(0)
  if (!balls.current.length) balls.current = OPTS.map(() => ball(start.current, T.f(...start.current)))
  const one = () => {
    step.current++
    balls.current.forEach((b, k) => {
      if (b.gone) return
      const g = T.g(...b.p); if (noise) { g[0] += noise * gauss(rand.current); g[1] += noise * gauss(rand.current) }
      advance(b, k, g, lr, beta, step.current)
      b.trail.push([...b.p]); b.loss.push(T.f(...b.p))
      if (!(Math.abs(b.p[0]) < 9 && Math.abs(b.p[1]) < 9)) b.gone = true
    })
  }
  const reset = (go = true) => {
    balls.current = OPTS.map(() => ball(start.current, T.f(...start.current))); step.current = 0; acc.current = 0; rand.current = rng(7)
    if (go && reducedMotion()) { while (step.current < MAX) one(); setRun(false) } else setRun(go)
    tick(n => n + 1)
  }
  useEffect(() => { start.current = [...T.start] }, [ti])
  useEffect(() => reset(), [ti, lrE, beta, noise])
  const { ref } = useCanvas(w => Math.round(w * 0.6), (c, w, h) => {
    const key = T.id + w; if (bg.current?.k !== key) bg.current = { k: key, cv: relief(T, w, h) }
    c.drawImage(bg.current.cv, 0, 0, w, h)
    const sx = (x: number) => (x / X + 1) / 2 * w, sy = (y: number) => (1 - y / Y) / 2 * h
    c.save(); c.beginPath(); c.rect(0, 0, w, h); c.clip()
    c.strokeStyle = C.yellow; c.lineWidth = 1.5; const lows: V[] = T.id === 'saddle' ? [[0, 1.1], [0, -1.1]] : [[0, 0]]
    for (const [x, y] of lows) { c.beginPath(); c.arc(sx(x), sy(y), 5, 0, 7); c.stroke(); c.beginPath(); c.arc(sx(x), sy(y), 9, 0, 7); c.globalAlpha = .4; c.stroke(); c.globalAlpha = 1 }
    balls.current.forEach((b, k) => {
      if (!on[k]) return
      const col = OPTS[k].c; c.strokeStyle = col; c.lineWidth = 2; c.lineJoin = 'round'; c.globalAlpha = .75; c.beginPath()
      b.trail.forEach((p, i) => i ? c.lineTo(sx(p[0]), sy(p[1])) : c.moveTo(sx(p[0]), sy(p[1]))); c.stroke(); c.globalAlpha = 1; c.fillStyle = col
      b.trail.slice(0, 60).forEach(p => { c.beginPath(); c.arc(sx(p[0]), sy(p[1]), 2, 0, 7); c.fill() })
      const [x, y] = b.p; c.shadowColor = col; c.shadowBlur = 16; c.beginPath(); c.arc(sx(x), sy(y), 7, 0, 7); c.fill(); c.shadowBlur = 0
      c.fillStyle = '#fff'; c.beginPath(); c.arc(sx(x) - 2, sy(y) - 2, 2, 0, 7); c.fill()
    })
    const [x0, y0] = start.current; c.strokeStyle = C.glow; c.lineWidth = 1.5; c.beginPath(); c.arc(sx(x0), sy(y0), 11, 0, 7); c.stroke()
    if (drag) { // 脚下的坡度
      const g = T.g(x0, y0), n = Math.hypot(...g) || 1, L = Math.min(70, 16 + n * 8), ax = sx(x0) - g[0] / n * L, ay = sy(y0) + g[1] / n * L
      if (n > 0.02) { c.beginPath(); c.moveTo(sx(x0), sy(y0)); c.lineTo(ax, ay); c.stroke(); c.fillStyle = C.glow; c.beginPath(); c.arc(ax, ay, 4, 0, 7); c.fill() }
    }
    c.restore()
  }, [ti, on, drag, balls.current, step.current, start.current[0], start.current[1]])
  const lossCv = useCanvas(92, (c, w, h) => {
    const top = 4, bot = h - 18, lo = -5, hi = 2, y = (l: number) => top + (hi - Math.max(lo, Math.min(hi, Math.log10(Math.max(1e-9, l))))) / (hi - lo) * (bot - top)
    c.textAlign = 'left'; c.font = '11px "Noto Sans SC Variable", sans-serif'; c.fillStyle = C.haze; c.strokeStyle = C.line; c.lineWidth = 1
    for (const e of [0, -4]) { c.beginPath(); c.moveTo(34, y(10 ** e)); c.lineTo(w, y(10 ** e)); c.stroke(); c.fillText(e ? '0.0001' : '1', 0, y(10 ** e) + 4, 32) }
    c.fillText('损失（对数）随步数的变化', 34, h - 4); c.textAlign = 'right'; c.fillText(`${MAX} 步`, w, h - 4)
    balls.current.forEach((b, k) => { if (!on[k]) return; c.strokeStyle = OPTS[k].c; c.lineWidth = 1.8; c.beginPath(); b.loss.forEach((l, i) => { const x = 34 + i / MAX * (w - 34); i ? c.lineTo(x, y(l)) : c.moveTo(x, y(l)) }); c.stroke() })
  }, [ti, on, balls.current, step.current])
  useLoop(dt => {
    acc.current += dt * 26; let moved = false
    while (acc.current >= 1 && step.current < MAX) { acc.current--; one(); moved = true }
    if (moved) tick(n => n + 1); if (step.current >= MAX) setRun(false)
  }, run && !drag, ref)

  const put = (e: React.PointerEvent) => { const r = ref.current!.getBoundingClientRect(); start.current = [((e.clientX - r.left) / r.width * 2 - 1) * X, (1 - (e.clientY - r.top) / r.height * 2) * Y].map((v, i) => { const m = i ? Y : X; return Math.max(-m, Math.min(m, v)) }) as V; if (Math.abs(start.current[1]) < .05 && T.id === 'saddle') start.current[1] = 0; reset(false) }
  const key = (e: React.KeyboardEvent) => {
    const d = ({ ArrowLeft: [-.15, 0], ArrowRight: [.15, 0], ArrowUp: [0, .15], ArrowDown: [0, -.15] } as Record<string, V>)[e.key]; if (!d) return
    e.preventDefault(); start.current = [Math.max(-X, Math.min(X, start.current[0] + d[0])), Math.max(-Y, Math.min(Y, start.current[1] + d[1]))]; reset()
  }
  const say = () => {
    const s = step.current, act = balls.current.map((b, k) => ({ b, k, n: OPTS[k].name })).filter(o => on[o.k])
    if (drag) return '松手，三个小球就从这里同时出发。白线指着脚下最陡的下坡方向。'
    if (!act.length) return '三个小球都被你藏起来了。点亮一个试试。'
    const gone = act.filter(o => o.b.gone)
    if (gone.length && T.id === 'pits' && noise > 1 && lr < .3) return `${gone.map(o => o.n).join('、')} 被晃出了地图。噪声 ${noise.toFixed(1)} 本来就大，动量又把每次的晃动攒起来，攒够了就冲出山口。把其中一个调小些。`
    if (gone.length) return `${gone.map(o => o.n).join('、')} 飞出了地图。学习率 ${lr.toFixed(3)} 太大，每一步都跨过谷底落到对面更高的地方，越跳越远。` + (T.id === 'canyon' && gone.some(o => !o.k) ? '这条峡谷最陡处的曲率是 12，普通 SGD 的极限就是 2 ÷ 12 ≈ 0.167。' : '')
    if (s < 8) return '出发。三个小球看到的坡一样，迈步的方式不同。'
    const done = act.map(o => ({ ...o, i: o.b.loss.findIndex((l, i) => l < .01 && o.b.loss.slice(i, i + 8).every(q => q < .02)) }))
    if (T.id === 'saddle' && act.some(o => Math.hypot(...o.b.p) < .12 && s > 40)) return `${act.filter(o => Math.hypot(...o.b.p) < .12).map(o => o.n).join('、')} 停在了马鞍正中：这里坡度是零，可它并不是谷底。把噪声拧上去一点，看小球怎么被“晃”下去。`
    if (T.id === 'pits') { const stuck = act.filter(o => s > 60 && Math.hypot(...o.b.p) > 1 && o.b.trail.slice(-35).every(q => Math.hypot(q[0] - o.b.p[0], q[1] - o.b.p[1]) < 1.1)); if (stuck.length) return `${stuck.map(o => o.n).join('、')} 掉进了半路的小坑，四面都是上坡，它以为到家了。${noise ? '噪声还不够大，或者可以换个起点。' : '加点噪声、加大动量，或者换个起点。'}` }
    const win = done.filter(o => o.i > 0).sort((a, b) => a.i - b.i)
    if (win.length) return `${win[0].n} 最先到底，用了 ${win[0].i} 步。` + (noise > .3 ? '不过有噪声时谁也站不稳，只会在谷底附近打转；真实训练靠逐渐调小学习率来收住。' : lr < .02 ? '步子小，走得稳，也走得久。' : T.id === 'canyon' ? '注意蓝线的锯齿：峡谷窄的方向在来回撞墙，长的方向却走得很慢。' : '换个起点，冠军可能就换人了。')
    return lr < .01 ? '学习率太小，小球几乎是在挪。方向没错，只是天黑前到不了。' : '还在路上。看下面的损失曲线，谁降得快、谁在抖？'
  }
  return <LabFrame title="山谷里的小球" hint="地形的高度就是损失，黄圈是谷底。在地图上点一下或拖一下，放下小球；再去拧学习率，找到它开始失控的那一刻。">
    <div className="gd-row">{TERRAINS.map((t, i) => <button key={t.id} className="lab-btn" aria-pressed={i === ti} onClick={() => setTi(i)}>{t.name}</button>)}</div>
    <canvas ref={ref} className="gd-map" tabIndex={0} role="application" aria-label="损失地形，方向键移动起点"
      onPointerDown={e => { e.currentTarget.setPointerCapture(e.pointerId); setDrag(true); put(e) }} onPointerMove={e => drag && put(e)} onPointerUp={() => { setDrag(false); reset() }} onPointerCancel={() => { setDrag(false); reset() }} onKeyDown={key} />
    <canvas ref={lossCv.ref} className="gd-loss" role="img" aria-label="三种优化器的损失曲线" />
    <div className="gd-row" style={{ margin: '12px 0 0' }}>{OPTS.map((o, k) => <button key={o.name} className="gd-opt" style={{ '--c': o.c } as React.CSSProperties} aria-pressed={on[k]} onClick={() => setOn(on.map((v, i) => i === k ? !v : v))}><i />{o.name}<b>{balls.current[k].gone ? '飞走了' : balls.current[k].loss.at(-1)!.toFixed(3)}</b></button>)}</div>
    <p className="gd-say">{say()}</p>
    <div className="lab-controls">
      <Slider label="学习率" value={lrE} min={-3} max={0} step={0.05} onChange={setLrE} format={v => (10 ** v).toFixed(3)} />
      <Slider label="Momentum 的动量 β" value={beta} min={0} max={0.98} step={0.01} onChange={setBeta} />
      <Slider label="梯度噪声" value={noise} min={0} max={4} step={0.1} onChange={setNoise} />
      <button className="lab-btn primary" onClick={() => reset()}>从起点再滚一次</button>
      <button className="lab-btn" disabled={step.current >= MAX} onClick={() => setRun(!run)}>{run ? '暂停' : '继续'}</button>
      <button className="lab-btn" disabled={step.current >= MAX} onClick={() => { setRun(false); one(); tick(n => n + 1) }}>只走一步</button>
    </div>
  </LabFrame>
}

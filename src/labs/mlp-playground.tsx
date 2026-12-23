import { useEffect, useRef, useState } from 'react'
import { C, gauss, LabFrame, reducedMotion, rng, Slider, useCanvas, useLoop } from './kit'
import './mlp-playground.css'

export type Act = 'tanh' | 'relu' | 'sigmoid' | 'linear'
const FN: Record<Act, [(z: number) => number, (a: number) => number]> = { // 导数用输出 a 表示
  tanh: [Math.tanh, a => 1 - a * a], relu: [z => z > 0 ? z : 0, a => a > 0 ? 1 : 0], sigmoid: [z => 1 / (1 + Math.exp(-z)), a => a * (1 - a)], linear: [z => z, () => 1],
}
export interface Pt { x: [number, number]; y: 0 | 1 }
/** 小 MLP：隐藏层任意，输出一个 logit，二元交叉熵，Adam。参数铺平在一个数组里。 */
export class Net {
  p: Float64Array; g: Float64Array; m: Float64Array; v: Float64Array; t = 0; a: Float64Array[]; d: Float64Array[]; off: number[] = []
  constructor(public sizes: number[], public act: Act, seed = 1) {
    let n = 0; for (let l = 1; l < sizes.length; l++) { this.off.push(n); n += sizes[l] * (sizes[l - 1] + 1) }
    this.p = new Float64Array(n); this.g = new Float64Array(n); this.m = new Float64Array(n); this.v = new Float64Array(n)
    this.a = sizes.map(s => new Float64Array(s)); this.d = sizes.map(s => new Float64Array(s)); const r = rng(seed)
    for (let l = 1; l < sizes.length; l++) for (let j = 0; j < sizes[l]; j++) for (let i = 0; i <= sizes[l - 1]; i++) this.p[this.k(l, j, i)] = i === sizes[l - 1] ? (l < sizes.length - 1 ? .5 * gauss(r) : 0) : gauss(r) * Math.sqrt((act === 'relu' ? 2 : 1) / sizes[l - 1])
  }
  /** 第 l 层第 j 个神经元来自第 i 个输入的权重下标，i = 输入数 时是偏置 */
  k(l: number, j: number, i: number) { return this.off[l - 1] + j * (this.sizes[l - 1] + 1) + i }
  forward(x: ArrayLike<number>) {
    this.a[0][0] = x[0]; this.a[0][1] = x[1]; const L = this.sizes.length - 1, f = FN[this.act][0]
    for (let l = 1; l <= L; l++) { const n = this.sizes[l - 1], A = this.a[l - 1]; for (let j = 0; j < this.sizes[l]; j++) { let o = this.k(l, j, 0), z = 0; for (let i = 0; i < n; i++) z += this.p[o++] * A[i]; z += this.p[o]; this.a[l][j] = l < L ? f(z) : z } }
    return this.a[L][0]
  }
  loss(data: Pt[]) { let s = 0; for (const { x, y } of data) { const z = this.forward(x); s += Math.max(z, 0) - z * y + Math.log1p(Math.exp(-Math.abs(z))) } return s / data.length }
  acc(data: Pt[]) { let s = 0; for (const { x, y } of data) if ((this.forward(x) > 0) === (y === 1)) s++; return s / data.length }
  backward(data: Pt[]) {
    this.g.fill(0); const L = this.sizes.length - 1, df = FN[this.act][1]
    for (const { x, y } of data) {
      const z = this.forward(x); this.d[L][0] = 1 / (1 + Math.exp(-z)) - y
      for (let l = L; l >= 1; l--) {
        const n = this.sizes[l - 1], A = this.a[l - 1]; if (l > 1) this.d[l - 1].fill(0)
        for (let j = 0; j < this.sizes[l]; j++) { const dj = this.d[l][j]; let o = this.k(l, j, 0); for (let i = 0; i < n; i++, o++) { this.g[o] += dj * A[i]; if (l > 1) this.d[l - 1][i] += dj * this.p[o] } this.g[o] += dj }
        if (l > 1) for (let i = 0; i < n; i++) this.d[l - 1][i] *= df(A[i])
      }
    }
    for (let i = 0; i < this.g.length; i++) this.g[i] /= data.length
  }
  step(data: Pt[], lr: number) { this.backward(data); this.t++; const c1 = 1 - .9 ** this.t, c2 = 1 - .999 ** this.t; for (let i = 0; i < this.p.length; i++) { const g = this.g[i]; this.m[i] = .9 * this.m[i] + .1 * g; this.v[i] = .999 * this.v[i] + .001 * g * g; this.p[i] -= lr * this.m[i] / c1 / (Math.sqrt(this.v[i] / c2) + 1e-8) } }
}
export const DATA: [string, (r: () => number, i: number) => Pt][] = [
  ['螺旋', (r, i) => { const y = i % 2 as 0 | 1, t = Math.sqrt(r()) * .94 + .06, a = t * 6.6 + y * Math.PI; return { x: [t * 1.05 * Math.cos(a) + .025 * gauss(r), t * 1.05 * Math.sin(a) + .025 * gauss(r)], y } }],
  ['圆环', (r, i) => { const y = i % 2 as 0 | 1, a = r() * 2 * Math.PI, q = y ? .42 * Math.sqrt(r()) : .72 + .3 * r(); return { x: [q * Math.cos(a), q * Math.sin(a)], y } }],
  ['异或', (r) => { const s = () => (r() < .5 ? -1 : 1) * (.1 + .88 * r()), a = s(), b = s(); return { x: [a, b], y: a * b > 0 ? 1 : 0 } }],
  ['两堆', (r, i) => { const y = i % 2 as 0 | 1, s = y ? 1 : -1; return { x: [s * .45 + .19 * gauss(r), s * .38 + .19 * gauss(r)], y } }],
]
const make = (d: number, seed: number, n: number) => { const r = rng(seed); return Array.from({ length: n }, (_, i) => DATA[d][1](r, i)) }
const G = 40, B = 2 * G, EXT = 1.2, ACTS: [Act, string][] = [['tanh', 'tanh'], ['relu', 'ReLU'], ['sigmoid', 'sigmoid'], ['linear', '不用']]
// 橙 ↔ 暗场 ↔ 蓝
const shade = (t: number, o: Uint8ClampedArray, i: number) => { const s = Math.max(-1, Math.min(1, t)), m = Math.abs(s) ** .8, c = s > 0 ? [58, 142, 205] : [214, 118, 48]; o[i] = 14 + (c[0] - 14) * m; o[i + 1] = 10 + (c[1] - 10) * m; o[i + 2] = 38 + (c[2] - 38) * m; o[i + 3] = 255 }

export default function MlpPlayground() {
  const [ds, setDs] = useState(0), [layers, setLayers] = useState(2), [width, setWidth] = useState(6), [fn, setFn] = useState<Act>('tanh'), [lrE, setLrE] = useState(-2), [seed, setSeed] = useState(3), [run, setRun] = useState(!reducedMotion()), [, tick] = useState(0)
  const net = useRef<Net>(null!), train = useRef<Pt[]>([]), test = useRef<Pt[]>([]), hist = useRef<[number, number][]>([]), epoch = useRef(0), maps = useRef<HTMLCanvasElement[]>([]), order = useRef(rng(1))
  const batch = () => { const t = train.current; for (let b = 0; b < 8; b++) net.current.step(Array.from({ length: 25 }, () => t[Math.floor(order.current() * t.length)]), 10 ** lrE); epoch.current++ }
  const log = () => { hist.current.push([net.current.loss(train.current), net.current.loss(test.current)]); if (hist.current.length > 600) hist.current = hist.current.filter((_, i) => i % 2) }
  const render = () => { // 每个神经元一张小图：它对平面上每个位置的反应
    const N = net.current, count = N.sizes.slice(1).reduce((a, b) => a + b), ims = Array.from({ length: count }, (_, i) => new ImageData(i < count - 1 ? G : B, i < count - 1 ? G : B)), L = N.sizes.length - 1, at = (i: number) => (i / (B - 1) * 2 - 1) * EXT, xy = [0, 0]
    for (let j = 0; j < B; j++) for (let i = 0; i < B; i++) {
      xy[0] = at(i); xy[1] = -at(j); const z = N.forward(xy); shade(Math.tanh(z / 2), ims[count - 1].data, (j * B + i) * 4)
      if (!(i % 2 || j % 2)) { let q = 0; const o = (j / 2 * G + i / 2) * 4; for (let l = 1; l < L; l++) for (const a of N.a[l]) shade(fn === 'sigmoid' ? a * 2 - 1 : a, ims[q++].data, o) }
    }
    maps.current = ims.map((im, i) => { const c = maps.current[i] ?? document.createElement('canvas'); c.width = c.height = im.width; c.getContext('2d')!.putImageData(im, 0, 0); return c }); maps.current.length = count
  }
  const reset = () => { net.current = new Net([2, ...Array<number>(layers).fill(width), 1], fn, seed); epoch.current = 0; hist.current = []; order.current = rng(5); if (reducedMotion()) for (let i = 0; i < 300; i++) { batch(); if (i % 4 === 0) log() } else log(); render(); tick(n => n + 1) }
  const key = [ds, layers, width, fn, seed].join(), made = useRef('')
  if (made.current !== key) { if (!made.current.startsWith(ds + ',')) { train.current = make(ds, 12, 200); test.current = make(ds, 99, 200) } made.current = key; reset() }
  const cv = useCanvas(w => w >= 500 ? 290 : Math.round(210 + Math.min(300, w) + 14), (c, w, h) => {
    const N = net.current, wide = w >= 500, F = wide ? h : Math.min(300, w), fx = wide ? w - F : (w - F) / 2, fy = h - F, nw = wide ? fx - 26 : w, nh = wide ? h : 200, L = N.sizes.length, cols = L - 1
    const s = Math.min(34, (nh - 10) / Math.max(2, ...N.sizes.slice(1, -1), 2) - 5), X = (l: number) => 14 + l * (nw - 14 - (wide ? 0 : 30)) / cols, YY = (l: number, j: number) => nh / 2 + (j - (N.sizes[l] - 1) / 2) * (s + 5)
    const out: [number, number] = wide ? [fx, nh / 2] : [w - 16, nh / 2]
    for (let l = 1; l < L; l++) for (let j = 0; j < N.sizes[l]; j++) for (let i = 0; i < N.sizes[l - 1]; i++) {
      const v = N.p[N.k(l, j, i)], x0 = X(l - 1) + (l === 1 ? 12 : s / 2), y0 = l === 1 ? nh / 2 + (i - .5) * 60 : YY(l - 1, i), [x1, y1] = l === L - 1 ? out : [X(l) - s / 2, YY(l, j)], m = (x0 + x1) / 2
      c.strokeStyle = v > 0 ? C.cyan : C.orange; c.globalAlpha = Math.min(.95, .1 + Math.abs(v) * .32); c.lineWidth = Math.min(5, .5 + Math.abs(v) * 1.2); c.beginPath(); c.moveTo(x0, y0); c.bezierCurveTo(m, y0, m, y1, x1, y1); c.stroke()
    }
    c.globalAlpha = 1; c.font = '13px "Noto Sans SC Variable", sans-serif'; c.textAlign = 'center'
    ;['x₁', 'x₂'].forEach((n, i) => { const y = nh / 2 + (i - .5) * 60; c.fillStyle = C.raised; c.beginPath(); c.arc(X(0), y, 13, 0, 7); c.fill(); c.fillStyle = C.glow; c.fillText(n, X(0), y + 4) }); c.textAlign = 'left'
    let q = 0; for (let l = 1; l < L - 1; l++) for (let j = 0; j < N.sizes[l]; j++) { const x = X(l) - s / 2, y = YY(l, j) - s / 2; c.save(); c.beginPath(); c.roundRect(x, y, s, s, [s * .2, s * .42, s * .2, s * .42]); c.clip(); c.drawImage(maps.current[q++], x, y, s, s); c.restore(); c.strokeStyle = C.mist; c.lineWidth = 1; c.beginPath(); c.roundRect(x, y, s, s, [s * .2, s * .42, s * .2, s * .42]); c.stroke() }
    if (!wide) { c.drawImage(maps.current[q], w - 16, nh / 2 - 13, 16, 26) }
    c.save(); c.beginPath(); c.roundRect(fx, fy, F, F, [4, 22, 4, 22]); c.clip(); c.imageSmoothingQuality = 'high'; const e = F / (B - 1) / 2; c.drawImage(maps.current[q], fx - e, fy - e, F + 2 * e, F + 2 * e)
    const dot = (p: Pt, hollow: boolean) => { const x = fx + (p.x[0] / EXT + 1) / 2 * F, y = fy + (1 - p.x[1] / EXT) / 2 * F; c.beginPath(); c.arc(x, y, hollow ? 2.6 : 3.2, 0, 7); if (hollow) { c.strokeStyle = p.y ? '#bfe8ff' : '#ffd9b3'; c.lineWidth = 1; c.stroke() } else { c.fillStyle = p.y ? '#9adeff' : '#ffc07f'; c.fill(); c.strokeStyle = C.field; c.lineWidth = 1; c.stroke() } }
    test.current.slice(0, 80).forEach(p => dot(p, true)); train.current.forEach(p => dot(p, false)); c.restore()
  }, [epoch.current, key, maps.current])
  const lossCv = useCanvas(76, (c, w, h) => {
    const H = hist.current, top = Math.max(.75, ...H.slice(-400).map(v => Math.min(2, v[1]))), Y = (v: number) => 4 + (1 - Math.min(top, v) / top) * (h - 22)
    c.strokeStyle = C.line; c.beginPath(); c.moveTo(0, Y(0)); c.lineTo(w, Y(0)); c.stroke(); [C.mist, C.green].forEach((col, k) => { c.strokeStyle = col; c.lineWidth = 2; c.beginPath(); H.forEach((v, i) => { const x = i / Math.max(60, H.length - 1) * (w - 4), y = Y(v[1 - k]); i ? c.lineTo(x, y) : c.moveTo(x, y) }); c.stroke() })
    c.font = '12px "Noto Sans SC Variable", sans-serif'; c.fillStyle = C.haze; c.fillText('损失：绿线是训练，灰线是没见过的点', 0, h - 2)
  }, [epoch.current, key])
  useLoop(() => { batch(); log(); render(); tick(n => n + 1); if (epoch.current >= 3000) setRun(false) }, run, cv.ref)
  useEffect(() => { if (!reducedMotion()) setRun(true) }, [ds, layers, width, fn, seed])
  const N = net.current, acc = N.acc(test.current), l1 = N.loss(train.current), l2 = N.loss(test.current), ep = epoch.current
  const say = () => {
    if (!Number.isFinite(l1)) return '数字爆炸了。学习率太大，参数飞到了天边，点“重新投胎”再来。'
    if ((layers === 0 || fn === 'linear') && ds < 3 && ep > 60) return layers === 0 ? '没有隐藏层，它就只是一个神经元，只会切一刀直线。怎么训练都没用，加一层试试。' : `叠了 ${layers} 层，却还是只会画直线：没有激活函数，多层矩阵乘起来仍是一个矩阵。`
    if (acc > .97) return `没见过的点也答对了 ${Math.round(acc * 100)}%。看那些小图：每个神经元各切一刀简单的，后面的层把它们拼成了复杂的形状。`
    if (ep < 40) return '刚出生，权重是随机的，满屏胡猜。每张小图是一个神经元眼中的世界：越蓝越兴奋，越橙越压抑。'
    if (ds === 1 && layers === 1 && width < 3) return `要把圆心围起来，一层里至少得有 3 刀。你只给了 ${width} 个神经元，它再努力也围不拢。`
    if (l2 > l1 * 2 && l2 > .25) return '训练的点快背熟了，没见过的点却错得多：它在死记硬背。'
    if (lrE > -1) return '学习率很大，边界在抽搐：每一步都迈过头，损失曲线像心电图。'
    if (fn === 'sigmoid' && layers > 1 && acc < .8) return 'sigmoid 的斜率最大只有 0.25，每往回传一层，梯度就缩一次水，深处的神经元几乎收不到消息。耐心等，或者换 tanh。'
    if (ep > 1500 && acc < .9) return `练了很久，还卡在 ${Math.round(acc * 100)}%。加几个神经元、换个激活函数，或者重新投胎碰碰运气。`
    return `边界正在弯过去，没见过的点答对 ${Math.round(acc * 100)}%。盯着粗线：那是它越来越倚重的连接。`
  }
  return <LabFrame title="神经网络游乐场" hint="一个真的在你浏览器里训练的网络。它要把蓝点和橙点的地盘分开；实心点用来学，空心点是考题。">
    <div className="ml-row"><div>数据{DATA.map(([n], i) => <button key={n} className="lab-btn" aria-pressed={ds === i} onClick={() => setDs(i)}>{n}</button>)}</div><div>激活函数{ACTS.map(([a, n]) => <button key={a} className="lab-btn" aria-pressed={fn === a} onClick={() => setFn(a)}>{n}</button>)}</div></div>
    <canvas ref={cv.ref} className="ml-cv" role="img" aria-label={`网络结构与决策边界，测试正确率 ${Math.round(acc * 100)}%`} />
    <p className="ml-say">{say()}</p>
    <canvas ref={lossCv.ref} className="ml-cv" role="img" aria-label="损失曲线" />
    <div className="lab-readout"><span>训练轮数<b>{ep}</b></span><span>训练损失<b>{l1.toFixed(3)}</b></span><span>测试损失<b>{l2.toFixed(3)}</b></span><span>测试正确率<b>{Math.round(acc * 100)}%</b></span><span>参数<b>{N.p.length} 个</b></span></div>
    <div className="lab-controls">
      <Slider label="隐藏层数" value={layers} min={0} max={4} onChange={setLayers} /><Slider label="每层神经元" value={width} min={1} max={8} onChange={setWidth} /><Slider label="学习率" value={lrE} min={-3} max={0} step={.1} onChange={setLrE} format={v => (10 ** v).toPrecision(2)} />
      <button className="lab-btn primary" onClick={() => { if (reducedMotion()) { for (let i = 0; i < 200; i++) { batch(); if (i % 4 === 0) log() } render(); tick(n => n + 1) } else setRun(!run) }}>{run ? '暂停训练' : '继续训练'}</button><button className="lab-btn" onClick={() => { setRun(false); batch(); log(); render(); tick(n => n + 1) }}>只练一轮</button><button className="lab-btn" onClick={() => setSeed(seed + 1)}>重新投胎</button>
    </div>
  </LabFrame>
}

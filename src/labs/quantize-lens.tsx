// 把数字压扁：对一小块权重做真实的均匀量化 / 三值量化，看误差落在哪里。
import { useMemo, useRef, useState } from 'react'
import { C, LabFrame, gauss, rng, useCanvas } from './kit'
import './quantize-lens.css'

const R = 10, K = 20
type Mode = 'fp32' | '8' | '4' | '2' | 't'
const MODES: [Mode, string, number][] = [['fp32', 'FP32', 32], ['8', 'INT8', 8], ['4', 'INT4', 4], ['2', 'INT2', 2], ['t', '三值', 1.58]]
function makeData(act: boolean, outlier: boolean) {
  const r = rng(12), d = new Float64Array(R * K)
  for (let i = 0; i < R; i++) { const s = .035 * 1.42 ** ((i * 7) % R); for (let j = 0; j < K; j++) { const g = gauss(r) * s; d[i * K + j] = act ? Math.max(0, g + s * .4) : g } }
  if (outlier) d[3 * K + 14] = act ? 4.2 : -4.2
  return d
}
interface Grid { f: (v: number) => number; levels: number[]; n: number }
function makeGrid(v: ArrayLike<number>, mode: Mode, asym: boolean): Grid {
  if (mode === 'fp32') return { f: x => x, levels: [], n: 0 }
  const a = Array.from(v)
  if (mode === 't') { const s = a.reduce((p, x) => p + Math.abs(x), 0) / a.length || 1e-9; return { f: x => Math.max(-1, Math.min(1, Math.round(x / s))) * s, levels: [-s, 0, s], n: 3 } }
  const b = +mode
  if (asym) {
    const lo = Math.min(0, ...a), hi = Math.max(0, ...a), q = 2 ** b - 1, s = (hi - lo) / q || 1e-9, z = Math.round(-lo / s)
    return { f: x => (Math.max(0, Math.min(q, Math.round(x / s) + z)) - z) * s, levels: Array.from({ length: q + 1 }, (_, i) => (i - z) * s), n: q + 1 }
  }
  const q = 2 ** (b - 1) - 1, s = Math.max(...a.map(Math.abs)) / q || 1e-9
  return { f: x => Math.max(-q, Math.min(q, Math.round(x / s))) * s, levels: Array.from({ length: 2 * q + 1 }, (_, i) => (i - q) * s), n: 2 * q + 1 }
}
const mix = (v: number) => { // 发散色：粉 ← 黑 → 青，开方让小值也看得见
  const m = Math.min(1, Math.sqrt(Math.abs(v) / 1.2)), a = [16, 11, 42], b = v < 0 ? [255, 85, 131] : [92, 200, 255]
  return `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * m)).join()})`
}

export default function QuantizeLens() {
  const [mode, setMode] = useState<Mode>('4'), [asym, setAsym] = useState(false), [per, setPer] = useState(false), [act, setAct] = useState(false), [outlier, setOutlier] = useState(false), [sel, setSel] = useState(5 * K + 7)
  const drag = useRef(false)
  const data = useMemo(() => makeData(act, outlier), [act, outlier])
  const { out, grids, sqnr, worst, dead } = useMemo(() => {
    const whole = makeGrid(data, mode, asym), grids = Array.from({ length: R }, (_, i) => per ? makeGrid(data.subarray(i * K, i * K + K), mode, asym) : whole)
    const out = data.map((v, i) => grids[Math.floor(i / K)].f(v)); let e = 0, p = 0, worst = 0, dead = 0
    for (let i = 0; i < R; i++) { let ee = 0, pp = 0, alive = 0; for (let j = 0; j < K; j++) { const a = data[i * K + j], b = out[i * K + j]; ee += (a - b) ** 2; pp += a * a; if (Math.abs(b) > 1e-12) alive++ } e += ee; p += pp; worst = Math.max(worst, Math.sqrt(ee / pp)); if (!alive) dead++ }
    return { out, grids, sqnr: e ? 10 * Math.log10(p / e) : Infinity, worst, dead }
  }, [data, mode, asym, per])
  const row = Math.floor(sel / K), v = data[sel], q = out[sel], g = grids[row]

  const { ref: map } = useCanvas(w => Math.round((w - 14) / 2 / K * R), (c, w) => {
    const S = (w - 14) / 2, s = S / K;
    [data, out].forEach((d, k) => { const ox = k * (S + 14); for (let i = 0; i < R * K; i++) { c.fillStyle = mix(d[i]); c.fillRect(ox + i % K * s, Math.floor(i / K) * s, s - .8, s - .8) }
      c.strokeStyle = C.yellow; c.lineWidth = 2; c.strokeRect(ox + sel % K * s - .5, row * s - .5, s, s)
      if (per) { c.globalAlpha = .5; c.lineWidth = 1; c.strokeRect(ox + .5, row * s - .5, S - 1, s); c.globalAlpha = 1 } })
  }, [data, out, sel, per])
  const { ref: hist } = useCanvas(190, (c, w, h) => {
    const src = per ? data.subarray(row * K, row * K + K) : data, ext = Math.max(...Array.from(src, Math.abs), 1e-6) * 1.08, lo = act ? -ext * (asym ? .06 : 1) : -ext, X = (x: number) => 10 + (x - lo) / (ext - lo) * (w - 20), base = h - 26, bins = per ? 24 : 61
    const cnt = (d: ArrayLike<number>) => { const b = new Array(bins).fill(0); for (let i = 0; i < d.length; i++) b[Math.max(0, Math.min(bins - 1, Math.floor((d[i] - lo) / (ext - lo) * bins)))]++; return b as number[] }
    const b = cnt(src), mx = Math.max(...b), bw = (w - 20) / bins
    c.fillStyle = '#4b3f86'; b.forEach((n, i) => { const y = Math.sqrt(n / mx) * (base - 40); if (n) c.fillRect(10 + i * bw + .5, base - y, bw - 1, y) })
    c.strokeStyle = C.green; c.lineWidth = g.n > 60 ? .6 : 1.5; c.globalAlpha = g.n > 60 ? .5 : 1; c.beginPath(); for (const l of g.levels) { const x = X(l); if (x < 8 || x > w - 8) continue; c.moveTo(x, base); c.lineTo(x, base + 10) } c.stroke()
    c.globalAlpha = .22; c.beginPath(); if (g.n < 60) for (const l of g.levels) { c.moveTo(X(l), 34); c.lineTo(X(l), base) } c.stroke(); c.globalAlpha = 1
    c.strokeStyle = C.line; c.lineWidth = 1; c.beginPath(); c.moveTo(10, base); c.lineTo(w - 10, base); c.stroke()
    // 选中的数字从真实位置跳到格点
    const x0 = X(v), x1 = X(q); c.strokeStyle = C.yellow; c.lineWidth = 2; c.beginPath(); c.moveTo(x0, base); c.lineTo(x0, 30); c.quadraticCurveTo((x0 + x1) / 2, 12, x1, 30); c.lineTo(x1, base + 10); c.stroke()
    c.fillStyle = C.yellow; c.beginPath(); c.arc(x0, base, 4, 0, 7); c.fill(); c.fillStyle = C.green; c.beginPath(); c.arc(x1, base + 10, 4.5, 0, 7); c.fill()
    c.font = '12px sans-serif'; c.fillStyle = C.haze; c.textAlign = 'left'; c.fillText(lo.toFixed(2).replace('-', '−'), 10, h - 2); c.textAlign = 'right'; c.fillText(ext.toFixed(2), w - 10, h - 2); c.textAlign = 'left'; c.fillText(per ? `第 ${row + 1} 行的分布与格点` : '整块的分布与格点', 10, 12)
  }, [data, g, sel, per, act, asym])

  const bits = MODES.find(m => m[0] === mode)![2], size = 7e9 * bits / 8 / 1e9
  const say = mode === 'fp32' ? '原样保存，没有误差，代价是每个数字 32 位。往下压一档看看。'
    : outlier && !per && mode !== 't' ? `一个 ${act ? '4.2' : '−4.2'} 的离群值把格子撑得很稀，其他数字只能挤在零附近。${dead ? `有 ${dead} 行被整行抹成了 0。` : ''}逐通道能把损失关在它自己那一行里。`
      : dead ? `右图有 ${dead} 行全黑了：它们的数字比一格还小，四舍五入后全是 0。改成逐通道，让每一行用自己的刻度。`
        : act && !asym && mode !== 't' ? '激活值没有负数，对称量化却留了一半格子给负数，白白浪费。切到非对称试试。'
          : mode === 't' ? `只剩 −1、0、+1 三种值，每个数字约 1.58 位。直接这样压，误差高达 ${Math.round(worst * 100)}%；真正能用的三值模型是从训练时就按三值来的。`
            : mode === '2' && !asym ? '对称 INT2 其实只用得上 3 个格子。形状还在，细节没了。'
              : mode === '8' ? `两百多个格子，肉眼看不出差别${per ? '' : '，只有数字很小的那几行吃点亏'}。这就是 INT8 几乎人人在用的原因。`
                : per ? '每行有自己的刻度，小数字也留住了。多存的只是每行一个缩放系数。' : '十几个格子已经能保住大轮廓。看右图里偏暗的行，那里损失最大。'
  const pick = (e: React.PointerEvent) => { const b = map.current!.getBoundingClientRect(), S = (b.width - 14) / 2; let x = e.clientX - b.left; if (x > S + 7) x -= S + 14; const j = Math.max(0, Math.min(K - 1, Math.floor(x / S * K))), i = Math.max(0, Math.min(R - 1, Math.floor((e.clientY - b.top) / b.height * R))); setSel(i * K + j) }
  const toggle = (on: boolean, set: (v: boolean) => void, a: string, b: string, off = false) => <><button className="lab-btn" disabled={off} aria-pressed={!on} onClick={() => set(false)}>{a}</button><button className="lab-btn" disabled={off} aria-pressed={on} onClick={() => set(true)}>{b}</button></>
  return <LabFrame title="把数字压扁" hint="左边是原来的数字，右边是压缩后的：青为正，粉为负，越亮越大。在图上划过，看某个数字被挪到了哪个格点。">
    <div className="ql-row" style={{ marginTop: 0, marginBottom: 14 }}>{MODES.map(([k, n]) => <button key={k} className="lab-btn" aria-pressed={mode === k} onClick={() => setMode(k)}>{n}</button>)}</div>
    <div className="ql-names"><span>原来</span><span>压缩后</span></div>
    <canvas ref={map} tabIndex={0} role="application" aria-label={`数字矩阵，方向键移动。当前原值 ${v.toFixed(4)}，压缩后 ${q.toFixed(4)}`} style={{ cursor: 'crosshair' }}
      onPointerDown={e => { drag.current = true; e.currentTarget.setPointerCapture(e.pointerId); pick(e) }} onPointerMove={e => { if (drag.current || e.pointerType === 'mouse') pick(e) }} onPointerUp={() => { drag.current = false }} onPointerCancel={() => { drag.current = false }}
      onKeyDown={e => { const d = { ArrowUp: -K, ArrowDown: K, ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (d) { e.preventDefault(); setSel(s => (s + d + R * K) % (R * K)) } }} />
    <div style={{ marginTop: 16 }}><canvas ref={hist} style={{ touchAction: 'pan-y' }} role="img" aria-label="数值分布与量化格点" /></div>
    <div className="lab-readout"><span>这个数字<b>{v.toFixed(4).replace('-', '−')}</b></span><span>变成<b>{q.toFixed(4).replace('-', '−')}</b></span><span>偏了<b>{Math.abs(v - q).toFixed(4)}</b></span></div>
    <p className="ql-say">{say}</p>
    <div className="ql-size"><span>70 亿参数的模型</span><div><span style={{ width: `${bits / 32 * 100}%` }} /></div><b>{size.toFixed(1)} GB</b></div>
    <div className="lab-readout"><span>信噪比<b>{sqnr === Infinity ? '无损' : sqnr.toFixed(1) + ' dB'}</b></span><span>最惨一行的误差<b>{(worst * 100).toFixed(worst < .1 ? 1 : 0)}%</b></span></div>
    <div className="ql-row">{toggle(per, setPer, '整块一把尺', '逐通道各一把')}</div>
    <div className="ql-row">{toggle(asym, setAsym, '对称', '非对称', mode === 't')}</div>
    <div className="ql-row">{toggle(act, setAct, '压权重', '压激活值')}<button className="lab-btn" aria-pressed={outlier} onClick={() => setOutlier(!outlier)}>塞进一个离群值</button></div>
  </LabFrame>
}

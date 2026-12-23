// 缩放定律预算师：L(N,D) = E + A/N^α + B/D^β，C ≈ 6ND。
// 系数一：Hoffmann et al. 2022（arXiv 2203.15556）式 (10)。系数二：Epoch AI 2024 重新拟合（arXiv 2404.10102）。
import { useEffect, useRef, useState } from 'react'
import { C as K, LabFrame, Slider, useCanvas } from './kit'
import './scaling-curve.css'

const FITS = [
  { n: '原论文 2022', E: 1.69, A: 406.4, a: .34, B: 410.7, b: .28 },
  { n: '重新拟合 2024', E: 1.8172, A: 482.01, a: .3478, B: 2085.43, b: .3658 },
]
type Fit = typeof FITS[0]
const MODELS = [
  { n: 'GPT-3', N: 175e9, D: 300e9 }, { n: 'Gopher', N: 280e9, D: 300e9 }, { n: 'Chinchilla', N: 70e9, D: 1.4e12 }, { n: 'Llama 3 70B', N: 70e9, D: 15e12 },
]
const parts = (f: Fit, N: number, D: number) => ({ small: f.A / N ** f.a, thin: f.B / D ** f.b })
const loss = (f: Fit, N: number, C: number) => { const p = parts(f, N, C / 6 / N); return f.E + p.small + p.thin }
/** 固定 C 时令 dL/dN = 0：αA·N^-α = βB·(C/6N)^-β */
const best = (f: Fit, C: number) => ((f.a * f.A) / (f.b * f.B) * (C / 6) ** f.b) ** (1 / (f.a + f.b))
const zh = (n: number) => { const [d, u] = n >= 1e12 ? [1e12, '万亿'] : n >= 1e8 ? [1e8, '亿'] : n >= 1e4 ? [1e4, '万'] : [1, '']; const v = n / d; return (v >= 100 ? Math.round(v).toLocaleString() : v >= 10 ? v.toFixed(0) : v.toFixed(1)) + ' ' + u }
const sup = (n: number) => String(n).replace(/./g, c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c] ?? '⁻')
const sci = (v: number) => { const e = Math.floor(v + 1e-9), m = 10 ** (v - e); return `${m.toFixed(1)}×10${sup(e)}` }

export default function ScalingCurve() {
  const [lc, setLc] = useState(Math.log10(6 * 175e9 * 300e9)), [ln, setLn] = useState(Math.log10(175e9)), [log, setLog] = useState(true), [fi, setFi] = useState(0)
  const f = FITS[fi], C = 10 ** lc, no = best(f, C), lo = Math.log10(no) - 2.1, hi = Math.log10(no) + 2.1
  const N = 10 ** Math.max(lo, Math.min(hi, ln)), D = C / 6 / N, p = parts(f, N, D), L = f.E + p.small + p.thin, Lo = loss(f, no, C), ratio = D / N
  const drag = useRef(false), G = useRef({ x0: 40, x1: 100 })
  const nMax = no * 6 // 线性坐标时显示的上限
  const toX = (n: number, x0: number, x1: number) => log ? x0 + (Math.log10(n) - lo) / (hi - lo) * (x1 - x0) : x0 + n / nMax * (x1 - x0)
  const near = MODELS.filter(m => Math.abs(Math.log10(6 * m.N * m.D) - lc) < .06)
  const cv = useCanvas(w => Math.max(230, Math.min(320, w * .52)), (c, w, h) => {
    const x0 = 34, x1 = w - 8, y0 = h - 40, y1 = 26; G.current = { x0, x1 }
    const top = Math.min(f.E + 3.2, Math.max(loss(f, 10 ** lo, C), loss(f, 10 ** hi, C), Lo + .4)) + .08, bot = f.E - .25, Y = (v: number) => y0 - (Math.max(bot, Math.min(top, v)) - bot) / (top - bot) * (y0 - y1)
    const at = (x: number) => log ? 10 ** (lo + (x - x0) / (x1 - x0) * (hi - lo)) : Math.max(1e-4, (x - x0) / (x1 - x0)) * nMax
    const xs = Array.from({ length: Math.ceil((x1 - x0) / 2) + 1 }, (_, i) => Math.min(x1, x0 + i * 2)), P = xs.map(x => { const n = at(x), q = parts(f, n, C / 6 / n); return { x, s: f.E + q.small, l: f.E + q.small + q.thin } })
    const area = (u: (q: typeof P[0]) => number, d: (q: typeof P[0]) => number, col: string, al: number) => { c.fillStyle = col; c.globalAlpha = al; c.beginPath(); P.forEach(q => c.lineTo(q.x, Y(u(q)))); [...P].reverse().forEach(q => c.lineTo(q.x, Y(d(q)))); c.fill(); c.globalAlpha = 1 }
    area(() => f.E, () => bot, K.mist, .3); area(q => q.s, () => f.E, K.cyan, .3); area(q => q.l, q => q.s, K.orange, .3)
    c.strokeStyle = K.glow; c.lineWidth = 2.4; c.lineJoin = 'round'; c.beginPath(); P.forEach(q => c.lineTo(q.x, Y(q.l))); c.stroke()
    c.font = '11.5px "Noto Sans SC Variable","PingFang SC",sans-serif'; c.fillStyle = K.haze; c.textBaseline = 'middle'; c.textAlign = 'right'
    const st = top - bot > 2.2 ? 1 : .5; for (let v = Math.ceil(bot / st) * st; v < top; v += st) c.fillText(v.toFixed(1), x0 - 7, Y(v))
    c.textAlign = 'left'; c.fillText('损失', 2, 10); c.textAlign = 'center'
    const ticks = log ? Array.from({ length: 5 }, (_, i) => 10 ** Math.ceil(lo + i)).filter(n => n <= 10 ** hi) : [1, 2, 3, 4, 5].map(i => i * no)
    let lastX = -99; ticks.forEach(n => { const x = toX(n, x0, x1); if (x > x1 - 22 || x - lastX < 58) return; lastX = x; c.fillText(zh(n), x, y0 + 12); c.fillRect(x, y0, 1, 4) }); c.fillText('参数量，越往右模型越大、读的书越少', (x0 + x1) / 2, h - 9)
    c.fillStyle = K.mist; c.fillStyle = K.haze; c.fillText('不可约的损失', (x0 + x1) / 2, (Y(f.E) + y0) / 2)
    const xo = toX(no, x0, x1); c.strokeStyle = K.green; c.setLineDash([3, 4]); c.lineWidth = 1.3; c.beginPath(); c.moveTo(xo, Y(Lo)); c.lineTo(xo, y0); c.stroke(); c.setLineDash([]); c.fillStyle = K.green; c.beginPath(); c.arc(xo, Y(Lo), 5, 0, 7); c.fill(); 
    near.forEach(m => { const x = toX(m.N, x0, x1); if (x > x1) return; const y = Y(loss(f, m.N, C)); c.strokeStyle = K.haze; c.lineWidth = 1.5; c.beginPath(); c.arc(x, y, 5, 0, 7); c.stroke(); c.fillStyle = K.haze; c.textAlign = x > w * .6 ? 'right' : 'left'; c.fillText(m.n, x + (x > w * .6 ? -12 : 12), y - 14); c.textAlign = 'center' })
    const x = Math.min(x1, toX(N, x0, x1)); c.strokeStyle = K.yellow; c.lineWidth = 1.5; c.beginPath(); c.moveTo(x, y1 - 8); c.lineTo(x, y0); c.stroke(); c.fillStyle = K.yellow; c.beginPath(); c.arc(x, Y(L), 7, 0, 7); c.fill()
    if (Math.abs(x - xo) > 34) { c.fillStyle = K.green; c.fillText('最优', xo, Y(Lo) - 16) }
    c.fillStyle = K.yellow; c.textAlign = x > w - 70 ? 'right' : x < 90 ? 'left' : 'center'; c.fillText(`你 ${L.toFixed(3)}`, x + (x > w - 70 ? 4 : 0), 10)
  }, [lc, ln, log, fi])
  useEffect(() => { document.fonts?.ready.then(() => cv.repaint()) }, [])
  const move = (e: React.PointerEvent) => { const { x0, x1 } = G.current, t = Math.max(.002, Math.min(1, (e.clientX - e.currentTarget.getBoundingClientRect().left - x0) / (x1 - x0))); setLn(log ? lo + t * (hi - lo) : Math.max(lo, Math.log10(t * nMax))) }
  const days = C / (1000 * 4e14 * 86400), gap = L - Lo, books = D / 1.3e5
  // 要达到同样的损失，最优配置只需要多少算力
  let need = C; { let a = 10, b = lc; for (let i = 0; i < 40; i++) { const m = (a + b) / 2; if (loss(f, best(f, 10 ** m), 10 ** m) > L) a = m; else b = m } need = 10 ** b }
  const waste = 1 - need / C
  const say = waste < .02 ? `正中靶心。参数 ${zh(N)}，数据 ${zh(D)} token，每个参数配 ${ratio.toFixed(0)} 个 token。同样的钱，换别的分法都更差。`
    : N > no ? `模型太大，书读得太少，每个参数只摊到 ${ratio < 10 ? ratio.toFixed(1) : ratio.toFixed(0)} 个 token。按最优配方，花 ${Math.round((1 - waste) * 100)}% 的算力就能做到同样的损失。`
      : `数据喂得很足，模型却太小，学不动了。损失里 ${Math.round(p.small / (p.small + p.thin) * 100)}% 的可降部分都怪它小。按最优配方，${Math.round((1 - waste) * 100)}% 的算力就能打平。不过小模型以后每次回答都便宜，很多团队是故意选这边的。`
  return <LabFrame title="缩放定律预算师" hint={<>你有一笔固定的算力，要分给“更大的模型”和“更多的数据”。训练算力约等于 6 × 参数量 × token 数，这头多一点，那头就得少一点。拖动黄线找最低点。</>}>
    <div className="scc-bar" role="group" aria-label="真实模型的配置">{MODELS.map(m => { const on = Math.abs(Math.log10(6 * m.N * m.D) - lc) < .005 && Math.abs(Math.log10(m.N) - ln) < .01; return <button key={m.n} className="lab-btn" aria-pressed={on} onClick={() => { setLc(Math.log10(6 * m.N * m.D)); setLn(Math.log10(m.N)) }}>{m.n}</button> })}
      <button className="lab-btn" onClick={() => setLn(Math.log10(no))}>跳到最优点</button></div>
    <div><canvas ref={cv.ref} style={{ cursor: 'ew-resize', touchAction: 'pan-y' }} role="img" aria-label={say} onPointerDown={e => { drag.current = true; e.currentTarget.setPointerCapture(e.pointerId); move(e) }} onPointerMove={e => drag.current && move(e)} onPointerUp={() => { drag.current = false }} onPointerCancel={() => { drag.current = false }} /></div>
    <ul className="scc-key"><li><i style={{ background: K.orange }} />数据太少造成的 {p.thin.toFixed(3)}</li><li><i style={{ background: K.cyan }} />模型太小造成的 {p.small.toFixed(3)}</li><li><i style={{ background: K.mist }} />再有钱也降不掉的 {f.E.toFixed(2)}</li></ul>
    <p className="scc-say" aria-live="polite">{say}</p>
    <div className="lab-controls">
      <Slider label="算力预算" min={18} max={27} step={.05} value={lc} onChange={v => { setLc(v); setLn(ln + (Math.log10(best(f, 10 ** v)) - Math.log10(no))) }} format={v => sci(v) + ' FLOP'} />
      <Slider label="参数量" min={lo} max={hi} step={.02} value={Math.max(lo, Math.min(hi, ln))} onChange={setLn} format={() => zh(N)} />
      <button className="lab-btn" aria-pressed={log} onClick={() => setLog(!log)}>对数坐标</button>
    </div>
    <div className="lab-readout"><span>数据<b>{zh(D)} token</b></span><span>约等于<b>{zh(books)} 本书</b></span><span>1000 张 H100 要跑<b>{days < 1 / 24 ? '不到 1 小时' : days < 2 ? `${(days * 24).toFixed(0)} 小时` : days > 730 ? `${(days / 365).toFixed(0)} 年` : `${days.toFixed(0)} 天`}</b></span><span>比最优高<b>{gap.toFixed(3)}</b></span></div>
    <div className="scc-src"><span role="group" aria-label="系数来源">{FITS.map((x, i) => <button key={x.n} aria-pressed={fi === i} onClick={() => setFi(i)}>{x.n}</button>)}</span>
      <code>L = {f.E} + {f.A}/N^{f.a} + {f.B}/D^{f.b}</code>
      <p>{fi ? '系数来自 Epoch AI 对原论文数据的重新拟合（arXiv 2404.10102）。它得出的最优比例大约是每个参数 20 个 token，和 Chinchilla 实际的配方对得上。' : '系数来自 Chinchilla 论文（arXiv 2203.15556）式 (10)。后来有人发现这组拟合偏了，它给出的最优数据量比论文自己推荐的“约 20 倍”高。切到另一组比比看。'}一本书按 13 万 token、每张 H100 按有效 4×10¹⁴ FLOP/秒粗估。公式只管预训练损失，模型数据口径不同，别拿来给真实模型排名。</p></div>
  </LabFrame>
}

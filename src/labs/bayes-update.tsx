import { useEffect, useMemo, useRef, useState } from 'react'
import { C, LabFrame, reducedMotion, rng, Slider, useCanvas, useLoop } from './kit'
import './bayes-update.css'

const N = 1000
export const posterior = (p: number, sens: number, fpr: number) => p * sens / (p * sens + (1 - p) * fpr || 1)
const logit = (p: number) => Math.log(p / (1 - p)), sig = (z: number) => 1 / (1 + Math.exp(-z))
const pct = (v: number) => v > 0.9995 ? '>99.9%' : v < .0995 || v > .9905 ? (v * 100).toFixed(1).replace('.0', '') + '%' : Math.round(v * 100) + '%'
// 每个小人的“命”是固定的：拖滑块时只有边缘的人变身份，而不是全员洗牌
const FATE = (() => { const r = rng(42), a = Array.from({ length: N }, (_, i) => i); for (let i = N - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1));[a[i], a[j]] = [a[j], a[i]] } return a })()

export default function BayesUpdate() {
  const [prior, setPrior] = useState(0.01), [sens, setSens] = useState(0.9), [fpr, setFpr] = useState(0.09)
  const [guess, setGuess] = useState<number | null>(null), [split, setSplit] = useState(false), [hist, setHist] = useState<number[]>([]), [moving, setMoving] = useState(false), [, tick] = useState(0)
  const post = posterior(prior, sens, fpr), known = guess !== null
  const people = useMemo(() => {
    const sick = Math.round(prior * N), tp = Math.round(sick * sens), fp = Math.round((N - sick) * fpr), kind = new Uint8Array(N) // 0 健康阴 1 健康阳 2 患病阴 3 患病阳
    FATE.forEach((who, r) => { kind[who] = r < sick ? (r < tp ? 3 : 2) : (N - 1 - r < fp ? 1 : 0) })
    return { kind, tp, fp, fn: sick - tp, tn: N - sick - fp }
  }, [prior, sens, fpr])
  const pos = useRef<{ x: Float32Array; y: Float32Array; w: number } | null>(null)
  const geo = (w: number) => { const cols = w >= 460 ? 50 : 40, s = w / cols; return { cols, s, rows: N / cols } }
  const target = (w: number) => {
    const { cols, s } = geo(w), x = new Float32Array(N), y = new Float32Array(N), P = people.tp + people.fp, top = Math.ceil(P / cols)
    if (!split) for (let i = 0; i < N; i++) { x[i] = (i % cols + .5) * s; y[i] = (Math.floor(i / cols) + .5) * s + 24 }
    else {
      const seat = [0, 0, 0, 0], base = [people.fn, people.tp, 0, 0] // 患病者排在前面
      for (let i = 0; i < N; i++) { const k = people.kind[i], q = base[k] + seat[k]++, isP = k & 1; x[i] = (q % cols + .5) * s; y[i] = (Math.floor(q / cols) + .5) * s + 24 + (isP ? 0 : top * s + 28) }
    }
    return { x, y, top }
  }
  const { ref } = useCanvas(w => { const { s, rows } = geo(w); return Math.ceil((rows + 2) * s + 54) }, (c, w) => {
    const { s } = geo(w), t = target(w); if (!pos.current || pos.current.w !== w) pos.current = { x: t.x, y: t.y, w }
    const { x, y } = pos.current, r = s * .34
    c.font = '13px "Noto Sans SC Variable", sans-serif'; c.fillStyle = C.haze
    if (split) { c.fillText(`检测阳性 ${people.tp + people.fp} 人`, 2, 15); c.fillText(`检测阴性 ${people.tn + people.fn} 人`, 2, 24 + t.top * s + 18) } else c.fillText('1000 个来做检测的人', 2, 15)
    for (let i = 0; i < N; i++) {
      const k = people.kind[i]; c.beginPath(); c.arc(x[i], y[i], k ? r * 1.12 : r, 0, 7)
      if (k === 2) { c.strokeStyle = C.pink; c.lineWidth = 1.6; c.stroke() } else { c.fillStyle = k === 3 ? C.pink : k === 1 ? C.yellow : '#4a3f7c'; c.fill() }
    }
  }, [people, split, pos.current, moving])
  const paint = useRef(0)
  useEffect(() => { if (reducedMotion()) { if (pos.current) { const t = target(pos.current.w); pos.current = { ...t, w: pos.current.w } } tick(n => n + 1) } else setMoving(true) }, [people, split])
  useLoop(dt => {
    const p = pos.current; if (!p) return
    const t = target(p.w), k = 1 - Math.exp(-dt * 7); let far = 0
    for (let i = 0; i < N; i++) { const dx = t.x[i] - p.x[i], dy = t.y[i] - p.y[i]; p.x[i] += dx * k; p.y[i] += dy * k; far = Math.max(far, Math.abs(dx) + Math.abs(dy)) }
    if (far < .5) { p.x = t.x; p.y = t.y; setMoving(false) }
    pos.current = { ...p }; paint.current++; tick(n => n + 1)
  }, moving, ref)
  const touch = (f: () => void) => { f(); setHist([]); if (!known) setGuess(-1); setSplit(true) }
  const answer = (g: number) => { setGuess(g); setSplit(true) }
  const P = people.tp + people.fp
  const say = () => {
    if (!known) return '先凭直觉猜，猜错很正常：大多数医生第一次也猜错。'
    if (hist.length) return `一路更新：${[...hist, prior, post].map(pct).join('，再到 ')}。上一次的结论成了下一次的起点，这就是“更新”。（前提是两次检测各错各的，互不牵连。）`
    if (guess! > 0 && prior === .01) return (guess === 10 ? '猜对了，侦探。' : `你猜了 ${guess}%，直觉只看到了“准确率 90%”。`) + `阳性的 ${P} 人里，黄色的虚惊有 ${people.fp} 个：健康的人实在太多，哪怕只错 9%，也能淹没那 ${people.tp} 个真病人。`
    if (fpr < .0005) return '假阳性率归零：只要是阳性就一定有病。现实里没有这样的检测。'
    if (post < .5) return `阳性的人里，虚惊的（黄）比真病的（粉）还多。病越罕见，“阳性”两个字就越不值钱。`
    if (prior > .3) return `患病率本来就有 ${pct(prior)}，阳性只是把已有的怀疑坐实。证据的分量没变，起点变了。`
    return `现在阳性比较可信了。试试只调灵敏度，再试试只调假阳性率：哪一个对结果的影响大？`
  }
  return <LabFrame title="贝叶斯侦探" hint="一种病，100 人里有 1 人得。检测能抓出 90% 的病人，但也会冤枉 9% 的健康人。">
    <div className="bu-ask"><span>你的检测结果是阳性。你真的得病的概率大约是多少？</span>{[90, 50, 10].map(g => <button key={g} className="lab-btn" aria-pressed={guess === g} disabled={known && guess !== g} onClick={() => answer(g)}>大约 {g}%</button>)}</div>
    <canvas ref={ref} className="bu-cv" role="img" aria-label={`1000 人中：真阳性 ${people.tp}，假阳性 ${people.fp}，漏诊 ${people.fn}，健康阴性 ${people.tn}`} />
    <div className="bu-key"><span><i style={{ background: C.pink }} />有病，查出来了<b>{known ? people.tp : '?'}</b></span><span><i style={{ background: C.yellow }} />没病，被冤枉<b>{known ? people.fp : '?'}</b></span><span><i style={{ boxShadow: `inset 0 0 0 2px ${C.pink}` }} />有病，漏掉了<b>{known ? people.fn : '?'}</b></span><span><i style={{ background: '#4a3f7c' }} />没病，放行<b>{known ? people.tn : '?'}</b></span></div>
    {known && <div className="bu-frac"><span>阳性者真患病的概率</span><span className="q"><span>{pct(prior)} × {pct(sens)}</span><span>{pct(prior)} × {pct(sens)} + {pct(1 - prior)} × {pct(fpr)}</span></span><span>=</span><strong>{pct(post)}</strong></div>}
    <p className="bu-say" aria-live="polite">{say()}</p>
    <div className="lab-controls">
      <Slider label="患病率（先验）" value={logit(prior)} min={-6.9} max={6.9} step={.05} onChange={v => touch(() => setPrior(sig(v)))} format={() => pct(prior)} />
      <Slider label="灵敏度" value={sens} min={.5} max={1} step={.01} onChange={v => touch(() => setSens(v))} format={pct} />
      <Slider label="假阳性率" value={fpr} min={0} max={.3} step={.005} onChange={v => touch(() => setFpr(v))} format={v => (v * 100).toFixed(1) + '%'} />
      <button className="lab-btn primary" disabled={!known || hist.length > 3} onClick={() => { setHist([...hist, prior]); setPrior(Math.min(.999, post)) }}>又测一次，还是阳性</button>
      <button className="lab-btn" disabled={!known} aria-pressed={split} onClick={() => setSplit(!split)}>把阳性的人叫到一边</button>
      <button className="lab-btn" onClick={() => { setPrior(.01); setSens(.9); setFpr(.09); setHist([]) }}>恢复原题</button>
    </div>
  </LabFrame>
}

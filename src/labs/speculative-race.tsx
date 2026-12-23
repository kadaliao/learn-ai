// 投机解码赛跑：逐词抛硬币模拟草稿是否被接受，时间按真实的“草稿 k 次 + 校对 1 次”累计。
import { useMemo, useRef, useState } from 'react'
import { C, LabFrame, Slider, reducedMotion, rng, useCanvas, useLoop } from './kit'
import './speculative-race.css'

const TEXT = '实习生|写|得|飞快|，|总编|坐|在|旁边|一口气|看|完|五个|词|，|对|的|留下|，|错|的|当场|划掉|。|稿子|的|质量|还是|总编|的|水平|，|交稿|时间|却|早|了|一大截|。|前提|是|实习生|别|太|离谱|。'.split('|')
const WRONG = ['香蕉', '大概', '其实', '海豚', '然后', '明天', '老板', '微波炉', '突然', '可能', '三只', '哲学']
interface Round { t0: number; from: number; k: number; acc: number; t1: number; bad: string }
function race(p: number, k: number, cost: number, seed: number) {
  const r = rng(seed * 131 + 5), out: Round[] = []; let t = 0, i = 0
  while (i < TEXT.length) {
    const n = Math.min(k, TEXT.length - i); let acc = 0; while (acc < n && r() < p) acc++
    const t1 = t + n * cost + 1; out.push({ t0: t, from: i, k: n, acc, t1, bad: acc < n ? WRONG[Math.floor(r() * WRONG.length)] : '' })
    i += acc + 1; t = t1
  }
  return out
}
const theory = (p: number, k: number, c: number) => (p > .999 ? k + 1 : (1 - p ** (k + 1)) / (1 - p)) / (1 + k * c)
const KMAX = 12

export default function SpeculativeRace() {
  const [p, setP] = useState(.75), [k, setK] = useState(4), [cost, setCost] = useState(.1), [seed, setSeed] = useState(1), [run, setRun] = useState(false)
  const rounds = useMemo(() => race(p, k, cost, seed), [p, k, cost, seed]), end = rounds[rounds.length - 1].t1, slow = TEXT.length, finish = Math.max(end, slow)
  const clock = useRef(9.2), [now, setNow] = useState(9.2), box = useRef<HTMLDivElement>(null)
  const go = (v: number) => { clock.current = v; setNow(v) }
  useLoop(dt => { const v = clock.current + dt * 6.5; if (v >= finish) { go(finish); setRun(false) } else go(v) }, run, box)
  const set = (f: (v: number) => void) => (v: number) => { f(v); if (clock.current >= finish) go(9.2) }

  const nSlow = Math.min(TEXT.length, Math.floor(now + 1e-6)), finished = now >= finish, su = theory(p, k, cost)
  let bestK = 1; for (let q = 2; q <= KMAX; q++) if (theory(p, q, cost) > theory(p, bestK, cost)) bestK = q
  const bestV = theory(p, bestK, cost), done = rounds.filter(r => r.t1 <= now), cur = rounds.find(r => r.t0 <= now && r.t1 > now)
  const nFast = Math.min(TEXT.length, done.reduce((a, r) => a + r.acc + 1, 0)), tried = done.reduce((a, r) => a + Math.min(r.k, r.acc + 1), 0), okd = done.reduce((a, r) => a + r.acc, 0)

  const { ref } = useCanvas(170, (c, w, h) => {
    const L = 34, B = 26, max = Math.max(2, bestV * 1.15), X = (q: number) => L + (q - .5) / KMAX * (w - L - 10), Y = (v: number) => h - B - v / max * (h - B - 18)
    c.font = '12px sans-serif'; c.fillStyle = C.haze; c.textAlign = 'left'; c.fillText('理论加速比，横轴是草稿长度', L, 11)
    c.textAlign = 'right'; const st = max > 4 ? 2 : 1; for (let v = st; v < max; v += st) { c.fillText(v + '×', L - 6, Y(v) + 4) }
    for (let q = 1; q <= KMAX; q++) { const v = theory(p, q, cost), bw = (w - L - 10) / KMAX - 4; c.fillStyle = q === k ? C.yellow : v < 1 ? C.pink : q === bestK ? C.green : '#4b3f86'; c.beginPath(); c.roundRect(X(q) - bw / 2, Y(v), bw, h - B - Y(v), [2, bw * .35, 0, 0]); c.fill(); c.fillStyle = q === k ? C.yellow : C.haze; c.textAlign = 'center'; c.fillText(String(q), X(q), h - 8) }
    c.strokeStyle = C.glow; c.lineWidth = 1; c.setLineDash([4, 4]); c.beginPath(); c.moveTo(L, Y(1)); c.lineTo(w - 8, Y(1)); c.stroke(); c.setLineDash([])
  }, [p, k, cost])

  const verdict = su < 1 ? `帮倒忙：理论上只有 ${su.toFixed(2)} 倍速。草稿大多被划掉，写草稿的时间白花了。`
    : k > bestK + 1 ? `草稿写得太长。一旦前面错一个词，后面全部作废；写 ${bestK} 个就收手，能到 ${bestV.toFixed(2)} 倍。`
      : k < bestK - 1 ? `实习生这么靠谱，可以放手让他多写点：一次 ${bestK} 个词能到 ${bestV.toFixed(2)} 倍。`
        : `理论加速 ${su.toFixed(2)} 倍，草稿长度已经接近最佳。`
  const race1 = finished ? (end < slow ? `这一场投机解码用时 ${end.toFixed(1)}，普通解码 ${slow}，快了 ${(slow / end).toFixed(2)} 倍。两边交出的稿子一字不差。` : `这一场投机解码反而输了：${end.toFixed(1)} 对 ${slow}。`) : ''
  return <LabFrame title="草稿与校对" hint="大模型（总编）每写一个词要花 1 份时间。小模型（实习生）先飞快地写几个词，总编一次看完，从第一个错词起划掉重来。这里用抛硬币模拟“草稿有没有被接受”。">
    <div ref={box}>
      <div className="sr-lane"><p className="sr-head"><span>总编一个词一个词写</span><b>{nSlow} / {TEXT.length} 词</b></p><p className="sr-text">{TEXT.slice(0, nSlow).join('')}<span className="ghost">{TEXT.slice(nSlow).join('')}</span></p></div>
      <div className="sr-lane"><p className="sr-head"><span>实习生起草，总编校对</span><b>{nFast} / {TEXT.length} 词</b></p>
        <p className="sr-text">{done.map((r, i) => <span key={i}><span className="ok">{TEXT.slice(r.from, r.from + r.acc).join('')}</span>{r.bad && <s>{r.bad}</s>}{TEXT[r.from + r.acc]}</span>)}
          {cur && <span className="draft">{Array.from({ length: Math.min(cur.k, Math.floor((now - cur.t0) / cost + 1e-6)) }, (_, j) => j < cur.acc ? TEXT[cur.from + j] : j === cur.acc ? cur.bad : WRONG[(cur.from + j * 5) % WRONG.length]).join('')}</span>}</p></div>
    </div>
    <p className="sr-key"><span style={{ '--c': C.orange } as React.CSSProperties}>等待校对的草稿</span><span style={{ '--c': C.green } as React.CSSProperties}>草稿被接受</span><span style={{ '--c': C.pink } as React.CSSProperties}>被划掉</span><span style={{ '--c': C.glow } as React.CSSProperties}>总编亲笔</span></p>
    <div className="lab-controls">
      <button className="lab-btn primary" onClick={() => { if (reducedMotion()) return finished ? (setSeed(seed + 1), go(0)) : go(finish); if (run) return setRun(false); if (finished) { setSeed(seed + 1); go(0) } setRun(true) }}>{run ? '暂停' : finished ? '再比一场' : '开跑'}</button>
      {!finished && <button className="lab-btn" onClick={() => { setRun(false); go(finish) }}>直接看结果</button>}
    </div>
    <p className="sr-say">{race1}{verdict}</p>
    <div className="lab-controls" style={{ marginTop: 0, marginBottom: 14 }}>
      <Slider label="每个草稿词被接受的概率" value={p} min={0} max={.98} step={.01} onChange={set(setP)} format={v => Math.round(v * 100) + '%'} />
      <Slider label="一次写几个草稿词" value={k} min={1} max={KMAX} onChange={set(setK)} />
      <Slider label="草稿词的成本" value={cost} min={.02} max={.6} step={.02} onChange={set(setCost)} format={v => v.toFixed(2)} />
    </div>
    <canvas ref={ref} style={{ touchAction: 'pan-y' }} role="img" aria-label={`草稿长度 ${k} 时理论加速 ${su.toFixed(2)} 倍，最佳长度 ${bestK}`} />
    <div className="lab-readout"><span>总编开工<b>{done.length} 次</b></span><span>平均每次过稿<b>{done.length ? (nFast / done.length).toFixed(1) : '0'} 词</b></span><span>实测接受率<b>{tried ? Math.round(okd / tried * 100) + '%' : '还没有'}</b></span></div>
  </LabFrame>
}

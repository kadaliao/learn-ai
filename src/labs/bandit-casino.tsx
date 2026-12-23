// 五台老虎机：用户先拉 40 次，再与真实运行的 ε-greedy / UCB1 / Thompson 比遗憾。
import { useMemo, useState } from 'react'
import { C, LabFrame, Slider, gauss, rng, useCanvas } from './kit'
import './bandit-casino.css'

const NAMES = ['招财猫', '老实人', '铁公鸡', '海妖', '七点半'], T = 40
const machines = (seed: number) => { const r = rng(seed * 977), p = [.2, .34, .45, .56, .7].map(v => v + (r() - .5) * .08); for (let i = 4; i > 0; i--) { const j = Math.floor(r() * (i + 1));[p[i], p[j]] = [p[j], p[i]] } return p }
function gammaSample(k: number, r: () => number) { const d = k - 1 / 3, c = 1 / Math.sqrt(9 * d); for (;;) { const x = gauss(r), v = (1 + c * x) ** 3; if (v > 0 && Math.log(r() || 1e-9) < .5 * x * x + d - d * v + d * Math.log(v)) return d * v } }
const beta = (a: number, b: number, r: () => number) => { const x = gammaSample(a, r); return x / (x + gammaSample(b, r)) }
type Policy = (n: number[], s: number[], t: number, r: () => number) => number
const top = (f: (i: number) => number) => { let b = 0, v = -Infinity; for (let i = 0; i < 5; i++) { const x = f(i); if (x > v) { v = x; b = i } } return b }
const greedy = (eps: number): Policy => (n, s, _t, r) => r() < eps ? Math.floor(r() * 5) : top(i => (n[i] ? s[i] / n[i] : .5) + r() * 1e-6)
const ucb: Policy = (n, s, t, r) => top(i => n[i] ? s[i] / n[i] + Math.sqrt(2 * Math.log(t + 1) / n[i]) : 1e6 + r())
const thompson: Policy = (n, s, _t, r) => top(i => beta(1 + s[i], 1 + n[i] - s[i], r))
/** 多次独立运行的平均累计遗憾 */
function simulate(p: number[], pick: Policy, horizon: number) {
  const runs = horizon > T ? 100 : 400, out = new Float64Array(horizon + 1), best = Math.max(...p), r = rng(11)
  for (let k = 0; k < runs; k++) { const n = [0, 0, 0, 0, 0], s = [0, 0, 0, 0, 0]; let reg = 0; for (let t = 0; t < horizon; t++) { const a = pick(n, s, t, r); n[a]++; if (r() < p[a]) s[a]++; reg += best - p[a]; out[t + 1] += reg / runs } }
  return out
}
function belief(n: number, s: number) { // Beta(1+s, 1+n-s) 的形状
  const y = Array.from({ length: 41 }, (_, i) => { const x = (i + .5) / 41; return s * Math.log(x) + (n - s) * Math.log(1 - x) }), m = Math.max(...y)
  return 'M0,40 ' + y.map((v, i) => `L${i * 2.5},${(40 - 34 * Math.exp(v - m) * (n ? 1 : .35)).toFixed(1)}`).join(' ') + ' L100,40Z'
}

export default function BanditCasino() {
  const [seed, setSeed] = useState(1), [pulls, setPulls] = useState<{ a: number; win: boolean }[]>([]), [eps, setEps] = useState(.1), [long, setLong] = useState(false)
  const p = useMemo(() => machines(seed), [seed]), horizon = long ? 1000 : T, over = pulls.length >= T, best = Math.max(...p)
  const eg = useMemo(() => simulate(p, greedy(eps), horizon), [p, eps, horizon]), uc = useMemo(() => simulate(p, ucb, horizon), [p, horizon]), th = useMemo(() => simulate(p, thompson, horizon), [p, horizon])
  const n = [0, 0, 0, 0, 0], s = [0, 0, 0, 0, 0]; pulls.forEach(x => { n[x.a]++; if (x.win) s[x.a]++ })
  const mine = [0]; pulls.forEach(x => mine.push(mine[mine.length - 1] + best - p[x.a]))
  const pull = (a: number) => setPulls(q => q.length >= T ? q : [...q, { a, win: Math.random() < p[a] }])
  const wins = s.reduce((a, b) => a + b, 0), last = pulls[pulls.length - 1]

  const { ref } = useCanvas(230, (c, w, h) => {
    const lines: [string, string, ArrayLike<number>][] = [['ε-greedy', C.orange, eg], ['UCB', C.cyan, uc], ['Thompson', C.green, th]]
    if (over && !long) lines.push(['你', C.yellow, mine])
    const max = Math.max(...lines.map(l => l[2][l[2].length - 1])) * 1.08, L = 34, R = 78, B = 24, X = (t: number) => L + t / horizon * (w - L - R), Y = (v: number) => h - B - v / max * (h - B - 14)
    c.font = '12px sans-serif'; c.strokeStyle = C.line; c.fillStyle = C.haze; c.lineWidth = 1
    const tick = max > 60 ? 40 : max > 25 ? 10 : max > 10 ? 5 : 2
    for (let v = 0; v < max; v += tick) { c.beginPath(); c.moveTo(L, Y(v)); c.lineTo(w - R, Y(v)); c.stroke(); c.textAlign = 'right'; c.fillText(String(v), L - 6, Y(v) + 4) }
    c.textAlign = 'center'; for (const f of [.25, .5, .75, 1]) c.fillText(String(horizon * f), X(horizon * f), h - 6)
    c.textAlign = 'left'; c.fillText('比一直拉最好的那台少赢了多少次', L + 6, 12)
    const ends = lines.map(l => ({ l, y: Y(l[2][l[2].length - 1]) })).sort((a, b) => a.y - b.y); for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 15)
    for (const { l: [name, col, d], y } of ends) { c.strokeStyle = col; c.lineWidth = name === '你' ? 3 : 2; c.beginPath(); const st = Math.max(1, Math.floor(horizon / 200)); for (let t = 0; t <= horizon; t += st) c.lineTo(X(t), Y(d[t])); c.stroke(); c.fillStyle = col; c.fillText(name, w - R + 8, Math.min(y, h - B) + 4) }
  }, [eg, uc, th, over, long, pulls])

  let say: string
  if (!pulls.length) say = '五台机器的中奖率各不相同，牌子上不写。你有 40 枚硬币，先随便拉一台。'
  else if (!over) {
    const untried = NAMES.filter((_, i) => !n[i]), lead = top(i => n[i] ? s[i] / n[i] : -1)
    say = pulls.length < 6 ? `${last.win ? '中了！' : '没中。'}屏幕上的小山是你对这台机器的判断：山越宽，心里越没底。`
      : untried.length ? `你还没碰过${untried.join('、')}。也许最好的那台就在里面，也许不在。这就是探索的代价。`
        : n[lead] > pulls.length * .6 ? `你基本认准了${NAMES[lead]}（${s[lead]}/${n[lead]}）。要是看走眼了，后面的硬币会一直亏在它身上。`
          : `目前${NAMES[lead]}领先，拉了 ${n[lead]} 次中 ${s[lead]} 次。还剩 ${T - pulls.length} 枚，继续试，还是押它？`
  } else {
    const reg = mine[T], res = [['ε-greedy', eg[T]], ['UCB', uc[T]], ['Thompson', th[T]]] as [string, number][], beat = res.filter(x => reg < x[1]).map(x => x[0]), fav = top(i => n[i])
    say = long ? '拉长到 1000 次再看：固定 ε 的那条一直斜着往上走，因为它永远在按比例浪费；UCB 和 Thompson 越来越平，它们知道什么时候不用再试了。'
      : `揭晓：最好的是${NAMES[p.indexOf(best)]}（${Math.round(best * 100)}%），你拉得最多的是${NAMES[fav]}。你比最优少赢约 ${reg.toFixed(1)} 次，${beat.length ? `胜过了${beat.join('、')}的平均水平` : '三个算法平均都比你强'}。${beat.length === 3 ? '单次有运气成分，换一批机器再证明一次。' : ''}`
  }
  return <LabFrame title="五台老虎机" hint="点机器投币，数字键 1–5 也行。拉满 40 次后揭晓真实中奖率，再把你的曲线和三种算法放在一起比。三条算法曲线是在同样的机器上真跑几百遍取的平均。">
    <div className="bc-machines" onKeyDown={e => { const k = +e.key - 1; if (k >= 0 && k < 5) pull(k) }}>
      {NAMES.map((name, i) => <button key={i} className={'bc-m' + (over && p[i] === best ? ' best' : '')} aria-disabled={over} data-last={last?.a === i && !over ? (last.win ? '1' : '0') : undefined} onClick={() => pull(i)} aria-label={`${name}，拉了 ${n[i]} 次，中 ${s[i]} 次`}>
        <svg viewBox="0 0 100 42" preserveAspectRatio="none" aria-hidden="true"><path d={belief(n[i], s[i])} fill={over && p[i] === best ? C.green : C.violet} opacity={n[i] ? .85 : .35} />{over && <line x1={p[i] * 100} x2={p[i] * 100} y1="0" y2="42" stroke={C.yellow} strokeWidth="2" vectorEffect="non-scaling-stroke" />}</svg>
        {name}<small>{over ? `真实 ${Math.round(p[i] * 100)}%` : `${s[i]} / ${n[i]}`}</small></button>)}
    </div>
    <p className="bc-say" role="status">{say}</p>
    <canvas ref={ref} style={{ touchAction: 'pan-y' }} role="img" aria-label="累计遗憾曲线" />
    <div className="lab-controls">
      {over ? <button className="lab-btn primary" onClick={() => { setPulls([]); setSeed(seed + 1); setLong(false) }}>换一批机器再来</button>
        : <button className="lab-btn" onClick={() => setPulls(q => { const o = [...q]; while (o.length < T) { const a = Math.floor(Math.random() * 5); o.push({ a, win: Math.random() < p[a] }) } return o })}>剩下的闭眼乱拉</button>}
      <button className="lab-btn" aria-pressed={long} onClick={() => setLong(!long)}>看 1000 次的长跑</button>
      <Slider label="ε-greedy 乱试的比例" value={eps} min={0} max={.5} step={.02} onChange={setEps} format={v => Math.round(v * 100) + '%'} />
    </div>
    <div className="lab-readout"><span>剩余硬币<b>{T - pulls.length}</b></span><span>中奖<b>{wins} 次</b></span></div>
  </LabFrame>
}

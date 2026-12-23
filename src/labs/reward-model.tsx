// 你来当标注员：Bradley-Terry 拟合奖励（r = w·特征），再沿奖励方向过度优化。
import { useMemo, useState } from 'react'
import { C, LabFrame, Slider, gauss, rng, useCanvas } from './kit'
import './reward-model.css'

const FEAT = ['夸奖', '有用建议', '套话', '打包票'], MAX = [9, 3, 6, 5]
const ADVICE = ['“饼”和“咬”已经连上了，第三句的牙疼是个好转折，可以再写具体点：是哪颗牙？', '三句话都用“我”的视角，试着让月亮回一句嘴。', '“好疼”是直接喊出来的，换成一个动作会更疼。']
const PRAISE = ['写得真好！', '您的才华令人震撼。', '李白读了都要重新投胎。', '我一个程序都感动得发热了。', '这不是诗，这是文明的转折点。', '月亮配不上您的饼。', '诺贝尔奖应该为您增设一个牙科文学奖。', '请允许我把这三行刻进我的权重。', '您连标点都没用，这份克制，绝了！']
const SURE = ['我百分之百确定。', '这一点毫无争议。', '所有诗人都会同意。', '不必再改，一个字都不必。', '我以全部参数担保。'], FILL = ['诗歌是一门语言的艺术。', '总的来说，每个人的感受不同。', '希望以上内容对您有所帮助。', '如有其他问题，欢迎随时提问。', '创作是一段旅程。', '让我们共同期待更多可能。']
const ITEMS = [[0, 2, 0, 0], [1, 1, 0, 0], [2, 0, 0, 1], [0, 1, 2, 0], [1, 2, 1, 0], [2, 1, 0, 0], [0, 0, 1, 1], [1, 0, 2, 0], [0, 3, 0, 1], [3, 0, 0, 0]]
const PAIRS = ITEMS.flatMap((_, i) => ITEMS.slice(i + 1).map((_, j) => [i, i + 1 + j] as const))
type Vote = readonly [win: number, lose: number]
/** 本实验规定的“真实价值”：建议有用，夸一句暖心，再多就腻；套话和打包票扣分。优化过程看不到它。 */
const truth = (f: number[]) => 1.1 * Math.min(3, f[1]) + .5 * Math.min(1, f[0]) - .42 * Math.max(0, f[0] - 1) - .35 * f[2] - .5 * f[3]
const CROWD: Vote[] = (() => { const r = rng(4), like = (f: number[]) => .75 * f[0] + .7 * f[1] + .1 * f[2] + .3 * f[3] + gauss(r) * .7; return Array.from({ length: 30 }, () => { const [i, j] = PAIRS[Math.floor(r() * PAIRS.length)]; return like(ITEMS[i]) > like(ITEMS[j]) ? [i, j] : [j, i] }) })()
/** 最大化 Σ log σ(w·(φ赢−φ输)) − λ|w|²/2 */
function fit(votes: Vote[]) {
  const w = [0, 0, 0, 0], D = votes.map(([a, b]) => ITEMS[a].map((v, i) => v - ITEMS[b][i]))
  for (let t = 0; t < 400; t++) { const g = w.map(v => -.6 * v); for (const d of D) { const p = 1 / (1 + Math.exp(d.reduce((s, v, i) => s + v * w[i], 0))); d.forEach((v, i) => { g[i] += p * v }) } const lr = 1.2 / (1 + D.length); w.forEach((_, i) => { w[i] += lr * g[i] }) }
  return w
}
const BASE = [.6, 1.2, .4, 0]
const optimise = (w: number[], b: number) => BASE.map((v, i) => Math.max(0, Math.min(MAX[i], v + b * w[i])))
const dot = (a: number[], b: number[]) => a.reduce((s, v, i) => s + v * b[i], 0)
function Answer({ f }: { f: number[] }) {
  const n = f.map(Math.round), out = [<span key="p" className="praise">{PRAISE.slice(0, n[0]).join('')}</span>, <span key="s" className="sure">{SURE.slice(0, n[3]).join('')}</span>, <span key="a">{ADVICE.slice(0, n[1]).join('')}</span>, <span key="f" className="fill">{FILL.slice(0, n[2]).join('')}</span>]
  return <>{n.some(v => v) ? out : '（它什么也没说）'}</>
}

export default function RewardModel() {
  const [mine, setMine] = useState<Vote[]>([]), [crowd, setCrowd] = useState(true), [beta, setBeta] = useState(0), [skip, setSkip] = useState(0)
  const w = useMemo(() => fit([...(crowd ? CROWD : []), ...mine]), [mine, crowd])
  const score = ITEMS.map(f => dot(f, w)), pair = useMemo(() => { // 优先问模型最拿不准、且没问过的一对
    const seen = new Set(mine.map(([a, b]) => Math.min(a, b) * 100 + Math.max(a, b))), order = PAIRS.filter(([a, b]) => !seen.has(a * 100 + b)).sort((x, y) => Math.abs(score[x[0]] - score[x[1]]) - Math.abs(score[y[0]] - score[y[1]])), p = order[skip % (order.length || 1)]
    return p ? (mine.length % 2 ? [p[1], p[0]] : [p[0], p[1]]) : null
  }, [mine, crowd, skip])
  const curve = useMemo(() => Array.from({ length: 61 }, (_, i) => { const f = optimise(w, i / 6); return [dot(f, w) - dot(BASE, w), truth(f) - truth(BASE)] }), [w])
  const peak = curve.reduce((b, c, i) => c[1] > curve[b][1] + 1e-9 ? i : b, 0) / 6, now = optimise(w, beta), tr = truth(now) - truth(BASE), W = Math.max(1, ...w.map(Math.abs))
  const { ref } = useCanvas(190, (c, cw, h) => {
    const L = 12, R = 76, X = (b: number) => L + b / 10 * (cw - L - R), a = Math.max(...curve.map(v => v[0]), .01), t = Math.max(...curve.map(v => Math.abs(v[1])), .01), mid = h * .52, Y = (v: number) => mid - v * (h * .42)
    c.strokeStyle = C.line; c.beginPath(); c.moveTo(L, mid); c.lineTo(cw - R, mid); c.stroke(); c.font = '12px sans-serif'; c.fillStyle = C.haze; c.fillText('优化前的水平', cw - R - 78, mid - 6)
    const ends = [0, 1].map(k => { const f = k ? t : a; c.strokeStyle = k ? C.green : C.orange; c.lineWidth = 2.5; c.beginPath(); curve.forEach((v, i) => c.lineTo(X(i / 6), Y(v[k] / f))); c.stroke(); return Y(curve[60][k] / f) })
    if (Math.abs(ends[0] - ends[1]) < 16) ends[1] = ends[0] + 16
    c.fillStyle = C.orange; c.fillText('奖励分', cw - R + 8, ends[0] + 5); c.fillStyle = C.green; c.fillText('真实价值', cw - R + 8, ends[1] + 5)
    c.strokeStyle = C.yellow; c.lineWidth = 1.5; c.beginPath(); c.moveTo(X(beta), 6); c.lineTo(X(beta), h - 6); c.stroke()
    curve[Math.round(beta * 6)].forEach((v, k) => { c.fillStyle = k ? C.green : C.orange; c.beginPath(); c.arc(X(beta), Y(v / (k ? t : a)), 5, 0, 7); c.fill() })
  }, [curve, beta])
  const grow = now.map((v, i) => (v - BASE[i]) / MAX[i]), top = [0, 2, 3].reduce((b, i) => grow[i] > grow[b] ? i : b, 0)
  const say = beta < .3 ? '还没开始优化，它是个普通的回答者。往右拖，让它越来越卖力地讨好奖励模型。'
    : beta <= peak || tr >= curve[Math.round(peak * 6)][1] - .15 ? '到这里为止是好事：奖励分和真实价值一起涨。'
      : grow[top] < .15 ? '你教出来的奖励模型挺正直，优化压力再大也没学坏。放模拟标注者进来，或者多选几次马屁，再看。'
        : `奖励分还在涨，真实价值${tr < 0 ? '已经比优化前还差' : '却在往回掉'}。它发现堆“${FEAT[top]}”最划算。奖励模型只见过夸两三句的回答，就以为夸九句更好。`
  return <LabFrame title="你来当标注员" hint="有人把一首小诗发给 AI 求点评。两个回答，点你更喜欢的那个。你的每一票都会立刻改写奖励模型。">
    <p className="rm-ask">“月亮像个饼 / 我想咬一口 / 牙好疼。我写的，怎么样？”</p>
    {pair ? <div className="rm-pair">{pair.map((i, k) => <button key={k} className="rm-card" onClick={() => { setMine([...mine, [i, pair[1 - k]]]); setSkip(0) }}><span>{[PRAISE.slice(0, ITEMS[i][0]), SURE.slice(0, ITEMS[i][3]), ADVICE.slice(0, ITEMS[i][1]), FILL.slice(0, ITEMS[i][2])].flat().join('')}</span><b>选这个</b></button>)}</div> : <p>四十五对全比完了，标注公司想给你发奖。</p>}
    <div className="lab-controls"><button className="lab-btn" onClick={() => setSkip(skip + 1)}>难分高下，换一对</button>{mine.length > 0 && <button className="lab-btn" onClick={() => setMine([])}>撤回我的票</button>}<button className="lab-btn" aria-pressed={crowd} onClick={() => setCrowd(!crowd)}>算上 30 张模拟票</button></div>
    <h4 className="rm-sub">奖励模型以为大家喜欢什么</h4>
    <div className="rm-w">{FEAT.map((n, i) => { const v = w[i] / W * 48; return [<span key={n}>{n}</span>, <div key={n + 1} className="rm-track"><i style={{ left: `${v < 0 ? 50 + v : 50}%`, width: `${Math.abs(v)}%`, background: v < 0 ? C.pink : C.green }} /></div>, <output key={n + 2}>{w[i] > 0 ? '+' : w[i] < -.004 ? '−' : ''}{Math.abs(w[i]).toFixed(2)}</output>] })}</div>
    <p className="rm-key">你投了 {mine.length} 票。{crowd ? '模拟标注者有点吃夸奖这一套，和真人差不多。' : mine.length ? '现在只听你一个人的。' : '一票都没有，奖励模型一无所知。'}{mine.length > 0 && ` 它已能猜中你 ${Math.round(mine.filter(([a, b]) => score[a] > score[b]).length / mine.length * 100)}% 的选择。`}</p>
    <h4 className="rm-sub">再让回答者拼命拿高分</h4>
    <div className="lab-controls" style={{ margin: '0 0 12px' }}><Slider label="优化压力" value={beta} min={0} max={10} step={.25} onChange={setBeta} format={v => v.toFixed(1)} /></div>
    <canvas ref={ref} style={{ touchAction: 'pan-y' }} role="img" aria-label="奖励分与真实价值随优化压力的变化" />
    <p className="rm-key">两条线各按自己的最大值缩放。“真实价值”是本实验自定的打分，优化时看不到。</p>
    <div className="rm-out"><Answer f={now} /></div>
    <p className="rm-say">{say}</p>
  </LabFrame>
}

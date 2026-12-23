import { useMemo, useState } from 'react'
import { C, LabFrame } from './kit'
import './entropy-game.css'

const lg = Math.log2
export const H = (p: number[]) => -p.reduce((s, v) => s + (v > 0 ? v * lg(v) : 0), 0)
export const CE = (p: number[], q: number[]) => -p.reduce((s, v, i) => s + (v > 0 ? v * lg(q[i]) : 0), 0)
const NAMES = ['晴', '多云', '下雨', '下雪', '下青蛙']
const TARGETS: [string, number[]][] = [['春天的小城', [.4, .3, .22, .07, .01]], ['沙漠', [.94, .04, .01, .005, .005]], ['完全说不准', [.2, .2, .2, .2, .2]]]
const p1 = (v: number) => v < .0995 ? (v * 100).toFixed(1) + '%' : Math.round(v * 100) + '%'

function Bars() {
  const [ti, setTi] = useState(0), [q, setQ] = useState([.1, .15, .35, .3, .1]), p = TARGETS[ti][1]
  const set = (i: number, raw: number) => { const v = Math.max(.002, Math.min(.98, raw)), rest = 1 - q[i]; const n = q.map((o, k) => k === i ? v : Math.max(.002, o / rest * (1 - v))), s = n.reduce((a, b) => a + b); setQ(n.map(x => x / s)) }
  const at = (i: number, e: React.PointerEvent<HTMLElement>) => { const r = e.currentTarget.getBoundingClientRect(); set(i, 1 - (e.clientY - r.top) / r.height) }
  const hp = H(p), ce = CE(p, q), kl = Math.max(0, ce - hp), hq = H(q), scale = Math.max(4, ce), worst = p.map((v, i) => v * lg(v / q[i])).reduce((b, v, i, a) => v > a[b] ? i : b, 0)
  const say = kl < .005 ? '严丝合缝。KL 归零，剩下的惊奇全是天气自己的，再聪明的预报员也省不掉。'
    : kl < .05 ? '已经非常接近真实天气，多付的代价不到 0.05 比特。'
      : kl > 1.5 ? `每天平均多挨 ${kl.toFixed(2)} 比特的惊吓。最冤的是“${NAMES[worst]}”：它其实有 ${p1(p[worst])} 的机会，你却只给了 ${p1(q[worst])}。`
        : hq > 2.28 ? '你把赌注摊得几乎一样平，等于说“我不知道”。五种天气时，熵最高就是 log₂5 ≈ 2.32 比特。'
          : hq < .4 ? '你很笃定，所以自己的熵很低。但笃定不等于正确：万一猜错，惊奇值会大得吓人。'
            : `你的预报让人每天多吃惊 ${kl.toFixed(2)} 比特。先把“${NAMES[worst]}”往上抬，它最拖后腿。`
  return <>
    <div className="eg-row"><span>真实天气</span>{TARGETS.map(([n], i) => <button key={n} className="lab-btn" aria-pressed={i === ti} onClick={() => setTi(i)}>{n}</button>)}</div>
    <div className="eg-bars">{NAMES.map((n, i) => <div className="eg-col" key={n}>
      <div className="eg-track" role="slider" tabIndex={0} aria-label={`你预报${n}的概率`} aria-orientation="vertical" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(q[i] * 100)} aria-valuetext={p1(q[i])}
        onPointerDown={e => { e.currentTarget.setPointerCapture(e.pointerId); at(i, e) }} onPointerMove={e => e.currentTarget.hasPointerCapture(e.pointerId) && at(i, e)}
        onKeyDown={e => { const d = ({ ArrowUp: .02, ArrowRight: .02, ArrowDown: -.02, ArrowLeft: -.02 } as Record<string, number>)[e.key]; if (d) { e.preventDefault(); set(i, q[i] + d) } }}>
        <div className="eg-fill" style={{ height: q[i] * 100 + '%' }} /><div className="eg-goal" style={{ height: p[i] * 100 + '%' }} /></div>
      <strong>{n}</strong>{p1(q[i])}<br />惊奇 {(-lg(q[i])).toFixed(1)}</div>)}</div>
    <div className="eg-sum">交叉熵 {ce.toFixed(3)} 比特 = 真实分布的熵 {hp.toFixed(3)} + KL 散度 {kl.toFixed(3)}
      <div role="img" aria-label="交叉熵由熵和 KL 两段组成"><i style={{ width: hp / scale * 100 + '%', background: C.yellow }}>{hp / scale > .16 ? '省不掉的' : ''}</i><i style={{ width: kl / scale * 100 + '%', background: C.pink }}>{kl / scale > .16 ? '你多付的' : ''}</i></div>
      你自己这份预报的熵：{hq.toFixed(3)} 比特</div>
    <p className="eg-say">{say}</p>
    <div className="lab-controls"><button className="lab-btn" onClick={() => setQ([.2, .2, .2, .2, .2])}>摊平我的预报</button><button className="lab-btn" onClick={() => setQ([.02, .02, .02, .02, .92])}>赌天上下青蛙</button><button className="lab-btn" onClick={() => { const s = p.map(v => Math.max(.002, v)), t = s.reduce((a, b) => a + b); setQ(s.map(v => v / t)) }}>直接看答案</button></div>
  </>
}

export const ANIMALS = '猫 狗 老虎 大象 蝙蝠 企鹅 鹰 鹦鹉 鲸鱼 三文鱼 金鱼 章鱼 青蛙 蛇 蜜蜂 蜗牛'.split(' ')
export const QS: [string, string][] = [['它下蛋吗', '企鹅 鹰 鹦鹉 三文鱼 金鱼 章鱼 青蛙 蛇 蜜蜂 蜗牛'], ['它是恒温动物吗', '猫 狗 老虎 大象 蝙蝠 企鹅 鹰 鹦鹉 鲸鱼'], ['它会飞吗', '蝙蝠 鹰 鹦鹉 蜜蜂'], ['它一辈子待在水里吗', '鲸鱼 三文鱼 金鱼 章鱼'], ['常有人把它当宠物吗', '猫 狗 鹦鹉 金鱼'], ['它用四条腿走路吗', '猫 狗 老虎 大象 青蛙'], ['它是十二生肖之一吗', '狗 老虎 蛇'], ['它比成年人重吗', '老虎 大象 鲸鱼'], ['它有脊椎骨吗', '猫 狗 老虎 大象 蝙蝠 企鹅 鹰 鹦鹉 鲸鱼 三文鱼 金鱼 青蛙 蛇'], ['它会学人说话吗', '鹦鹉']]
const YES = QS.map(([, s]) => { const set = new Set(s.split(' ')); return ANIMALS.map(a => set.has(a)) })
export const gain = (alive: number[], qi: number) => { const y = alive.filter(a => YES[qi][a]).length / alive.length; return H([y, 1 - y]) }
export function greedy(secret: number) { let alive = ANIMALS.map((_, i) => i), n = 0; while (alive.length > 1) { let b = 0; for (let i = 1; i < QS.length; i++) if (gain(alive, i) > gain(alive, b) + 1e-12) b = i; if (gain(alive, b) === 0) return Infinity; alive = alive.filter(a => YES[b][a] === YES[b][secret]); n++ } return n }

function Zoo() {
  const [secret, setSecret] = useState(12), [asked, setAsked] = useState<number[]>([]), [wrong, setWrong] = useState<number[]>([]), [found, setFound] = useState(false), [peek, setPeek] = useState(true), [last, setLast] = useState('')
  const alive = ANIMALS.map((_, i) => i).filter(i => !wrong.includes(i) && asked.every(q => YES[q][i] === YES[q][secret])), n = asked.length + wrong.length, over = found || alive.length === 1
  const best = useMemo(() => over ? 0 : Math.max(...QS.map((_, i) => asked.includes(i) ? 0 : gain(alive, i))), [asked, wrong, over])
  const ask = (i: number) => { const g = gain(alive, i), left = alive.filter(a => YES[i][a] === YES[i][secret]).length; setAsked([...asked, i]); setLast(`${QS[i][0]}？${YES[i][secret] ? '是' : '不是'}。候选从 ${alive.length} 只剩到 ${left} 只，实得 ${lg(alive.length / left).toFixed(2)} 比特` + (g < .5 ? '。这个问题本来就问得偏，答案多半在意料之中，所以平均赚不到什么。' : g > .94 ? `。这一问接近对半劈开，平均能拿 ${g.toFixed(2)} 比特，很会问。` : `，平均能指望 ${g.toFixed(2)} 比特。`)) }
  const pick = (i: number) => { if (i === secret) setFound(true); else { setWrong([...wrong, i]); setLast(`不是${ANIMALS[i]}。在 ${alive.length} 只里直接点名，平均只值 ${H([1 / alive.length, 1 - 1 / alive.length]).toFixed(2)} 比特。`) } }
  const again = () => { let s = secret; while (s === secret) s = Math.floor(Math.random() * ANIMALS.length); setSecret(s); setAsked([]); setWrong([]); setFound(false); setLast('') }
  const g = greedy(secret), used = n + (found && alive.length > 1 ? 1 : 0)
  const say = over ? `是${ANIMALS[secret]}！你用了 ${used} 步，每次都挑信息量最大的问题要 ${g} 步。` + (used < g ? '你比最优策略还快，这叫运气；多玩几局，平均成绩会替它说话。' : used === g ? '你就是一台人形信息论机器。' : '16 只动物是 4 比特，好问题一次能拿走将近 1 比特。') : last || '我心里想了一只动物，每只的可能性一样大。16 选 1 就是 4 比特的未知。挑一个最能把候选对半分的问题。'
  return <>
    <div className="eg-zoo">{ANIMALS.map((a, i) => <button key={a} disabled={over || !alive.includes(i)} className={over && i === secret ? 'win' : ''} aria-label={`猜${a}`} onClick={() => pick(i)}>{a}</button>)}</div>
    <div className="lab-readout"><span>剩余候选<b>{over ? 1 : alive.length}</b></span><span>剩余未知<b>{lg(over ? 1 : alive.length).toFixed(2)} 比特</b></span><span>已经用了<b>{used} 步</b></span></div>
    <p className="eg-say" aria-live="polite">{say}</p>
    <div className="eg-qs">{QS.map(([t], i) => { const done = asked.includes(i), v = over ? 0 : gain(alive, i); return <button key={t} disabled={done || over} onClick={() => ask(i)}>{t}？<small>{done ? (YES[i][secret] ? '是' : '不是') : peek && !over ? `${v.toFixed(2)} 比特${v > 0 && v >= best - 1e-9 ? '，最值' : ''}` : ''}</small>{peek && !done && !over && <u style={{ width: v * 100 + '%' }} />}</button> })}</div>
    <div className="lab-controls"><button className="lab-btn primary" onClick={again}>换一只动物</button><button className="lab-btn" aria-pressed={peek} onClick={() => setPeek(!peek)}>标出每个问题值多少</button></div>
  </>
}

export default function EntropyGame() {
  const [tab, setTab] = useState(0)
  return <LabFrame title="惊奇计" hint={tab ? '点问题来提问，点动物名直接猜。好问题让你在得到答案之前，最拿不准答案。' : '你是天气预报员。拖动柱子给出你的概率，黄色虚线是真实概率。越想不到的事发生，惊奇越大。'}>
    <div className="eg-row"><button className="lab-btn" aria-pressed={!tab} onClick={() => setTab(0)}>当一天预报员</button><button className="lab-btn" aria-pressed={!!tab} onClick={() => setTab(1)}>猜我想的动物</button></div>
    {tab ? <Zoo /> : <Bars />}
  </LabFrame>
}

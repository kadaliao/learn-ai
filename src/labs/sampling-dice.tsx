// 温度与骰子：logits 是手工编的示意；温度、softmax、top-k / top-p / min-p 截断、重归一与抽样都是真算的。
import { useMemo, useRef, useState } from 'react'
import { C, LabFrame, reducedMotion, Slider, useLoop } from './kit'
import './sampling-dice.css'

// 每个槽位的候选词与 logits；K 是前文带来的加分
const SLOTS: [string, number][][] = [
  [['猫', 4.6], ['外婆', 4.1], ['程序员', 3.8], ['月亮', 3.0], ['外卖员', 2.7], ['冰箱', 1.6], ['恐龙', .9], ['税务局', .1]],
  [['在窗台上', 4.4], ['在厨房里', 4.1], ['在工位上', 3.2], ['在云上', 2.0], ['在地铁里', 2.4], ['在冰箱里', 1.3], ['在月球背面', .5], ['在合同第七条里', -.3]],
  [['睡觉', 4.7], ['煮面', 3.5], ['加班', 3.3], ['数星星', 2.6], ['唱歌', 2.4], ['修电脑', 2.1], ['下蛋', .6], ['竞选总统', 0]],
  [['，很安静', 4.3], ['，没人发现', 3.5], ['，哼着歌', 3.0], ['，一边叹气', 2.7], ['，闻起来很香', 2.0], ['，尾巴冒着火花', .8], ['，并收取服务费', .4], ['，震惊了物理学界', .1]],
]
const K: Record<string, Record<string, number>> = {
  猫: { 在窗台上: 1.6, 睡觉: 1.2, 加班: -1.5, 修电脑: -1 }, 外婆: { 在厨房里: 2, 煮面: 2, '，闻起来很香': 1 }, 程序员: { 在工位上: 2.4, 加班: 2, 修电脑: 2, '，一边叹气': 1 }, 月亮: { 在云上: 3, 在工位上: -2, 睡觉: -.5 },
  外卖员: { 在地铁里: 1.4, 在窗台上: -1.5 }, 冰箱: { 在厨房里: 2, 唱歌: 1, 在冰箱里: -3 }, 恐龙: { 在月球背面: 1.5, 下蛋: 2 }, 税务局: { 在合同第七条里: 3, 加班: 1 },
  在厨房里: { 煮面: 2 }, 在工位上: { 加班: 1.4, 修电脑: 1 }, 在云上: { 数星星: 2 }, 煮面: { '，闻起来很香': 2.4 }, 睡觉: { '，很安静': .8 }, 唱歌: { '，哼着歌': 1, '，很安静': -2 }, 加班: { '，一边叹气': 1.8 },
}
const PC = [C.violet, C.cyan, C.green, C.orange, C.pink, C.yellow, C.haze, C.mist]
const pct = (p: number) => p >= .1 ? Math.round(p * 100) + '%' : p >= .001 ? (p * 100).toFixed(1) + '%' : p > 0 ? '<0.1%' : '0'
type Row = { w: string; l: number; p0: number; pt: number; q: number; why: string }
function dist(sent: string[], T: number, k: number, tp: number, mp: number): Row[] {
  const slot = SLOTS[Math.min(sent.length, SLOTS.length - 1)], l = slot.map(([w, v]) => v + sent.reduce((s, h) => s + (K[h]?.[w] ?? 0), 0))
  const sm = (t: number) => { const m = Math.max(...l), e = l.map(v => Math.exp((v - m) / t)), z = e.reduce((a, b) => a + b); return e.map(v => v / z) }
  const p0 = sm(1), pt = T < .01 ? l.map((v, i) => i === l.indexOf(Math.max(...l)) ? 1 : 0) : sm(T)
  const rows: Row[] = slot.map(([w], i) => ({ w, l: l[i], p0: p0[i], pt: pt[i], q: 0, why: '' })).sort((a, b) => b.l - a.l)
  rows.forEach((r, i) => { if (i >= k) r.why = 'top-k' }) // 顺序与常见推理库一致：温度 → top-k → top-p → min-p，每步后重归一
  const left = (f: (r: Row) => void) => { const a = rows.filter(r => !r.why), z = a.reduce((s, r) => s + r.pt, 0); a.forEach(r => { r.q = r.pt / z }); a.forEach(f) }
  let c = 0; left(r => { if (c >= tp - 1e-9 && c > 0) r.why = 'top-p'; c += r.q })
  let mx = 0; left(r => { mx = Math.max(mx, r.q) }); left(r => { if (r.q < mp * mx) r.why = 'min-p' })
  left(() => {}); rows.forEach(r => { if (r.why) r.q = 0 }); return rows
}
const draw = (rows: Row[], u: number) => { let c = 0; const a = rows.filter(r => r.q > 0); for (const r of a) { c += r.q; if (u < c) return r } return a[a.length - 1] }
const odd = new Set(SLOTS.flatMap(s => s.filter(([, l]) => l < 1.7).map(([w]) => w)))

export default function SamplingDice() {
  const [T, setT] = useState(1), [k, setK] = useState(8), [tp, setTp] = useState(1), [mp, setMp] = useState(0)
  const [sent, setSent] = useState<string[]>([]), [log, setLog] = useState<{ s: string; t: string; odd: number }[]>([]), [u, setU] = useState<number | null>(null), [auto, setAuto] = useState(false)
  const rows = useMemo(() => dist(sent, T, k, tp, mp), [sent, T, k, tp, mp]), done = sent.length >= SLOTS.length
  const wrap = useRef<HTMLDivElement>(null), clock = useRef(0), still = useRef(reducedMotion()).current, [hit, setHit] = useState('')
  const roll = () => {
    if (done) { setSent([]); setU(null); setHit(''); return }
    const x = Math.random(), r = draw(rows, x); setU(x); setHit(r.w); clock.current = still ? .4 : .75
  }
  const commit = () => { // 指针停稳后把词写进句子
    if (!hit) return
    const s = [...sent, hit]; setSent(s); setHit(''); setU(null)
    if (s.length === SLOTS.length) { setLog(l => [{ s: '深夜，' + s.join('') + '。', t: T < .01 ? 'T=0' : `T=${T.toFixed(1)}`, odd: s.filter(w => odd.has(w)).length }, ...l].slice(0, 5)); setAuto(false) } else if (auto) clock.current = -.25
  }
  useLoop(dt => { if (hit) { clock.current -= dt; if (clock.current <= 0) commit() } else if (auto) { clock.current += dt; if (clock.current >= 0) roll() } }, !!hit || auto, wrap)
  const alive = rows.filter(r => r.q > 0), cutN = rows.length - alive.length, top = alive[0], tail = rows.slice(4).reduce((s, r) => s + r.q, 0), mxp = Math.max(...rows.map(r => Math.max(r.q, r.p0)))
  const saved = rows.filter(r => r.why).reduce((s, r) => s + r.pt, 0)
  const say = T < .01 ? `温度为 0，骰子作废，永远选第一名「${top.w}」。多写几句看看，句句都一样。`
    : alive.length === 1 ? `只剩「${top.w}」一个候选，掷不掷都是它。截断太狠，和温度 0 没两样。`
      : cutN && T > 1.2 ? `温度把冷门词抬起来了，截断又把最离谱的 ${cutN} 个挡在门外。它们原本占的 ${pct(saved)} 概率分给了留下的词。想要新鲜又不胡说，常这样搭配。`
        : cutN ? `被划掉的 ${cutN} 个词一共只占 ${pct(saved)}，单看不起眼。可写一篇长文要掷上千次，总会掷中几回，截断就是防这个。`
          : T > 1.5 ? `温度 ${T.toFixed(1)}，柱子被拉平。后一半候选合起来有 ${pct(tail)} 的机会，离奇的词随时会冒出来。连写几句试试。`
            : T < .6 ? `温度 ${T.toFixed(1)}，强者更强，「${top.w}」拿走了 ${pct(top.q)}。稳当，但也容易翻来覆去说同样的话。`
              : `「${top.w}」最有可能，也只有 ${pct(top.q)}。模型给出的是一张概率表，真正拍板的是骰子。`
  let acc = 0
  return <LabFrame title="温度与骰子" hint="模型每次只交出一张“下一个词”的打分表，选哪个由你设的规则和一枚骰子决定。打分是手工编的示意，概率和抽样都是真算的。">
    <p className="sd-sent"><span>深夜，</span>{sent.map((w, i) => <b key={i} className={odd.has(w) ? 'sd-odd' : ''}>{w}</b>)}{done ? '。' : <i>{hit || '？'}</i>}</p>
    <div ref={wrap} className="sd-chart" role="img" aria-label={rows.map(r => `${r.w} ${pct(r.q)}`).join('，')}>
      {rows.map((r, i) => <div key={r.w} className={`${r.why ? 'sd-cut' : ''}${hit === r.w ? ' sd-hit' : ''}`}>
        <span>{r.w}</span><i><u style={{ width: `${r.p0 / mxp * 100}%` }} /><b style={{ width: `${r.q / mxp * 100}%`, background: PC[i] }} /></i><em>{r.why ? `${r.why} 划掉` : pct(r.q)}</em></div>)}
    </div>
    <p className="sd-key"><i /> 虚线框是温度 1、不截断时的原始概率</p>
    <div className="sd-die"><div className="sd-strip">{rows.map((r, i) => <i key={r.w} style={{ width: `${r.q * 100}%`, background: PC[i] }}>{r.q > .13 ? r.w.replace('，', '') : ''}</i>)}{u !== null && <b className={still ? '' : 'sd-fly'} style={{ left: `${u * 100}%` }} />}</div>
      <p>{u === null ? '骰子会在 0 到 1 之间随机落下一点，落在谁的地盘就选谁。' : `掷出 ${u.toFixed(3)}，落在「${hit}」的地盘（${rows.map(r => { const s = acc; acc += r.q; return r.w === hit ? `${s.toFixed(2)} 到 ${acc.toFixed(2)}` : '' }).join('')}）。`}</p></div>
    <p className="sd-say" aria-live="polite">{say}</p>
    <div className="lab-controls">
      <button className="lab-btn primary" disabled={!!hit || auto} onClick={roll}>{done ? '再起一句' : '掷骰子，选下一个词'}</button>
      <button className="lab-btn" disabled={!!hit && !auto} onClick={() => { if (auto) return setAuto(false); if (done) setSent([]); clock.current = -.1; setAuto(true) }}>{auto ? '停下' : '一口气写完'}</button>
      <button className="lab-btn" onClick={() => { setT(1); setK(8); setTp(1); setMp(0) }}>旋钮归位</button>
    </div>
    <div className="lab-controls">
      <Slider label="温度" min={0} max={3} step={.1} value={T} onChange={setT} format={v => v.toFixed(1)} />
      <Slider label="top-k，只留前几名" min={1} max={8} value={k} onChange={setK} format={v => v === 8 ? '全留' : String(v)} />
      <Slider label="top-p，凑够多少就停" min={.1} max={1} step={.05} value={tp} onChange={setTp} format={v => v.toFixed(2)} />
      <Slider label="min-p，低于头名几成就划掉" min={0} max={.5} step={.01} value={mp} onChange={setMp} format={v => v ? v.toFixed(2) : '不用'} />
    </div>
    {log.length > 0 && <ul className="sd-log">{log.map((l, i) => <li key={log.length - i}><code>{l.t}</code><span>{l.s}</span>{l.odd > 1 && <em>离谱词 {l.odd} 个</em>}</li>)}</ul>}
  </LabFrame>
}

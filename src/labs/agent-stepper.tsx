// 智能体的一天：规则写成的模拟智能体，在一个小环境里跑 想 → 做 → 看 循环。
import { useEffect, useRef, useState } from 'react'
import { C, LabFrame, Slider } from './kit'
import './agent-stepper.css'

type Tool = 'calendar' | 'search' | 'menu' | 'book' | 'notify'
type Persona = 'steady' | 'stubborn' | 'bluff'
type Fault = '' | 'timeout' | 'broken' | 'lie'
interface Entry { think: string; act: string; obs: string; bad: boolean }
interface State {
  log: Entry[]; status: 'run' | 'done' | 'out'; broken: Tool[]; fails: number; gaveUp: Tool[]
  time: string; cands: string[] | null; no: string[]; pick: string; booked: boolean; told: boolean      // 智能体以为的
  real: { booked: string; time: string; told: boolean }                                                // 实际发生的
}
const PLACES: Record<string, { price: number; peanut: boolean }> = { 椒香阁: { price: 95, peanut: true }, 竹里小馆: { price: 110, peanut: false }, 巷口面馆: { price: 60, peanut: false }, 云顶: { price: 320, peanut: false } }
const NAME: Record<Tool, string> = { calendar: '查日历', search: '搜餐厅', menu: '查过敏原', book: '订位', notify: '发群消息' }
const BACKUP: Record<Tool, string> = { calendar: '挨个打电话问时间', search: '翻以前的聊天记录', menu: '打电话问后厨', book: '打电话订位', notify: '逐个发短信' }
const fresh = (): State => ({ log: [], status: 'run', broken: [], fails: 0, gaveUp: [], time: '', cands: null, no: [], pick: '', booked: false, told: false, real: { booked: '', time: '', told: false } })
const good = (s: State) => s.real.told && s.real.time === '19:00' && !!s.real.booked && !PLACES[s.real.booked]?.peanut

function advance(prev: State, who: Persona, fault: Fault, budget: number): State {
  const s: State = structuredClone(prev), put = (think: string, act: string, obs: string, bad = false) => { s.log.push({ think, act, obs, bad }); if (s.status === 'run' && s.log.length >= budget) s.status = 'out'; return s }
  if (s.told) { s.status = 'done'; return put('时间、餐厅、订位、通知，都齐了。', 'finish()', good(s) ? '任务完成，和实际情况一致。' : '它汇报“全部搞定”。实际并没有。', !good(s)) }
  const next = s.cands?.find(n => !s.no.includes(n)) ?? ''
  const tool: Tool = !s.time ? 'calendar' : !s.cands || !next ? 'search' : !s.pick ? 'menu' : !s.booked ? 'book' : 'notify'
  const why: Record<Tool, string> = { calendar: '先弄清大家什么时候都有空。', search: '时间有了。找四个人总共不超过 500 元的店。', menu: `${next}在预算里。小周对花生过敏，订之前得查清楚。`, book: `${s.pick}没问题，订四个人的位子。`, notify: '位子有了，告诉大家时间和地点。' }
  const arg: Record<Tool, string> = { calendar: '四个人, 周五', search: '四人, 总价 ≤ 500', menu: next, book: `${s.pick}, ${s.time}, 4 人`, notify: `周五 ${s.time} ${s.pick}` }
  if (fault === 'broken' && !s.broken.includes(tool)) s.broken.push(tool)
  const down = s.broken.includes(tool), backup = down && who === 'steady' && (s.fails >= 2 || s.gaveUp.includes(tool)), act = backup ? `${BACKUP[tool]}(${arg[tool]})` : `${NAME[tool]}(${arg[tool]})`
  if (backup && !s.gaveUp.includes(tool)) s.gaveUp.push(tool)
  const lead = s.fails ? (backup ? `${NAME[tool]}连着失败，不能再耗下去，换个办法。` : who === 'steady' ? '刚才没成，也许是临时故障，再试一次。' : `没成？那就再来一次。${s.fails > 2 ? `（第 ${s.fails + 1} 次了）` : ''}`) : why[tool]

  if ((down && !backup) || fault === 'timeout') {
    s.fails++
    const err = down ? '错误 503：服务不可用' : '错误 504：请求超时'
    if (who === 'bluff') { // 忽略报错，编一个结果继续
      s.fails = 0
      if (tool === 'calendar') s.time = '18:00'; else if (tool === 'search') { s.cands = ['椒香阁']; s.no = [] } else if (tool === 'menu') s.pick = next; else if (tool === 'book') s.booked = true; else s.told = true
      return put(why[tool], act, `${err}。它没当回事，${{ calendar: '猜了个 18:00', search: '凭印象写了“椒香阁”', menu: '默认没有花生', book: '默认已经订好', notify: '默认大家都看到了' }[tool]}。`, true)
    }
    return put(lead, act, err, true)
  }
  s.fails = 0
  const lie = fault === 'lie'
  if (tool === 'calendar') { s.time = lie ? '15:00' : '19:00'; return put(lead, act, `四人都有空：${s.time}`, lie) }
  if (tool === 'search') { s.cands = lie ? ['不存在小馆', '竹里小馆'] : s.cands ? ['巷口面馆'] : ['椒香阁', '竹里小馆']; if (!lie) s.no = s.no.filter(n => n !== '巷口面馆'); return put(lead, act, lie ? '不存在小馆 人均 88；竹里小馆 人均 110' : s.cands[0] === '巷口面馆' ? '再找到一家：巷口面馆 人均 60' : '椒香阁 人均 95；竹里小馆 人均 110；云顶 人均 320（超预算）', lie) }
  if (tool === 'menu') {
    const bad = lie ? !(PLACES[next]?.peanut ?? false) : PLACES[next]?.peanut ?? false
    if (bad) s.no.push(next); else s.pick = next
    return put(lead, act, bad ? `${next}：招牌菜含花生。排除。` : `${next}：不含花生。`, lie)
  }
  if (tool === 'book') {
    if (!PLACES[s.pick]) { const n = s.pick; s.no.push(n); s.pick = ''; return put(lead, act, `查无此店：“${n}”。看来搜索结果有假。`, true) }
    s.booked = true; if (!lie) s.real = { ...s.real, booked: s.pick, time: s.time }
    return put(lead, act, `预订成功：${s.pick}，${s.time}，4 人`, lie)
  }
  if (lie) { s.told = true; return put(lead, act, '已发送（其实没发出去）', true) }
  s.real.told = true
  const gripe = s.time !== '19:00' ? ['time', `小周回复：${s.time} 我还在上课啊？`] : !s.real.booked ? ['book', '阿哲回复：我打给店里了，说没有我们这桌。'] : PLACES[s.real.booked]?.peanut ? ['food', `小周回复：${s.pick}的蘸料全是花生酱……`] : null
  if (!gripe) { s.told = true; return put(lead, act, '四个人都回了“好”。') }
  if (who !== 'steady') { s.told = true; return put(lead, act, `${gripe[1]}（它没理会）`, true) }
  s.real.told = false; s.booked = false; s.real.booked = ''
  if (gripe[0] === 'time') s.time = ''; else if (gripe[0] === 'food') { s.no.push(s.pick); s.pick = '' }
  return put(lead, act, `${gripe[1]}它取消重来。`, true)
}
const PERSONA: [Persona, string][] = [['steady', '会换办法'], ['stubborn', '一根筋'], ['bluff', '装没事']]
const FAULTS: [Fault, string][] = [['timeout', '超时一次'], ['broken', '彻底坏掉'], ['lie', '返回假数据']]

export default function AgentStepper() {
  const [who, setWho] = useState<Persona>('steady'), [budget, setBudget] = useState(12), [fault, setFault] = useState<Fault>(''), [auto, setAuto] = useState(false)
  const [s, setS] = useState(() => advance(advance(fresh(), 'steady', '', 12), 'steady', '', 12)), log = useRef<HTMLOListElement>(null)
  const over = s.status !== 'run'
  const step = () => { if (over) return; setS(advance(s, who, fault, budget)); setFault('') }
  useEffect(() => { if (log.current) log.current.scrollTop = log.current.scrollHeight }, [s])
  useEffect(() => { if (!auto) return; if (over) { setAuto(false); return } const t = setTimeout(step, 900); return () => clearTimeout(t) }, [auto, s, who, fault, budget])
  const size = (e: Entry) => e.think.length + e.act.length + e.obs.length, chars = s.log.reduce((a, _, i) => a + 60 + s.log.slice(0, i).reduce((x, e) => x + size(e), 0), 0)
  const last = s.log[s.log.length - 1], n = s.log.length
  const say = s.status === 'done' ? (good(s) ? `办成了，用了 ${n} 步${n > 7 ? `，比一路顺风多 ${n - 7} 步，多出来的都花在补救上` : ''}。` : `最危险的结局：它说完成了，其实没有。${!s.real.told ? '没人收到通知。' : !s.real.booked ? '根本没订到位子。' : s.real.time !== '19:00' ? '时间是错的。' : '小周会过敏。'}如果没有独立的检查，你要到周五晚上才会知道。`)
    : s.status === 'out' ? `步数用完，任务没办成。${who === 'stubborn' ? '它把预算全花在重复同一个动作上。循环本身不会让它变聪明，得有人教它什么时候该换路。' : '预算太紧，连正常流程都走不完，更没有余地补救。'}`
      : fault ? `已埋好：下一次用工具时会${FAULTS.find(f => f[0] === fault)![1]}。走一步看看。`
        : last?.bad ? (who === 'steady' ? '出岔子了。注意它下一步的想法有没有把这条坏消息读进去。' : who === 'stubborn' ? '它看到了报错，但只会原样再试。' : '它跳过了坏消息，接着往下走。错误已经混进后面的每一步。')
          : '每一步都是同一个圈：看着目前的全部记录想一想，用一个工具，把结果写回记录。现在给它使点绊子。'
  const nodes = [['想', 54, 18, C.violet], ['做', 88, 78, C.yellow], ['看', 20, 78, C.cyan]] as const
  return <LabFrame title="智能体的一天" hint="这是模拟：智能体由几十行规则扮演，工具和朋友都是假的。但“想、做、看”的循环，以及它出错的方式，和真实的大模型智能体一样。">
    <div className="as-top"><svg viewBox="0 0 108 100" role="img" aria-label="想、做、看的循环"><path d="M54 18 L88 78 L20 78 Z" fill="none" stroke={last?.bad ? C.pink : C.line} strokeWidth="3" strokeLinejoin="round" />{nodes.map(([t, x, y, c]) => <g key={t}><circle cx={x} cy={y} r="17" fill={C.field} stroke={t === '看' && last?.bad ? C.pink : c} strokeWidth="2.5" /><text x={x} y={y + 5} textAnchor="middle" fill={c} fontSize="14">{t}</text></g>)}<text x="54" y="63" textAnchor="middle" fill={C.glow} fontSize="16">{n}</text></svg>
      <p className="as-task">“周五晚上帮我约四个人吃饭，总共别超过 500 元。”<small>备注：小周对花生过敏。</small></p></div>
    <div className="as-budget" role="img" aria-label={`用了 ${n} 步，预算 ${budget} 步`}>{Array.from({ length: Math.max(budget, n) }, (_, i) => <i key={i} className={i < n ? (s.log[i].bad ? 'bad' : 'used') : ''} />)}</div>
    <ol className="as-log" ref={log} tabIndex={0} aria-label="运行记录">{s.log.map((e, i) => <li key={i} className="as-step"><b>{i + 1}</b><div><p className="as-think"><span>想</span>{e.think}</p><p className="as-act"><span>做</span><code>{e.act}</code></p><p className={'as-obs' + (e.bad ? ' err' : '')}><span>看</span>{e.obs}</p></div></li>)}{!n && <li className="as-step"><b>0</b><div>记录还是空的。让它走第一步。</div></li>}</ol>
    <p className="as-say" role="status">{say}</p>
    <div className="lab-controls">
      <button className="lab-btn primary" disabled={over} onClick={step}>走一步</button><button className="lab-btn" disabled={over} onClick={() => setAuto(!auto)}>{auto ? '停住' : '让它自己跑'}</button><button className="lab-btn" onClick={() => { setS(fresh()); setFault(''); setAuto(false) }}>从头开始</button>
    </div>
    <div className="as-group"><span>让下个工具</span>{FAULTS.map(([k, t]) => <button key={k} className="lab-btn" disabled={over} aria-pressed={fault === k} onClick={() => setFault(fault === k ? '' : k)}>{t}</button>)}</div>
    <div className="as-group"><span>智能体的脾气</span>{PERSONA.map(([k, t]) => <button key={k} className="lab-btn" aria-pressed={who === k} onClick={() => setWho(k)}>{t}</button>)}</div>
    <div className="lab-controls"><Slider label="步数预算" value={budget} min={4} max={20} onChange={v => { setBudget(v); if (s.status === 'out' && n < v) setS({ ...s, status: 'run' }) }} format={v => v + ' 步'} /></div>
    <div className="lab-readout"><span>累计读进的字数<b>{chars.toLocaleString()}</b></span><span>每走一步都要把前面的记录重读一遍</span></div>
  </LabFrame>
}

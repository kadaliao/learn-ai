import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { ArrowLeft, Download, Upload, X } from 'lucide-react'
import type { LobeId, Question, TopicMeta } from '../lib/types'
import { getChildren, getGraph, getMeta, hasTopic, loadQuestions } from '../lib/data'
import { DAY, isDue, mastery, overall, recall, synapse, today, useStore } from '../lib/store'
import { QuizRunner } from '../quiz/QuizRunner'
import { dyeVars, shuffle } from '../quiz/util'
import { MemoryCurve, PulseRecord, topicOf } from './record'
import './train.css'

interface Props { onClose(): void; onNavigate(id: string): void; onSignal?(ids: string[]): void }
interface Plan { title: string; note: string; seconds?: number; make(): Promise<Question[]>; empty: string }
interface Session { title: string; note: string; seconds?: number; items: Question[]; n: number }

const uniq = <T,>(a: T[]) => [...new Set(a)]
/** 按题目 id 的先后取题，保留给定的顺序 */
async function pickById(ids: string[]): Promise<Question[]> {
  const by = new Map((await loadQuestions(uniq(ids.map(topicOf)))).map(q => [q.id, q]))
  return ids.flatMap(i => by.get(i) ?? [])
}
/** 从许多知识点里各抽一点，避免全挤在同一处 */
function spread(qs: Question[], n: number) {
  const heaps = new Map<string, Question[]>()
  for (const q of shuffle(qs)) heaps.set(q.topic, [...(heaps.get(q.topic) ?? []), q])
  const out: Question[] = [], piles = shuffle([...heaps.values()])
  for (let i = 0; out.length < n && piles.some(p => p.length > i); i++) for (const p of piles) if (p[i] && out.length < n) out.push(p[i])
  return shuffle(out)
}
const span = (ms: number) => (ms < 3_600_000 ? `${Math.max(1, Math.round(ms / 60_000))} 分钟` : ms < DAY ? `${Math.round(ms / 3_600_000)} 小时` : `${Math.round(ms / DAY)} 天`)

export function TrainingHall({ onClose, onNavigate, onSignal }: Props) {
  const [ses, setSes] = useState<Session | null>(null), [busy, setBusy] = useState(''), [warn, setWarn] = useState('')
  const box = useRef<HTMLDivElement>(null), alive = useRef(true), back = useRef(0)
  useEffect(() => { alive.current = true; return () => { alive.current = false } }, [])
  const start = async (p: Plan) => {
    if (busy) return
    setBusy(p.title); setWarn('')
    const items = await p.make().catch(() => [])
    if (!alive.current) return
    setBusy('')
    if (!items.length) return setWarn(p.empty)
    back.current = box.current?.scrollTop ?? 0
    setSes({ title: p.title, note: p.note, seconds: p.seconds, items, n: Date.now() })
    onSignal?.(uniq(items.flatMap(q => q.edge ?? [q.topic])))
  }
  const leave = () => { setSes(null); onSignal?.([]) }
  useEffect(() => { box.current?.scrollTo(0, ses ? 0 : back.current) }, [ses])
  return <section className="th" style={dyeVars('#b18cff')} aria-label="训练场"><div className="th-scroll" ref={box}>
    <div className="th-bar">{ses ? <button className="th-back" onClick={leave}><ArrowLeft size={18} />结束，回训练场</button> : <span />}
      <button className="th-x" onClick={onClose} aria-label="关闭，回到大脑"><X size={21} /></button></div>
    {ses ? <div className="th-session"><h1>{ses.title}</h1><p className="th-note">{ses.note}</p>
      <QuizRunner key={ses.n} items={ses.items} seconds={ses.seconds} onNavigate={onNavigate} footer={<button className="btn ghost" onClick={leave}>换一种练法</button>} /></div>
      : <Home start={start} busy={busy} warn={warn} onNavigate={onNavigate} />}
  </div></section>
}

function Home({ start, busy, warn, onNavigate }: { start(p: Plan): void; busy: string; warn: string; onNavigate(id: string): void }) {
  const traces = useStore(s => s.traces), read = useStore(s => s.read), days = useStore(s => s.days)
  const g = getGraph()
  const d = useMemo(() => {
    const st = { traces, read }, now = Date.now()
    const known = Object.entries(traces).filter(([id]) => hasTopic(topicOf(id)) && getMeta(topicOf(id)).ready)
    const due = known.filter(([, t]) => isDue(t, now)).sort((a, b) => (a[1].good ? recall(a[1], now) : 0) - (b[1].good ? recall(b[1], now) : 0)).map(x => x[0])
    const bad = known.filter(([, t]) => !t.good).sort((a, b) => b[1].last - a[1].last).map(x => x[0])
    const wait = Math.min(...known.filter(([, t]) => !isDue(t, now)).map(([, t]) => t.last + t.s * DAY - now))
    const touched = uniq([...Object.keys(read).filter(hasTopic), ...known.map(([id]) => topicOf(id))])
    const seen = new Set(touched)
    const weak = g.nodes.filter(n => n.ready).flatMap(n => n.prereqs.filter(p => seen.has(p) || seen.has(n.id)).map(p => ({ id: `${p}>${n.id}`, s: synapse(st, p, n.id, now) })))
      .filter(e => e.s < 0.6).sort((a, b) => a.s - b.s).map(e => e.id)
    const near = uniq(touched.flatMap(id => [id, ...getMeta(id).prereqs, ...getChildren(id)])).filter(id => getMeta(id).ready)
    return { known, due, bad, wait, touched, weak, near, sum: overall(st) }
  }, [traces, read, g])
  const ready = g.nodes.filter(n => n.ready), fresh = !d.touched.length, n = days[today()] ?? 0
  const P: Record<'due' | 'bad' | 'weak' | 'flash' | 'roam', Plan> = {
    due: { title: '唤醒复习', note: '最快忘掉的排在最前面。现在想起来一次，下次就能隔更久。', make: () => pickById(d.due.slice(0, 20)), empty: '现在没有需要唤醒的记忆。' },
    bad: { title: '错题', note: '答对一次，它就从这里离开。', make: () => pickById(d.bad.slice(0, 20)), empty: '眼下没有错题。' },
    weak: { title: '薄弱突触', note: '只考知识点之间的联系。每答对一题，大脑里就长出或加固一条突触。', make: () => pickById(d.weak.slice(0, 12)), empty: '还没有可以练的突触。先读一篇讲解，它前后的突触就会出现在这里。' },
    flash: { title: '闪电战', note: '点下选项就算提交。答错会停表，看完解析再继续。', seconds: 60, empty: '题库还没有加载到题目，稍后再试。',
      make: async () => { const pool = shuffle(d.touched.filter(id => getMeta(id).ready)).slice(0, 12), more = shuffle(ready.map(x => x.id)).filter(x => !pool.includes(x))
        return spread((await loadQuestions([...pool, ...more].slice(0, 14))).filter(q => (q.type === 'single' || q.type === 'judge') && !q.edge), 50) } },
    roam: { title: '自由漫游', note: '从你学过的地方出发，在相邻的神经元之间随便走走。', empty: '附近还没有写好的题目。',
      make: async () => spread(await loadQuestions(shuffle(d.near.length ? d.near : ready.map(x => x.id)).slice(0, 10)), 10) },
  }
  const exam = (r: string): Plan => ({ title: `${g.regions[r].name}考核`, note: '题目从整个脑区里抽，每个知识点都有机会出现。', empty: `“${g.regions[r].name}”的题目还没写好，先考别的脑区。`,
    make: async () => spread(await loadQuestions(ready.filter(x => x.region === r).map(x => x.id)), 20) })
  return <div className="th-home">
    <header className="th-head"><h1>训练场</h1><p>{fresh ? '在这里答对的每一题，都会让大脑里的某个细胞亮起来。' : `今天答了 ${n} 题。点亮 ${d.sum.mastered} 枚神经元，接通 ${d.sum.synapses} 条突触。`}</p></header>
    {warn && <p className="th-warn" role="alert">{warn}</p>}
    {fresh ? <Seeds nodes={g.nodes} onNavigate={onNavigate} />
      : <section className="th-due on-field"><div><h2>唤醒复习</h2>
        {d.due.length ? <><p className="num">{d.due.length}</p><p>道题正在变淡{d.bad.length ? `，其中 ${d.bad.length} 道答错过` : ''}。{d.due.length > 20 ? '这一轮先救最危险的 20 道。' : ''}</p></>
          : <p className="calm">记忆都还新鲜。{Number.isFinite(d.wait) ? `下一批大约在 ${span(d.wait)}后变淡。` : '先去答几道题，这里才有东西可以唤醒。'}</p>}
        <button className="btn" disabled={!d.due.length || !!busy} onClick={() => start(P.due)}>{busy === P.due.title ? '正在取题…' : d.due.length ? `唤醒 ${Math.min(20, d.due.length)} 道` : '暂时不用复习'}</button></div>
        <MemoryCurve traces={traces} /></section>}
    <section className="th-modes" aria-label="练法">
      <Mode go={() => start(P.flash)} busy={busy} name={P.flash.title} text="60 秒混合快答" n="60 秒" art={<path d="M2 40H20L25 32 31 6 37 52 42 40H50L54 34 59 14 64 46 68 40H94" />} />
      <Mode go={() => start(P.weak)} busy={busy} name={P.weak.title} text="专练知识点之间的联系" n={d.weak.length ? `${d.weak.length} 条` : '无'} art={<><path d="M2 30H26C34 30 34 14 42 16 50 20 50 40 42 44 34 46 34 30 26 30" /><path d="M94 30H72C62 30 64 16 57 14M72 30C62 30 64 44 57 46" /></>} />
      <Mode go={() => start(P.bad)} busy={busy} name={P.bad.title} text="把断掉的地方接回去" n={d.bad.length ? `${d.bad.length} 道` : '无'} art={<><path d="M2 30H36M60 30H94" /><path className="bad" d="M42 24 54 36M54 24 42 36" /></>} />
      <Mode go={() => start(P.roam)} busy={busy} name={P.roam.title} text="在学过的附近随机抽题" n="10 道" art={<><path d="M6 44 24 18 40 38 58 10 70 32 90 20" />{[[6, 44], [24, 18], [40, 38], [58, 10], [70, 32], [90, 20]].map(([x, y]) => <circle key={x} cx={x} cy={y} r={4} />)}</>} />
    </section>
    <Regions st={{ traces, read }} start={r => start(exam(r))} busy={busy} onNavigate={onNavigate} />
    <section className="th-rec"><h2>十二周脉冲记录</h2><PulseRecord days={days} /></section>
    <Archive count={Object.keys(traces).length} any={!fresh || Object.keys(traces).length > 0} />
  </div>
}

function Mode({ name, text, n, art, go, busy }: { name: string; text: string; n: string; art: ReactNode; go(): void; busy: string }) {
  return <button className={'th-mode' + (n === '无' ? ' none' : '')} onClick={go} disabled={!!busy} aria-busy={busy === name}>
    <svg viewBox="0 0 96 60" aria-hidden="true">{art}</svg><span className="nm">{name}</span><span className="ct">{busy === name ? '取题中' : n}</span><span className="tx">{text}</span></button>
}

function Seeds({ nodes, onNavigate }: { nodes: TopicMeta[]; onNavigate(id: string): void }) {
  // 优先推荐已经写好、前置最少、而且后面能长出最多分支的
  const list = [...nodes].filter(n => n.weight > 1 && n.depth <= 3).sort((a, b) => +b.ready - +a.ready || a.depth - b.depth || b.load - a.load).slice(0, 3)
  const g = getGraph()
  return <section className="th-seeds on-field"><h2>大脑还没有放过电</h2><p>先读一篇，再答它后面的题。这几处几乎不需要基础，又能长出最多分支：</p>
    <ul>{list.map(n => <li key={n.id} style={dyeVars(g.lobes[n.lobe].dye)}><button onClick={() => onNavigate(n.id)}><i /><b>{n.title}</b><span>{n.tagline || g.regions[n.region].name}</span><em>后面连着 {n.load} 个知识点</em></button></li>)}</ul></section>
}

function Regions({ st, start, busy, onNavigate }: { st: Pick<ReturnType<typeof useStore.getState>, 'traces' | 'read'>; start(r: string): void; busy: string; onNavigate(id: string): void }) {
  const g = getGraph(), [tip, setTip] = useState('')
  const lobes = (Object.keys(g.lobes) as LobeId[]).map(l => ({ l, rs: Object.entries(g.regions).filter(([, r]) => r.lobe === l).map(([k, r]) => {
    const ns = g.nodes.filter(n => n.region === k).sort((a, b) => a.depth - b.depth || a.year - b.year).map(n => ({ n, m: mastery(st, n) }))
    return { k, r, ns, avg: ns.reduce((s, x) => s + x.m, 0) / Math.max(1, ns.length), ok: ns.some(x => x.n.ready) }
  }) }))
  return <section className="th-regions"><h2>脑区考核</h2><p className="th-tip" role="status">{tip || '每个圆是一枚神经元，染色越满掌握得越好，点它去读讲解。每次考核 20 题。'}</p>
    <div className="lobes">{lobes.map(({ l, rs }) => <div key={l} className="lobe" style={dyeVars(g.lobes[l].dye)}><h3>{g.lobes[l].name}</h3>
      {rs.map(({ k, r, ns, avg, ok }) => <div className="rg" key={k}><div className="hd"><b>{r.name}</b><span>{Math.round(avg * 100)}%</span>
        <button disabled={!ok || !!busy} onClick={() => start(k)} aria-label={`开始${r.name}考核`}>{ok ? (busy === r.name + '考核' ? '取题中' : '开始考核') : '还没有题'}</button></div>
        <div className="cells" onPointerLeave={() => setTip('')}>{ns.map(({ n, m }) => { const say = `${n.title}，掌握 ${Math.round(m * 100)}%`
          return <button key={n.id} aria-label={say} className={'w' + n.weight + (n.ready ? '' : ' un')} onPointerEnter={() => setTip(say)} onFocus={() => setTip(say)} onBlur={() => setTip('')} onClick={() => onNavigate(n.id)}><i style={{ '--m': m * 100 + '%' } as React.CSSProperties} /></button> })}</div></div>)}</div>)}</div>
  </section>
}

function Archive({ count, any }: { count: number; any: boolean }) {
  const [ask, setAsk] = useState<'reset' | 'import' | null>(null), [msg, setMsg] = useState(''), text = useRef(''), file = useRef<HTMLInputElement>(null)
  const save = () => {
    const a = document.createElement('a'), url = URL.createObjectURL(new Blob([useStore.getState().exportJson()], { type: 'application/json' }))
    a.href = url; a.download = `突触进度-${today()}.json`; a.click(); setTimeout(() => URL.revokeObjectURL(url), 2000); setMsg('进度文件已经交给浏览器下载。')
  }
  const load = () => { setAsk(null); try { useStore.getState().importJson(text.current); setMsg('进度已经恢复。') } catch (e) { setMsg(e instanceof SyntaxError ? '这个文件不是有效的进度文件，现有进度没有改动。' : (e as Error).message + '，现有进度没有改动。') } }
  const pick = async (f?: File) => { if (!f) return; setMsg(''); text.current = await f.text(); if (file.current) file.current.value = ''; if (any) setAsk('import'); else load() }
  return <section className="th-arch"><h2>保管进度</h2><p>进度只存在这台设备的浏览器里。换设备或清理浏览器之前，先导出一份。</p>
    {ask ? <div className="sure" role="alertdialog" aria-label="请确认"><p>{ask === 'reset' ? `要清空 ${count} 道题的记录、已读和全部突触吗？清空以后找不回来。` : `导入会替换掉现有 ${count} 道题的记录，无法撤销。`}</p>
      <button className="btn" autoFocus onClick={() => setAsk(null)}>先不动</button>
      <button className="btn danger" onClick={() => { if (ask === 'reset') { useStore.getState().reset(); setAsk(null); setMsg('已经清空，大脑回到了静息状态。') } else load() }}>{ask === 'reset' ? '清空全部进度' : '替换现有进度'}</button></div>
      : <div className="row"><button className="btn ghost" disabled={!any} onClick={save}><Download size={17} />导出进度</button><button className="btn ghost" onClick={() => file.current?.click()}><Upload size={17} />导入进度</button>
        <button className="clr" disabled={!any} onClick={() => { setMsg(''); setAsk('reset') }}>清空进度</button></div>}
    <input ref={file} type="file" accept="application/json,.json" hidden onChange={e => void pick(e.target.files?.[0])} /><p className="msg" role="status">{msg}</p></section>
}

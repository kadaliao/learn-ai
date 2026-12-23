import { useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type MouseEvent, type ReactNode } from 'react'
import { ArrowDown, ArrowUp, Check, GripVertical, X } from 'lucide-react'
import type { Question } from '../lib/types'
import { getMeta, hasTopic } from '../lib/data'
import { useStore } from '../lib/store'
import { calm, shuffle, topicDye, useWidth } from './util'
import './quiz.css'

interface Ans { pick: number[]; text: string; order: number[]; link: Record<number, number> }
type Of<T extends Question['type']> = Extract<Question, { type: T }>
interface Result { right: number; total: number; wrong: Question[] }

const LEVEL = { 1: '基础', 2: '进阶', 3: '挑战' } as const
const ASK: Record<Question['type'], string> = {
  single: '单选', multi: '多选，选出所有正确的', judge: '判断对错', order: '拖动排序，或选中一行按上下方向键', match: '先点左边，再点右边，连成一条', numeric: '填一个数',
}
const H = ({ html, as: T = 'span', className }: { html: string; as?: 'span' | 'div' | 'p'; className?: string }) => <T className={className} dangerouslySetInnerHTML={{ __html: html }} />

/** 接受全角数字、千分位、分数和各种减号 */
export function parseNumber(s: string): number {
  const t = s.normalize('NFKC').replace(/[−–—]/g, '-').replace(/[,\s]/g, '').replace(/%$/, '')
  const f = /^([+-]?(?:\d+\.?\d*|\.\d+))\/(\d+\.?\d*|\.\d+)$/.exec(t)
  if (f) return +f[2] ? +f[1] / +f[2] : NaN
  return /^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(t) ? +t : NaN
}
function answered(q: Question, a: Ans) {
  if (q.type === 'order') return true
  if (q.type === 'match') return Object.keys(a.link).length === q.pairs.length
  if (q.type === 'numeric') return !Number.isNaN(parseNumber(a.text))
  return a.pick.length > 0
}
function judge(q: Question, a: Ans): boolean {
  switch (q.type) {
    case 'single': return a.pick[0] === q.answer
    case 'judge': return (a.pick[0] === 1) === q.answer
    case 'multi': return a.pick.length === q.answer.length && q.answer.every(i => a.pick.includes(i))
    case 'order': return a.order.every((v, i) => q.items[v] === q.items[i])
    case 'match': return q.pairs.every((_, i) => a.link[i] === i)
    case 'numeric': return Math.abs(parseNumber(a.text) - q.answer) <= q.tolerance + 1e-9 * Math.max(1, Math.abs(q.answer))
  }
}

export interface QuizRunnerProps {
  items: Question[]
  onDone?(r: Result): void
  onNavigate?(id: string): void
  /** 限时模式的总秒数；看错题解析时停表 */
  seconds?: number
  /** 结束页末尾的附加内容，例如“继续突触题” */
  footer?: ReactNode
}
export function QuizRunner(p: QuizRunnerProps) {
  const [round, setRound] = useState(() => ({ n: 0, list: p.items }))
  if (!round.list.length) return <p className="qz-none">这里还没有题目。换一个知识点，或者先读讲解。</p>
  return <Round key={round.n} {...p} items={round.list} seconds={round.n ? undefined : p.seconds}
    onRetry={list => setRound(r => ({ n: r.n + 1, list }))} />
}

function Round({ items, onDone, onNavigate, seconds, footer, onRetry }: QuizRunnerProps & { onRetry(list: Question[]): void }) {
  const [at, setAt] = useState(0)
  const [marks, setMarks] = useState<boolean[]>([])
  const [phase, setPhase] = useState<'ask' | 'told' | 'end'>('ask')
  const [left, setLeft] = useState(seconds ?? 0)
  const root = useRef<HTMLElement>(null), head = useRef<HTMLDivElement>(null)
  const q = items[at]
  const views = useMemo(() => items.map(prepare), [items])
  const [ans, setAns] = useState<Ans>(() => views[0].start)
  const [active, setActive] = useState<number | null>(q.type === 'match' ? 0 : null)
  const wrong = items.filter((_, i) => marks[i] === false)

  const submit = (a = ans) => {
    if (phase !== 'ask' || !answered(q, a)) return
    const ok = judge(q, a)
    setMarks(m => [...m, ok]); setPhase('told')
    useStore.getState().answer(q, ok)
  }
  const next = () => {
    if (at + 1 >= items.length) return setPhase('end')
    const v = views[at + 1]
    setAt(at + 1); setAns(v.start); setActive(items[at + 1].type === 'match' ? 0 : null); setPhase('ask')
  }
  const choose = (i: number) => {
    if (phase !== 'ask') return
    if (q.type === 'multi') return setAns(a => ({ ...a, pick: a.pick.includes(i) ? a.pick.filter(x => x !== i) : [...a.pick, i] }))
    const a = { ...ans, pick: [i] }; setAns(a)
    if (seconds) submit(a)
  }
  const link = (l: number, r: number) => {
    if (phase !== 'ask' || q.type !== 'match') return
    const m = { ...ans.link }
    for (const k in m) if (m[k] === r) delete m[k]
    m[l] = r; setAns({ ...ans, link: m })
    const free = q.pairs.findIndex((_, i) => !(i in m))
    setActive(free < 0 ? null : free)
  }

  // 结束
  useEffect(() => { if (phase === 'end') onDone?.({ right: marks.filter(Boolean).length, total: marks.length, wrong }) }, [phase]) // eslint-disable-line
  // 换题后回到题干，解析出现时露出来
  const first = useRef(true)
  useLayoutEffect(() => {
    if (first.current) { first.current = false; if (q.type !== 'numeric') head.current?.focus({ preventScroll: true }); return }
    const el = root.current!
    if (phase === 'told') {
      // 突触接通时先让人看完递质过去，再滚到解析
      const t = setTimeout(() => el.querySelector('.qz-tell')?.scrollIntoView({ block: 'nearest', behavior: calm() ? 'auto' : 'smooth' }), q.edge && marks[at] && !calm() ? 1100 : 0)
      return () => clearTimeout(t)
    } else { el.scrollIntoView({ block: 'start' }); head.current?.focus({ preventScroll: true }) }
  }, [at, phase])
  // 限时：只在作答时走表
  useEffect(() => {
    if (!seconds || phase !== 'ask') return
    let last = performance.now()
    const t = setInterval(() => { const n = performance.now(), d = (n - last) / 1000; last = n; setLeft(l => Math.max(0, l - d)) }, 100)
    return () => clearInterval(t)
  }, [seconds, phase])
  useEffect(() => { if (seconds && left <= 0) setPhase('end') }, [left, seconds])
  useEffect(() => {
    if (!seconds || phase !== 'told' || !marks[at]) return
    const t = setTimeout(next, 620); return () => clearTimeout(t)
  }, [phase]) // eslint-disable-line

  // 键盘：数字键选择，回车提交 / 下一题
  const key = useRef<(e: KeyboardEvent) => void>(() => {})
  key.current = e => {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey || phase === 'end' || !root.current?.offsetParent) return
    const t = e.target as HTMLElement, inside = root.current.contains(t), typing = t.matches?.('input, textarea, select, [contenteditable]')
    if (typing && !(inside && e.key === 'Enter')) return
    if (e.key === 'Enter') {
      if (e.isComposing || (t.closest?.('button, a, summary') && !t.closest('[data-opt]'))) return
      e.preventDefault(); if (phase === 'ask') submit(); else next()
      return
    }
    const n = +e.key - 1
    if (phase !== 'ask' || !(n >= 0 && n < 9)) return
    const v = views[at].show
    if (q.type === 'judge') { if (n < 2) choose(n === 0 ? 1 : 0) }
    else if (q.type === 'single' || q.type === 'multi') { if (n < v.length) choose(v[n]) }
    else if (q.type === 'match' && n < v.length) { if (active === null) setActive(n); else link(active, v[n]) }
    else return
    if (!inside) head.current?.focus({ preventScroll: true })
    e.preventDefault()
  }
  useEffect(() => { const f = (e: KeyboardEvent) => key.current(e); addEventListener('keydown', f); return () => removeEventListener('keydown', f) }, [])

  const follow = (e: MouseEvent) => {
    const a = (e.target as HTMLElement).closest<HTMLElement>('a.topic-link')
    if (a) { e.preventDefault(); onNavigate?.(a.dataset.topic!) }
  }
  const told = phase === 'told', ok = marks[at]
  return <section className="qz" ref={root} style={topicDye(q.topic)} onClick={follow} aria-label="答题">
    <div className="qz-top">
      <Chain n={items.length} at={phase === 'end' ? -1 : at} marks={marks} />
      {seconds && phase !== 'end' ? <output className={'qz-clock' + (left < 10 ? ' low' : '')} aria-label={`剩余 ${Math.ceil(left)} 秒`}>{Math.ceil(left)}</output> : null}
    </div>
    <p className="sr" role="status">{phase === 'end' ? '' : told ? (ok ? '答对了' : '答错了') : `第 ${at + 1} 题，共 ${items.length} 题`}</p>
    {phase === 'end' ? <End items={items.slice(0, marks.length)} marks={marks} seconds={seconds} onRetry={onRetry} onNavigate={onNavigate} footer={footer} />
      : <div className="qz-q" key={at}>
        {q.edge && <Cleft edge={q.edge} state={told ? (ok ? 'on' : 'off') : 'idle'} />}
        <div className="qz-ask" ref={head} tabIndex={-1}><H as="div" html={q.q} /></div>
        <p className="qz-kind"><b>{LEVEL[q.level]}</b>{ASK[q.type]}</p>
        {(q.type === 'single' || q.type === 'multi') && <Options q={q} show={views[at].show} pick={ans.pick} told={told} onPick={choose} />}
        {q.type === 'judge' && <Judge q={q} pick={ans.pick} told={told} onPick={choose} />}
        {q.type === 'order' && <Order q={q} order={ans.order} told={told} onOrder={order => setAns({ ...ans, order })} />}
        {q.type === 'match' && <Match q={q} show={views[at].show} link={ans.link} active={active} told={told} onActive={setActive} onLink={link}
          onCut={l => { const m = { ...ans.link }; delete m[l]; setAns({ ...ans, link: m }); setActive(l) }} />}
        {q.type === 'numeric' && <Numeric q={q} text={ans.text} told={told} ok={ok} onText={text => setAns({ ...ans, text })} />}
        {told && !(seconds && ok) ? <div className={'qz-tell ' + (ok ? 'ok' : 'no')}>
          <p className="qz-verdict">{ok ? (q.edge ? '接通了' : '答对了') : q.edge ? '信号没有传过去' : '这次没答对'}</p>
          <H as="div" className="qz-explain" html={q.explain} />
          <div className="qz-acts">
            <button className="btn" onClick={next}>{at + 1 < items.length ? '下一题' : '看结果'}</button>
            {onNavigate && hasTopic(q.topic) && <button className="qz-link" onClick={() => onNavigate(q.topic)}>看“{short(q.topic)}”的讲解</button>}
          </div>
        </div>
          : !told && !(seconds && (q.type === 'single' || q.type === 'judge')) && <div className="qz-acts">
            <button className="btn" disabled={!answered(q, ans)} onClick={() => submit()}>提交</button>
            <span className="qz-keys">{q.type === 'order' ? '' : q.type === 'numeric' ? '回车提交' : '数字键选择，回车提交'}</span>
          </div>}
      </div>}
  </section>
}
const short = (id: string) => (hasTopic(id) ? getMeta(id).title.split('：')[0] : id)

function prepare(q: Question): { show: number[]; start: Ans } {
  const start: Ans = { pick: [], text: '', order: [], link: {} }
  if (q.type === 'single' || q.type === 'multi') return { show: shuffle(q.options.map((_, i) => i)), start }
  if (q.type === 'match') return { show: shuffle(q.pairs.map((_, i) => i)), start }
  if (q.type === 'order') {
    let o = shuffle(q.items.map((_, i) => i))
    if (o.every((v, i) => q.items[v] === q.items[i])) o = [...o.slice(1), o[0]]
    return { show: o, start: { ...start, order: o } }
  }
  return { show: [], start }
}

// ---------- 进度：一串沿轴突排开的神经元 ----------
function Chain({ n, at, marks }: { n: number; at: number; marks: boolean[] }) {
  const [ref, w] = useWidth<HTMLDivElement>()
  const cap = Math.max(6, Math.min(n, Math.floor(w / 26)))
  const from = n <= cap ? 0 : Math.max(0, Math.min(n - cap, (at < 0 ? marks.length : at) - Math.floor(cap * 0.6)))
  const pts = Array.from({ length: Math.min(n, cap) }, (_, k) => {
    const i = from + k, step = Math.min(92, (w - 28) / Math.max(1, Math.min(n, cap) - 1))
    return { i, x: 14 + k * step, y: 22 + Math.sin(i * 1.15 + 0.6) * 7 }
  })
  const right = marks.filter(Boolean).length
  return <div className="qz-chain" ref={ref} role="img" aria-label={`共 ${n} 题，已答 ${marks.length} 题，答对 ${right} 题`}>
    {w > 0 && <svg width={w} height={44}>
      {pts.slice(1).map((b, k) => {
        const a = pts[k], m = (a.x + b.x) / 2
        return <path key={b.i} className={'qz-ax' + (marks[a.i] ? ' lit' : marks[a.i] === false ? ' cut' : '')} d={`M${a.x} ${a.y}C${m} ${a.y} ${m} ${b.y} ${b.x} ${b.y}`} />
      })}
      {pts.map(p => {
        const s = marks[p.i], now = p.i === at
        return <g key={p.i} transform={`translate(${p.x} ${p.y})`} className={'qz-soma ' + (s === undefined ? (now ? 'now' : 'rest') : s ? 'fired' : 'missed')}>
          {s === true && <g className="qz-rays">{[0, 1, 2, 3, 4, 5, 6].map(r => { const t = r * 0.9 + p.i; return <line key={r} x1={Math.cos(t) * 8} y1={Math.sin(t) * 8} x2={Math.cos(t) * (11 + (r % 3))} y2={Math.sin(t) * (11 + (r % 3))} /> })}</g>}
          <circle r={s === undefined ? (now ? 7 : 3.5) : 5.5} />
          {now && s === undefined && <circle className="dot" r={2.6} />}
          {s === false && <path d="M-2.2-2.2 2.2 2.2M2.2-2.2-2.2 2.2" />}
        </g>
      })}
    </svg>}
  </div>
}

// ---------- 突触题：两端隔着间隙，答对时递质穿过去 ----------
function Cleft({ edge, state }: { edge: [string, string]; state: 'idle' | 'on' | 'off' }) {
  const ves = [[264, 30], [280, 44], [262, 56], [284, 28], [286, 62], [246, 44], [270, 72]]
  return <figure className={'qz-cleft ' + state}>
    <figcaption><b>{short(edge[0])}</b><span>{state === 'on' ? '突触长出来了' : state === 'off' ? '还隔着一道间隙' : '答对就能接通'}</span><b>{short(edge[1])}</b></figcaption>
    <svg viewBox="0 0 640 100" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
      <path className="pre" d="M-10 42C80 34 150 50 206 42c26-4 34-28 62-32 26-3 42 16 42 40s-16 43-42 40c-28-4-36-28-62-32C150 50 80 66-10 58Z" />
      <path className="post" d="M650 42c-90 8-168-6-244 0-30 2-36-22-58-31-14-5-24 3-20 14 6 17 6 33 0 50-4 11 6 19 20 14 22-9 28-33 58-31 76 6 154-8 244 0Z" />
      {[[328, 26], [331.5, 38], [332.5, 50], [331.5, 62], [328, 74]].map(([x, y]) => <ellipse key={y} className="rec" cx={x} cy={y} rx={3} ry={4.4} />)}
      {ves.map(([x, y], i) => <circle key={i} className="ves" cx={x} cy={y} r={3.6} style={{ '--i': i } as CSSProperties} />)}
    </svg>
  </figure>
}

// ---------- 各题型 ----------
function Options({ q, show, pick, told, onPick }: { q: Of<'single'> | Of<'multi'>; show: number[]; pick: number[]; told: boolean; onPick(i: number): void }) {
  const multi = q.type === 'multi', good = (i: number) => (q.type === 'multi' ? q.answer.includes(i) : q.answer === i)
  return <ul className={'qz-opts' + (multi ? ' multi' : '')} role={multi ? 'group' : 'radiogroup'} aria-label="选项">
    {show.map((i, k) => {
      const on = pick.includes(i), st = !told ? '' : good(i) ? ' right' : on ? ' wrong' : ' dim'
      return <li key={i}><button data-opt className={'qz-opt' + (on ? ' on' : '') + st} role={multi ? 'checkbox' : 'radio'} aria-checked={on} aria-disabled={told} onClick={() => onPick(i)}>
        <span className="qz-num">{told && good(i) ? <Check size={16} strokeWidth={2.6} /> : told && on ? <X size={16} strokeWidth={2.6} /> : k + 1}</span>
        <H html={q.options[i]} />
        {told && <span className="qz-note">{good(i) ? (on ? '选对了' : multi ? '漏选' : '正确答案') : on ? '你选的' : ''}</span>}
      </button></li>
    })}
  </ul>
}
function Judge({ q, pick, told, onPick }: { q: Of<'judge'>; pick: number[]; told: boolean; onPick(i: number): void }) {
  return <div className="qz-judge" role="radiogroup" aria-label="判断">
    {[1, 0].map(v => {
      const on = pick[0] === v, good = (v === 1) === q.answer
      return <button key={v} data-opt role="radio" aria-checked={on} aria-disabled={told} className={'qz-side' + (on ? ' on' : '') + (!told ? '' : good ? ' right' : on ? ' wrong' : ' dim')} onClick={() => onPick(v)}>
        <b>{v ? '对' : '错'}</b><span>{told ? (good ? '正确答案' : on ? '你选的' : '') : v ? 1 : 2}</span></button>
    })}
  </div>
}
function Order({ q, order, told, onOrder }: { q: Of<'order'>; order: number[]; told: boolean; onOrder(o: number[]): void }) {
  const list = useRef<HTMLOListElement>(null), live = useRef(order); live.current = order
  const [drag, setDrag] = useState<{ item: number; dy: number } | null>(null), [say, setSay] = useState('')
  const stop = useRef<(() => void) | null>(null)
  useEffect(() => () => stop.current?.(), [])
  const move = (from: number, to: number) => {
    if (told || to < 0 || to >= order.length) return
    const o = [...live.current], [x] = o.splice(from, 1); o.splice(to, 0, x); live.current = o; onOrder(o); setSay(`移到第 ${to + 1} 位`)
  }
  const grab = (e: React.PointerEvent, item: number) => {
    const touch = e.pointerType !== 'mouse', t = e.target as HTMLElement
    if (told || e.button || t.closest('button') || (touch && !t.closest('.qz-grip'))) return
    let y0 = e.clientY
    const onMove = (m: PointerEvent) => {
      const rows = list.current!.children, p = live.current.indexOf(item), dy = m.clientY - y0
      const nx = rows[p + 1] as HTMLElement | undefined, pv = rows[p - 1] as HTMLElement | undefined
      if (nx && dy > nx.offsetHeight / 2 + 4) { y0 += nx.offsetHeight + 8; move(p, p + 1) }
      else if (pv && dy < -pv.offsetHeight / 2 - 4) { y0 -= pv.offsetHeight + 8; move(p, p - 1) }
      setDrag({ item, dy: m.clientY - y0 })
    }
    const end = () => { removeEventListener('pointermove', onMove); removeEventListener('pointerup', end); removeEventListener('pointercancel', end); setDrag(null); stop.current = null }
    addEventListener('pointermove', onMove); addEventListener('pointerup', end); addEventListener('pointercancel', end)
    stop.current = end; setDrag({ item, dy: 0 })
  }
  return <><ol className={'qz-order' + (told ? ' told' : '')} ref={list}>
    {order.map((v, i) => {
      const fine = q.items[v] === q.items[i]
      return <li key={v} data-opt tabIndex={told ? -1 : 0} aria-label={`第 ${i + 1} 位：${q.items[v].replace(/<annotation[\s\S]*?<\/annotation>|<[^>]+>/g, '')}`}
        className={(drag?.item === v ? 'drag' : '') + (told ? (fine ? ' right' : ' wrong') : '')} style={drag?.item === v ? { transform: `translateY(${drag.dy}px)` } : undefined}
        onPointerDown={e => grab(e, v)}
        onKeyDown={e => { const d = e.key === 'ArrowUp' ? -1 : e.key === 'ArrowDown' ? 1 : 0; if (d && e.target === e.currentTarget) { e.preventDefault(); move(i, i + d); const el = e.currentTarget; requestAnimationFrame(() => el.focus()) } }}>
        <span className="qz-num">{i + 1}</span><H html={q.items[v]} />
        {told ? <span className="qz-note">{fine ? '' : `应在第 ${v + 1} 位`}</span> : <span className="qz-tools">
          <button aria-label="上移" disabled={!i} onClick={() => move(i, i - 1)}><ArrowUp size={17} /></button>
          <button aria-label="下移" disabled={i === order.length - 1} onClick={() => move(i, i + 1)}><ArrowDown size={17} /></button>
          <span className="qz-grip" aria-hidden="true"><GripVertical size={18} /></span></span>}
      </li>
    })}
  </ol><p className="sr" role="status">{say}</p>
    {told && order.some((v, i) => q.items[v] !== q.items[i]) && <div className="qz-answer"><p>正确顺序</p><ol>{q.items.map((t, i) => <li key={i}><H html={t} /></li>)}</ol></div>}
  </>
}
function Match({ q, show, link, active, told, onActive, onLink, onCut }: { q: Of<'match'>; show: number[]; link: Record<number, number>; active: number | null; told: boolean; onActive(i: number | null): void; onLink(l: number, r: number): void; onCut(l: number): void }) {
  const [box, w] = useWidth<HTMLDivElement>(), [geo, setGeo] = useState<{ l: number[]; r: number[]; x0: number; x1: number; h: number } | null>(null)
  useLayoutEffect(() => {
    const el = box.current; if (!el) return
    const read = () => {
      const b = el.getBoundingClientRect(), mid = (n: Element) => { const r = n.getBoundingClientRect(); return r.top + r.height / 2 - b.top }
      const L = [...el.querySelectorAll('.qz-l')], R = [...el.querySelectorAll('.qz-r')]
      const r: number[] = []; R.forEach((n, k) => { r[show[k]] = mid(n) })
      setGeo({ l: L.map(mid), r, x0: L[0].getBoundingClientRect().right - b.left, x1: R[0].getBoundingClientRect().left - b.left, h: b.height })
    }
    read(); const ro = new ResizeObserver(read); ro.observe(el); document.fonts?.ready.then(() => box.current && read())
    return () => ro.disconnect()
  }, [w, told, show])
  const curve = (l: number, r: number) => { const g = geo!, a = g.x0 + 5, b = g.x1 - 5, m = (b - a) * 0.55; return `M${a} ${g.l[l]}C${a + m} ${g.l[l]} ${b - m} ${g.r[r]} ${b} ${g.r[r]}` }
  const owner = (r: number) => Object.keys(link).find(k => link[+k] === r)
  return <div className="qz-match" ref={box}>
    {geo && <svg width={w} height={geo.h} aria-hidden="true">
      {told && q.pairs.map((_, i) => link[i] !== i && <path key={'m' + i} className="miss" d={curve(i, i)} />)}
      {Object.entries(link).map(([l, r]) => <g key={l + '-' + r} className={told ? (+l === r ? 'right' : 'wrong') : 'on'}>
        <path pathLength={1} d={curve(+l, r)} /><circle cx={geo.x0 + 5} cy={geo.l[+l]} r={4} /><circle className="bouton" cx={geo.x1 - 5} cy={geo.r[r]} r={6} /></g>)}
    </svg>}
    <ul>{q.pairs.map((p, i) => <li key={i}><button data-opt className={'qz-l' + (active === i && !told ? ' act' : '') + (i in link ? ' tied' : '') + (told ? (link[i] === i ? ' right' : ' wrong') : '')} aria-pressed={active === i} aria-disabled={told}
      onClick={() => { if (told) return; if (i in link) onCut(i); else onActive(active === i ? null : i) }}><H html={p[0]} />{i in link && <span className="sr">已连到第 {show.indexOf(link[i]) + 1} 项</span>}</button></li>)}</ul>
    <ul>{show.map((v, k) => { const o = owner(v); return <li key={v}><button data-opt className={'qz-r' + (o !== undefined ? ' tied' : '') + (told ? (o !== undefined && +o === v ? ' right' : ' wrong') : '')} aria-disabled={told}
      onClick={() => { if (told) return; if (active !== null) onLink(active, v); else if (o !== undefined) onCut(+o) }}><small>{k + 1}</small><H html={q.pairs[v][1]} /></button></li> })}</ul>
  </div>
}
function Numeric({ q, text, told, ok, onText }: { q: Of<'numeric'>; text: string; told: boolean; ok?: boolean; onText(s: string): void }) {
  const box = useRef<HTMLInputElement>(null)
  useEffect(() => { if (matchMedia('(hover: hover)').matches) box.current?.focus({ preventScroll: true }) }, [])
  const flip = () => { onText(/^\s*[-−]/.test(text) ? text.replace(/^\s*[-−]/, '') : '-' + text.trim()); box.current?.focus() }
  return <div className={'qz-numeric' + (told ? (ok ? ' right' : ' wrong') : '')}>
    <div className="qz-field"><button type="button" onClick={flip} disabled={told} aria-label="切换正负号">±</button>
      <input ref={box} inputMode="decimal" autoComplete="off" value={text} readOnly={told} placeholder="输入数字" aria-label="你的答案" onChange={e => onText(e.target.value)} />
      {q.unit && <span className="qz-unit">{q.unit}</span>}</div>
    <p>{told ? <>正确答案 <b>{q.answer}{q.unit ? ' ' + q.unit : ''}</b></> : q.tolerance ? `误差在 ${q.tolerance} 以内都算对，可以写分数` : '可以写分数，如 1/3'}</p>
  </div>
}

// ---------- 结束页 ----------
function End({ items, marks, seconds, onRetry, onNavigate, footer }: { items: Question[]; marks: boolean[]; seconds?: number; onRetry(l: Question[]): void; onNavigate?(id: string): void; footer?: ReactNode }) {
  const wrong = items.filter((_, i) => !marks[i]), right = items.length - wrong.length, tied = items.filter((q, i) => q.edge && marks[i]).length
  const rate = items.length ? right / items.length : 0
  const word = !items.length ? '时间到了，还没来得及答题' : !wrong.length ? '全部放电' : rate >= 0.8 ? '通路很稳' : rate >= 0.5 ? '通路有了，还不牢' : '先回去读一遍，再来会容易很多'
  return <div className="qz-end">
    <p className="qz-score"><b>{right}</b><span>/ {items.length}</span></p>
    <h3>{word}</h3>
    <p className="qz-sum">{seconds ? `${seconds} 秒里答了 ${items.length} 题。` : ''}{tied ? `这一轮接通了 ${tied} 条突触。` : ''}{wrong.length ? '答错的题已经记下，过一阵会在“唤醒复习”里再出现。' : items.length ? '记忆会慢慢变淡，快忘的时候再来一次，它会更牢。' : ''}</p>
    <div className="qz-acts">
      {wrong.length > 0 && <button className="btn" onClick={() => onRetry(wrong)}>重做 {wrong.length} 道错题</button>}
      {footer}
    </div>
    {wrong.length > 0 && <ul className="qz-wrong">{wrong.map(q => <li key={q.id} style={topicDye(q.topic)}><H as="div" html={q.q} />
      {onNavigate && hasTopic(q.topic) && <button className="qz-link" onClick={() => onNavigate(q.topic)}>看“{short(q.topic)}”的讲解</button>}</li>)}</ul>}
  </div>
}

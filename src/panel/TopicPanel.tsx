import { memo, useCallback, useEffect, useMemo, useRef, useState, type MouseEvent } from 'react'
import { ArrowUpRight, ChevronDown, X } from 'lucide-react'
import type { Block, Question, Topic, TopicMeta } from '../lib/types'
import { dyeOf, getChildren, getGraph, getMeta, hasTopic, loadTopic } from '../lib/data'
import { mastery, synapse, useStore } from '../lib/store'
import { Lab } from '../labs'
import { QuizRunner } from '../quiz/QuizRunner'
import { calm, dyeVars, topicDye } from '../quiz/util'
import { Axon, type AxonHandle } from './Axon'
import { Specimen } from './Specimen'
import './panel.css'

interface Props { id: string; onClose(): void; onNavigate(id: string): void }
type Load = { id: string; topic?: Topic; err?: string }
type View = 'read' | 'train'
const pct = (n: number) => Math.round(n * 100) + '%'
const Html = ({ html }: { html: string }) => <span dangerouslySetInnerHTML={{ __html: html }} />
const strength = (s: number) => (s < 0.05 ? '还没有突触' : s < 0.3 ? '突触很细' : s < 0.65 ? '突触已接通' : '突触粗壮')

export function TopicPanel({ id, onClose, onNavigate }: Props) {
  if (!hasTopic(id)) return <section className="tp" style={dyeVars('#b18cff')}><div className="tp-lost"><h1>找不到这个知识点</h1><p>链接可能过期了。</p><button className="btn" onClick={onClose}>回到大脑</button></div></section>
  return <Panel key={id} id={id} onClose={onClose} onNavigate={onNavigate} />
}

function Panel({ id, onClose, onNavigate }: Props) {
  const meta = getMeta(id), region = getGraph().regions[meta.region], kids = getChildren(id)
  const [load, setLoad] = useState<Load>({ id }), [view, setView] = useState<View>('read'), [tries, setTries] = useState(0)
  const traces = useStore(s => s.traces), read = useStore(s => s.read), st = { traces, read }
  const m = mastery(st, meta)
  const scroller = useRef<HTMLDivElement>(null), body = useRef<HTMLDivElement>(null), axon = useRef<AxonHandle>(null), place = useRef(0)
  const topic = load.topic
  useEffect(() => {
    if (!meta.ready) return
    let live = true; setLoad({ id })
    loadTopic(id).then(topic => live && setLoad({ id, topic }), () => live && setLoad({ id, err: '这篇讲解没有加载成功，可能是网络断了。' }))
    return () => { live = false }
  }, [id, meta.ready, tries])

  const show = useCallback((v: View) => {
    setView(old => { if (old === 'read' && v !== 'read') place.current = scroller.current?.scrollTop ?? 0; return v })
  }, [])
  useEffect(() => { scroller.current?.scrollTo(0, view === 'read' ? place.current : 0) }, [view])
  const go = useCallback((to: string) => { if (to === id) { place.current = 0; show('read'); scroller.current?.scrollTo(0, 0) } else onNavigate(to) }, [id, onNavigate, show])
  const follow = (e: MouseEvent) => {
    const a = (e.target as HTMLElement).closest<HTMLElement>('.tp-prose a.topic-link, .tp-row a.topic-link, .tp-keys a.topic-link')
    if (a && !e.metaKey && !e.ctrlKey) { e.preventDefault(); go(a.dataset.topic!) }
  }
  const [name, sub] = meta.title.split('：')
  const count = topic ? topic.quiz.length : meta.quizCount
  return <section className="tp" style={dyeVars(dyeOf(id))} aria-label={meta.title} onClick={follow}>
    <div className="tp-scroll" ref={scroller} tabIndex={-1}>
      <Bar meta={meta} topic={topic} view={view} onView={show} onClose={onClose} scroller={scroller} body={body} axon={axon} />
      {view === 'read' ? <>
        <header className="tp-head">
          <Specimen id={id} region={meta.region} />
          <h1 className={name.length > 7 ? 'long' : undefined}>{name}{sub && <span>{sub}</span>}</h1>
          <p className="tp-en"><i>{meta.en}</i>{meta.year}</p>
          <p className="tp-tag">{meta.tagline || '这枚神经元还没有染色。'}</p>
          <dl className="tp-facts"><div><dt>脑区</dt><dd>{region.name}</dd></div>
            {meta.ready && <><div><dt>讲解</dt><dd>{meta.minutes} 分钟</dd></div><div><dt>掌握度</dt><dd>{pct(m)}</dd></div></>}</dl>
        </header>
        <div className="tp-body" ref={body}>
          <Axon handle={axon} mastery={m} ins={meta.prereqs.map(p => synapse(st, p, id))} outs={kids.map(k => synapse(st, id, k))} watch={topic} />
          <section className="tp-in">
            <h2 className="tp-h">传入轴突</h2>
            {meta.prereqs.length ? <><p className="tp-sub">读懂这一篇，要用到这些。</p><ul>{meta.prereqs.map(p => <Row key={p} dir="in" id={p} why={meta.why[p]} s={synapse(st, p, id)} go={go} />)}</ul></>
              : <p className="tp-sub">这是一条根，不需要任何前置知识，直接往下读。</p>}
          </section>
          <div className="tp-start">
            {!meta.ready ? <Growing meta={meta} go={go} />
              : load.err ? <div className="tp-state"><h2>没有取到讲解</h2><p>{load.err}</p><button className="btn" onClick={() => setTries(t => t + 1)}>重新加载</button></div>
              : !topic ? <div className="tp-state wait" role="status"><p>正在取这片标本…</p><i /><i /><i /></div>
              : <><Prose blocks={topic.blocks} />
                <section className="tp-keys" id="tp-keys"><h2 className="tp-h">带走这几句</h2><ol>{topic.takeaways.map((t, i) => <li key={i}><Html html={t} /></li>)}</ol></section>
                <ReadEnd id={id} scroller={scroller} />
                {topic.papers.length > 0 && <section className="tp-papers"><h2 className="tp-h">原始文献</h2><ul>{topic.papers.map((p, i) => <li key={i}><span className="yr">{p.year}</span><div>
                  <cite>{p.url ? <a href={p.url} target="_blank" rel="noreferrer">{p.title}<ArrowUpRight size={15} aria-label="在新标签页打开" /></a> : p.title}</cite><p>{p.authors}</p>{p.note && <p className="nt">{p.note}</p>}</div></li>)}</ul></section>}
                <section className="tp-call"><h2>轮到你放电</h2><p>{count} 道题点亮这枚神经元{topic.synapses.length ? `，${topic.synapses.length} 道突触题把它接到前置知识上` : ''}。答题时留意大脑里的它。</p><button className="btn" onClick={() => show('train')}>开始本节训练</button></section></>}
          </div>
          <section className="tp-out" id="tp-out">
            <h2 className="tp-h">传出轴突</h2>
            {kids.length ? <><p className="tp-sub">学会它以后，信号可以传到这里。</p><ul>{kids.map(k => <Row key={k} dir="out" id={k} why={getMeta(k).why[id]} s={synapse(st, id, k)} go={go} />)}</ul></>
              : <p className="tp-sub">这里是目前的末梢，还没有后续知识点。</p>}
          </section>
        </div>
      </> : <div className="tp-train">
        <h1>{name}</h1>
        {topic ? <Training key={id} topic={topic} meta={meta} go={go} kids={kids} /> : <p className="tp-sub" role="status">{load.err ?? '正在取题目…'}</p>}
      </div>}
    </div>
  </section>
}

function Row({ dir, id, why, s, go }: { dir: 'in' | 'out'; id: string; why?: string; s: number; go(id: string): void }) {
  const m = getMeta(id)
  return <li className="tp-row" {...{ [`data-${dir}`]: '' }} style={topicDye(id)}>
    <button onClick={() => go(id)}>{m.title}</button>
    <span className={'tp-syn' + (s >= 0.05 ? ' live' : '')}>{strength(s)}{s >= 0.05 && ' ' + pct(s)}</span>
    {why ? <p><Html html={why} /></p> : m.tagline ? <p>{m.tagline}</p> : null}
  </li>
}
function Growing({ meta, go }: { meta: TopicMeta; go(id: string): void }) {
  const near = [...meta.prereqs, ...getChildren(meta.id), ...getGraph().nodes.filter(n => n.region === meta.region).map(n => n.id)]
  const ready = [...new Set(near)].filter(x => x !== meta.id && getMeta(x).ready).slice(0, 4)
  return <div className="tp-state"><h2>这篇讲解还在生长</h2><p>它在知识树上的位置已经定好，正文和题目还没写完。{ready.length ? '先去看看附近已经染色的：' : '可以先沿着上下的轴突，看看它连着谁。'}</p>
    {ready.length > 0 && <p className="near">{ready.map(x => <button key={x} onClick={() => go(x)}>{getMeta(x).title}</button>)}</p>}</div>
}
const Prose = memo(({ blocks }: { blocks: Block[] }) => <article className="tp-prose">{blocks.map((b, i) => (b.type === 'html' ? <div key={i} className="md" dangerouslySetInnerHTML={{ __html: b.html }} /> : <Lab key={i} id={b.id} />))}</article>)

/** 滚到正文末尾才算读过；还没滚动过时不算 */
function ReadEnd({ id, scroller }: { id: string; scroller: React.RefObject<HTMLDivElement | null> }) {
  const ref = useRef<HTMLParagraphElement>(null), done = useStore(s => !!s.read[id])
  useEffect(() => {
    if (done || !ref.current) return
    const io = new IntersectionObserver(e => { if (e[0].isIntersecting && scroller.current!.scrollTop > 200) useStore.getState().markRead(id) }, { root: scroller.current })
    io.observe(ref.current); return () => io.disconnect()
  }, [id, done, scroller])
  return <p ref={ref} className="tp-readend" role="status">{done ? '这篇已读，掌握度加了 15%。剩下的要靠答题。' : ''}</p>
}

// ---------- 顶栏：视图切换、髓鞘目录、关闭 ----------
function Bar({ meta, topic, view, onView, onClose, scroller, body, axon }: { meta: TopicMeta; topic?: Topic; view: View; onView(v: View): void; onClose(): void; scroller: React.RefObject<HTMLDivElement | null>; body: React.RefObject<HTMLDivElement | null>; axon: React.RefObject<AxonHandle | null> }) {
  const [open, setOpen] = useState(false), [cur, setCur] = useState(-1), [stuck, setStuck] = useState(false)
  const nav = useRef<HTMLDivElement>(null)
  const toc = useMemo(() => (topic ? [...topic.toc.map(t => ({ ...t, sel: `.md #${t.id}` })), { id: 'k', text: '带走这几句', sel: '#tp-keys' }, { id: 'o', text: '传出轴突', sel: '#tp-out' }] : []), [topic])
  useEffect(() => {
    const el = scroller.current!
    let raf = 0
    const read = () => {
      raf = 0
      const vh = el.clientHeight, top = el.getBoundingClientRect().top, eye = top + vh * 0.5, b = body.current
      setStuck(el.scrollTop > 12)
      if (!b) return
      const bottom = el.scrollTop + vh >= el.scrollHeight - 3
      axon.current?.light(bottom ? 1e9 : eye - b.getBoundingClientRect().top)
      const ys = toc.map(t => b.querySelector(t.sel)?.getBoundingClientRect().top ?? 1e9)
      let now = -1; ys.forEach((y, i) => { if (y <= eye) now = i })
      setCur(bottom ? toc.length - 1 : now)
      nav.current?.querySelectorAll<HTMLElement>('.seg').forEach((s, i) => {
        const a = ys[i], z = ys[i + 1] ?? a + 200
        s.style.setProperty('--f', String(bottom ? 1 : Math.max(0, Math.min(1, (eye - a) / Math.max(1, z - a)))))
      })
    }
    const on = () => { raf ||= requestAnimationFrame(read) }
    read(); el.addEventListener('scroll', on, { passive: true })
    const ro = new ResizeObserver(on); ro.observe(el); if (body.current) ro.observe(body.current)
    return () => { el.removeEventListener('scroll', on); ro.disconnect(); cancelAnimationFrame(raf) }
  }, [toc, view, scroller, body, axon])
  useEffect(() => {
    if (!open) return
    const out = (e: Event) => { if (!nav.current?.contains(e.target as Node)) setOpen(false) }
    const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.stopPropagation(); setOpen(false); nav.current?.querySelector('button')?.focus() } }
    addEventListener('pointerdown', out); addEventListener('keydown', esc, true)
    return () => { removeEventListener('pointerdown', out); removeEventListener('keydown', esc, true) }
  }, [open])
  const jump = (sel: string) => {
    setOpen(false)
    const el = scroller.current!, t = body.current?.querySelector(sel); if (!t) return
    el.scrollTo({ top: el.scrollTop + t.getBoundingClientRect().top - el.getBoundingClientRect().top - 84, behavior: calm() ? 'auto' : 'smooth' })
  }
  return <div className={'tp-bar' + (stuck ? ' stuck' : '')}>
    <div className="tp-views" role="tablist" aria-label="视图">
      <button role="tab" aria-selected={view === 'read'} onClick={() => onView('read')}>讲解</button>
      <button role="tab" aria-selected={view === 'train'} disabled={!meta.ready} onClick={() => onView('train')}>训练</button>
    </div>
    <div className="tp-nav" ref={nav}>
      {view === 'read' && toc.length > 0 && <>
        <button className="tp-now" aria-expanded={open} aria-label={`目录，当前在：${cur < 0 ? '开头' : toc[cur].text}`} onClick={() => setOpen(o => !o)}>
          <span className="lbl"><span>{cur < 0 ? '目录' : toc[cur].text}</span><ChevronDown size={15} /></span>
          <span className="segs">{toc.map((t, i) => <i key={t.id} className={'seg' + (i === cur ? ' cur' : '')} />)}</span>
        </button>
        {open && <ol className="tp-toc">{toc.map((t, i) => <li key={t.id}><button aria-current={i === cur} onClick={() => jump(t.sel)}>{t.text}</button></li>)}</ol>}
      </>}
    </div>
    <button className="tp-x" onClick={onClose} aria-label="关闭，回到大脑"><X size={21} /></button>
  </div>
}

// ---------- 训练视图 ----------
function Training({ topic, meta, go, kids }: { topic: Topic; meta: TopicMeta; go(id: string): void; kids: string[] }) {
  const firm = (q: Question) => !!useStore.getState().traces[q.id]?.good
  const [part, setPart] = useState<'quiz' | 'syn'>('quiz')
  const [run, setRun] = useState<{ n: number; items: Question[] } | null>(null)
  const [done, setDone] = useState<Record<string, string>>({})
  const list = part === 'quiz' ? topic.quiz : topic.synapses
  const rest = useMemo(() => list.filter(q => !firm(q)), [list, run])
  const items = run?.items ?? (rest.length === list.length ? list : null)
  const to = (p: 'quiz' | 'syn') => { setPart(p); setRun(null) }
  const tab = (p: 'quiz' | 'syn', label: string) => <button role="tab" aria-selected={part === p} onClick={() => to(p)}>{label}{done[p] && <small>{done[p]}</small>}</button>
  // 首次进入时把题单定下来，免得答题途中被重新计算
  useEffect(() => { if (!run && items) setRun({ n: 0, items }) }, [run, items])
  const nextUp = kids.filter(k => getMeta(k).ready).slice(0, 3)
  return <>
    <div className="tp-parts" role="tablist" aria-label="训练内容">{tab('quiz', `本节 ${topic.quiz.length} 题`)}{topic.synapses.length > 0 && tab('syn', `突触 ${topic.synapses.length} 题`)}</div>
    {part === 'syn' && <p className="tp-sub">每答对一道，就在左边的大脑里长出一条突触，把{topic.synapses.map(q => q.edge && `“${getMeta(q.edge[0]).title.split('：')[0]}”`).filter(Boolean).join('、')}接到“{meta.title.split('：')[0]}”。</p>}
    {items ? <QuizRunner key={part + (run?.n ?? 0)} items={items} onNavigate={go} onDone={r => setDone(d => ({ ...d, [part]: `${r.right}/${r.total}` }))}
      footer={part === 'quiz' && topic.synapses.length ? <button className="btn ghost" onClick={() => to('syn')}>接着做 {topic.synapses.length} 道突触题</button>
        : nextUp.length ? <div className="tp-next"><p>信号可以往这里传：</p>{nextUp.map(k => <button key={k} className="qz-link" onClick={() => go(k)}>{getMeta(k).title}</button>)}</div> : undefined} />
      : <div className="tp-resume"><p className="big">{rest.length ? <>{list.length - rest.length}<span>/ {list.length} 题已经答对</span></> : '全都答对过了'}</p>
        <div className="qz-acts">{rest.length > 0 && <button className="btn" onClick={() => setRun({ n: Date.now(), items: rest })}>只练剩下的 {rest.length} 题</button>}
          <button className={'btn' + (rest.length ? ' ghost' : '')} onClick={() => setRun({ n: Date.now(), items: list })}>从头做一遍</button></div></div>}
  </>
}

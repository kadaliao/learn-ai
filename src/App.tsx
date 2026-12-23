import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Brain, Clapperboard, Eye, Map as MapIcon, Minus, Pause, Plus, Route, Search, Sprout, Volume2, VolumeX, X, Zap } from 'lucide-react'
import { BrainEngine, type Layout } from './brain/engine'
import { ancestors, getMeta, hasTopic, loadGraph } from './lib/data'
import { bus } from './lib/bus'
import { sound } from './lib/sound'
import { isDue, mastery, overall, synapse, useStore, vitality } from './lib/store'
import { ERAS, ROUTES } from './lib/routes'
import type { Graph, LobeId, TopicMeta } from './lib/types'
const TopicPanel = lazy(() => import('./panel/TopicPanel').then(m => ({ default: m.TopicPanel })))
const TrainingHall = lazy(() => import('./train/TrainingHall').then(m => ({ default: m.TrainingHall })))
import './app.css'

type View = { k: 'field' } | { k: 'topic'; id: string } | { k: 'train' }
const parse = (): View => { const h = location.hash; const m = /^#\/t\/([\w-]+)/.exec(h); return m && hasTopic(m[1]) ? { k: 'topic', id: m[1] } : h === '#/train' ? { k: 'train' } : { k: 'field' } }
const go = (v: View) => { const h = v.k === 'topic' ? `#/t/${v.id}` : v.k === 'train' ? '#/train' : '#/'; if (location.hash !== h) location.hash = h }
const short = (t: string) => t.split('：')[0]
const SEEN = 'learn-ai-seen'

export function App() {
  const [g, setG] = useState<Graph | null>(null), [err, setErr] = useState('')
  useEffect(() => { loadGraph().then(setG, e => setErr(String(e.message ?? e))) }, [])
  if (err) return <div className="boot on-field"><p>{err}。请确认是通过本地服务打开的，再刷新一次。</p></div>
  return g ? <Field g={g} /> : <div className="boot"><p>正在制备标本…</p></div>
}

function Field({ g }: { g: Graph }) {
  const stage = useRef<HTMLDivElement>(null), labels = useRef<HTMLDivElement>(null), eng = useRef<BrainEngine | null>(null)
  const [view, setView] = useState<View>(parse), [layout, setLayout] = useState<Layout>('brain')
  const [hover, setHover] = useState<string | null>(null), [lobe, setLobe] = useState<LobeId | null>(null)
  const [route, setRoute] = useState<string | null>(null), [menu, setMenu] = useState<'routes' | 'search' | null>(null)
  const [preview, setPreview] = useState(false), [noGl, setNoGl] = useState(false)
  const [intro, setIntro] = useState(() => !localStorage.getItem(SEEN) && location.hash.length < 3)
  const [pos, setPos] = useState(intro ? 0 : 1), [playing, setPlaying] = useState(intro)
  const soundOn = useStore(s => s.sound), traces = useStore(s => s.traces), read = useStore(s => s.read)
  const stats = useMemo(() => overall({ traces, read }), [traces, read])
  const due = useMemo(() => Object.values(traces).filter(t => isDue(t)).length, [traces])

  // 出生顺序：自己的年份与全部前置年份取最大，保证先有根后有枝
  const births = useMemo(() => {
    const y = new Map<string, number>()
    const f = (n: TopicMeta): number => { if (!y.has(n.id)) y.set(n.id, Math.max(n.year, ...n.prereqs.map(p => f(getMeta(p))))); return y.get(n.id)! }
    const list = [...g.nodes].sort((a, b) => f(a) - f(b) || a.depth - b.depth)
    return { rank: new Map(list.map((n, i) => [n.id, i])), years: list.map(f) }
  }, [g])

  useEffect(() => {
    let e: BrainEngine
    try { e = new BrainEngine(stage.current!, labels.current!, g, { onHover: setHover, onSelect: id => id ? go({ k: 'topic', id }) : undefined }) }
    catch { setNoGl(true); return }
    eng.current = e; (window as unknown as { __brain: BrainEngine }).__brain = e
    e.setGrown(n => births.rank.get(n.id)! < pos * g.nodes.length, true)
    const off = bus.on(s => {
      const on = useStore.getState().sound
      if (s.type === 'fire') { e.fire(s.id, s.strength); if (on) sound.fire(getMeta(s.id).lobe) }
      if (s.type === 'miss') { e.miss(s.id); if (on) sound.miss() }
      if (s.type === 'transmit') { e.transmit(s.from, s.to, s.strength); if (on) sound.transmit(getMeta(s.from).lobe, getMeta(s.to).lobe) }
      if (s.type === 'focus') e.select(s.id)
    })
    const h = () => setView(parse()); addEventListener('hashchange', h)
    return () => { off(); removeEventListener('hashchange', h); e.dispose(); eng.current = null }
  }, [g])

  useEffect(() => {
    const now = Date.now(), st = { traces, read }
    eng.current?.setState(n => { if (preview) return 0.92; const m = mastery(st, n); return m ? (0.14 + 0.86 * m) * (0.35 + 0.65 * vitality(st, n, now)) : 0 }, (a, b) => preview ? 0.75 : synapse(st, a, b, now))
  }, [traces, read, preview, g])
  useEffect(() => { eng.current?.setLayout(layout) }, [layout])
  useEffect(() => { eng.current?.setGrown(n => births.rank.get(n.id)! < pos * g.nodes.length) }, [pos])
  useEffect(() => { if (playing) return; eng.current?.setPath(route && view.k === 'field' ? [...ancestors(route), route] : null); if (route && view.k === 'field') eng.current?.playPath() }, [route, view.k, playing])
  useEffect(() => { eng.current?.setLobe(view.k === 'field' ? lobe : null) }, [lobe, view.k])
  useEffect(() => {
    const e = eng.current; if (!e) return
    const fit = () => { const w = innerWidth, wide = w > 820; e.setInset(!wide ? 0 : view.k === 'field' ? (intro ? -Math.min(520, w * 0.34) : 0) : view.k === 'topic' ? Math.min(760, w * 0.56) : Math.min(1000, w * 0.74), wide ? 0 : view.k !== 'field' ? innerHeight * 0.8 : intro ? innerHeight * 0.46 : 0) }
    fit(); addEventListener('resize', fit)
    e.select(view.k === 'topic' ? view.id : null)
    if (intro && innerWidth <= 820) e.home('brain', 0.01)
    if (view.k === 'train' || view.k === 'field' && !route && !lobe && !playing) e.home()
    if (view.k !== 'field') { setMenu(null); setPlaying(false); setPos(1); endIntro() }
    return () => removeEventListener('resize', fit)
  }, [view, intro])
  const endIntro = useCallback(() => { setIntro(false); localStorage.setItem(SEEN, '1') }, [])
  // 播放生长
  useEffect(() => {
    if (!playing) return
    let raf = 0, last = performance.now(), p = pos >= 1 ? 0 : pos; const dur = intro ? 15 : 26
    if (pos >= 1) setPos(0)
    const f = (t: number) => { p = Math.min(1, p + Math.min(0.1, (t - last) / 1000) / dur); last = t; setPos(p); if (p >= 1) setPlaying(false); else raf = requestAnimationFrame(f) }
    raf = requestAnimationFrame(f); return () => cancelAnimationFrame(raf)
  }, [playing])
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      const typing = (e.target as HTMLElement).closest?.('input,textarea,select')
      if ((e.metaKey || e.ctrlKey) && e.key === 'k' || (e.key === '/' && !typing)) { e.preventDefault(); setMenu('search') }
      else if (e.key === 'Escape') { if (menu) setMenu(null); else if (view.k !== 'field') go({ k: 'field' }); else if (preview) setPreview(false); else { setRoute(null); setLobe(null) } }
    }
    addEventListener('keydown', k); return () => removeEventListener('keydown', k)
  }, [menu, view, preview])

  const n = g.nodes.length, born = Math.min(n, Math.ceil(pos * n)), year = pos >= 1 ? 2026 : births.years[Math.max(0, born - 1)] ?? births.years[0]
  const era = [...ERAS].reverse().find(e => year >= e[0])![1]
  const open = (id: string) => { setMenu(null); go({ k: 'topic', id }) }
  const field = view.k === 'field', fresh = stats.progress === 0
  const steps = route ? [...ancestors(route), route] : [], next = steps.find(id => mastery({ traces, read }, getMeta(id)) < 0.8)
  const quizTotal = g.nodes.reduce((a, x) => a + x.quizCount + x.prereqs.length, 0)

  return <div className={`app on-field ${field ? 'at-field' : 'at-' + view.k}`}>
    <div className="stage" ref={stage} aria-hidden="true" /><div className="node-labels" ref={labels} aria-hidden="true" />
    {noGl && <p className="nogl">这个浏览器没有开启 WebGL，看不到大脑。讲解和题库照常可用，用搜索打开任意知识点即可。</p>}

    <header className="top">
      <a className="mark" href="#/" onClick={() => { setRoute(null); setLobe(null) }}><h1>突触</h1></a>
      <p className="tally">{fresh ? `${n} 个神经元等着被点亮` : <>点亮 <b>{stats.mastered}</b> / {n} 个神经元，长出 <b>{stats.synapses}</b> / {stats.edges} 条突触</>}</p>
      <nav className="tools" aria-label="工具">
        <button onClick={() => setMenu(menu === 'search' ? null : 'search')}><Search size={18} /><span>搜索</span></button>
        <button onClick={() => { go({ k: 'field' }); setMenu(menu === 'routes' ? null : 'routes') }} aria-expanded={menu === 'routes'}><MapIcon size={18} /><span>路线</span></button>
        <button onClick={() => go({ k: 'train' })}><Zap size={18} /><span>训练场</span>{due > 0 && <i className="due" aria-label={`${due} 题待复习`}>{due > 99 ? '99+' : due}</i>}</button>
        <button onClick={() => useStore.getState().setSound(!soundOn)} aria-pressed={soundOn} aria-label={soundOn ? '关闭声音' : '打开声音'}>{soundOn ? <Volume2 size={18} /> : <VolumeX size={18} />}</button>
      </nav>
    </header>

    {field && !intro && <Legend g={g} lobe={lobe} setLobe={l => { setRoute(null); setLobe(l) }} st={{ traces, read }} />}
    {hover && field && <HoverCard id={hover} eng={eng.current} st={{ traces, read }} />}

    {intro && <section className="intro">
      <p className="intro-title">突触</p>
      <p className="intro-line">把整个人工智能，种进一颗会生长、会放电的大脑。</p>
      {pos >= 1 ? <div className="intro-go">
        <button className="btn" onClick={() => { endIntro(); setMenu('routes') }}>挑一条路线</button>
        <button className="btn ghost" onClick={() => { endIntro(); open('perceptron') }}>从第一个会学习的神经元开始</button>
        <button className="intro-free" onClick={endIntro}>自己逛逛</button>
      </div> : <button className="intro-free" onClick={() => { setPlaying(false); setPos(1) }}>跳过生长过程</button>}
    </section>}

    {field && fresh && !intro && !preview && !route && !menu && <button className="peek" onClick={() => setPreview(true)}><Eye size={16} />看看学成之后的样子</button>}
    {preview && field && <div className="banner"><span>预览：{n} 个神经元全部点亮，{stats.edges} 条突触全部长成</span><button onClick={() => setPreview(false)}>回到我的大脑</button></div>}

    {route && field && menu !== 'routes' && <aside className="route-now">
      <p className="route-name">{ROUTES.find(r => r.id === route)?.name ?? '通往 ' + short(getMeta(route).title)}</p>
      <p className="route-note">{steps.length} 站，已走完 {steps.filter(id => mastery({ traces, read }, getMeta(id)) >= 0.8).length} 站</p>
      <ol>{steps.map(id => { const m = mastery({ traces, read }, getMeta(id)); return <li key={id} style={{ '--dye': g.lobes[getMeta(id).lobe].dye, '--m': m } as React.CSSProperties} className={id === next ? 'next' : m >= 0.8 ? 'done' : ''}>
        <button onClick={() => open(id)} onMouseEnter={() => eng.current?.fire(id, 0.8)}><i />{short(getMeta(id).title)}</button></li> })}</ol>
      <div className="route-act">{next && <button className="btn" onClick={() => open(next)}>去下一站</button>}<button className="btn ghost" onClick={() => eng.current?.playPath()}>再看一遍信号</button><button className="x" aria-label="收起路线" onClick={() => { setRoute(null); eng.current?.home() }}><X size={18} /></button></div>
    </aside>}

    {menu === 'routes' && <RouteMenu onPick={id => { setMenu(null); setLobe(null); setRoute(id) }} onClose={() => setMenu(null)} st={{ traces, read }} />}
    {menu === 'search' && <SearchBox g={g} onPick={open} onClose={() => setMenu(null)} total={quizTotal} />}

    {field && <footer className="bottom">
      <Eeg eng={eng} />
      <p className={`era ${pos < 1 || playing ? 'on' : ''}`} key={era}>{era}</p>
      <div className="dock">
        <div className="seg" role="group" aria-label="布局">
          <button aria-pressed={layout === 'brain'} onClick={() => setLayout('brain')}><Brain size={17} />大脑</button>
          <button aria-pressed={layout === 'tree'} onClick={() => setLayout('tree')}><Sprout size={17} />知识树</button>
        </div>
        <div className="time">
          <button className="play" onClick={() => { if (!playing) { setRoute(null); setLobe(null) } setPlaying(!playing) }} aria-label={playing ? '暂停生长' : '播放生长过程'}>{playing ? <Pause size={17} /> : <Clapperboard size={17} />}<span>{playing ? '暂停' : '看它生长'}</span></button>
          <Rings years={births.years} pos={pos} onChange={p => { setPlaying(false); setRoute(null); setPos(p) }} year={year} />
          <output>{year}</output>
        </div>
        <div className="zoom"><button aria-label="拉近" onClick={() => eng.current?.zoom(0.7)}><Plus size={17} /></button><button aria-label="拉远" onClick={() => eng.current?.zoom(1.42)}><Minus size={17} /></button></div>
      </div>
    </footer>}

    {view.k === 'topic' && <button className="to-here" onClick={() => { setRoute(view.id); go({ k: 'field' }) }}><Route size={16} />点亮通往这里的路</button>}
    {!field && <div className={`sheet ${view.k}`} role="dialog" aria-label={view.k === 'topic' ? getMeta(view.id).title : '训练场'} style={view.k === 'topic' ? { '--dye': g.lobes[getMeta(view.id).lobe].dye } as React.CSSProperties : undefined}>
      <Suspense fallback={null}>{view.k === 'topic' ? <TopicPanel id={view.id} onClose={() => go({ k: 'field' })} onNavigate={open} /> : <TrainingHall onClose={() => go({ k: 'field' })} onNavigate={open} onSignal={(ids: string[]) => ids.forEach((id, i) => setTimeout(() => eng.current?.fire(id, 0.7), i * 60))} />}</Suspense>
    </div>}
  </div>
}

type St = Pick<ReturnType<typeof useStore.getState>, 'traces' | 'read'>
function Legend({ g, lobe, setLobe, st }: { g: Graph; lobe: LobeId | null; setLobe: (l: LobeId | null) => void; st: St }) {
  return <nav className="legend" aria-label="脑叶">{(Object.keys(g.lobes) as LobeId[]).map(id => {
    const ns = g.nodes.filter(n => n.lobe === id), m = ns.reduce((a, n) => a + mastery(st, n), 0) / ns.length
    return <button key={id} aria-pressed={lobe === id} onClick={() => setLobe(lobe === id ? null : id)} style={{ '--dye': g.lobes[id].dye, '--m': m } as React.CSSProperties}>
      <i /><b>{g.lobes[id].name}</b><span>{Object.values(g.regions).filter(r => r.lobe === id).map(r => r.name).join('、')}</span></button>
  })}</nav>
}
function HoverCard({ id, eng, st }: { id: string; eng: BrainEngine | null; st: St }) {
  const ref = useRef<HTMLDivElement>(null), n = getMeta(id), m = mastery(st, n)
  useEffect(() => { let raf = 0; const f = () => { raf = requestAnimationFrame(f); const p = eng?.screenOf(id), el = ref.current; if (!p || !el) return; const right = p.x > innerWidth - 330; el.style.transform = `translate(${right ? p.x - 26 - el.offsetWidth : p.x + 26}px,${Math.min(innerHeight - el.offsetHeight - 110, Math.max(70, p.y - 30))}px)` }; f(); return () => cancelAnimationFrame(raf) }, [id, eng])
  return <div className="hover" ref={ref} style={{ '--dye': eng?.dye(id) } as React.CSSProperties}><b>{n.title}</b><em>{n.en}, {n.year}</em>{n.tagline && <p>{n.tagline}</p>}<small>{n.ready ? `约 ${n.minutes} 分钟，${n.quizCount} 道题${m ? `，掌握 ${Math.round(m * 100)}%` : ''}` : '还在生长中'}</small></div>
}
function RouteMenu({ onPick, onClose, st }: { onPick(id: string): void; onClose(): void; st: St }) {
  return <section className="menu routes" aria-label="学习路线"><header><h2>想走到哪里</h2><button aria-label="关闭" onClick={onClose}><X size={20} /></button></header>
    <ul>{ROUTES.map(r => { const s = [...ancestors(r.id), r.id], d = s.filter(id => mastery(st, getMeta(id)) >= 0.8).length; return <li key={r.id}><button onClick={() => onPick(r.id)} style={{ '--dye': `var(--l-${getMeta(r.id).lobe})` } as React.CSSProperties}><b>{r.name}</b><span>{r.note}</span><small>{d ? `${d} / ${s.length} 站` : `${s.length} 站`}</small></button></li> })}</ul></section>
}
function SearchBox({ g, onPick, onClose, total }: { g: Graph; onPick(id: string): void; onClose(): void; total: number }) {
  const [q, setQ] = useState(''), [i, setI] = useState(0), list = useRef<HTMLUListElement>(null)
  const hits = useMemo(() => {
    const s = q.trim().toLowerCase(); if (!s) return g.nodes.filter(n => n.weight === 3).slice(0, 40)
    return g.nodes.map(n => { const t = n.title.toLowerCase(), e = n.en.toLowerCase(); return [n, t.startsWith(s) || e.startsWith(s) || n.id === s ? 4 : t.includes(s) ? 3 : e.includes(s) || n.id.includes(s) ? 2 : (n.tagline + g.regions[n.region].name).toLowerCase().includes(s) ? 1 : 0] as const }).filter(x => x[1]).sort((a, b) => b[1] - a[1] || b[0].weight - a[0].weight).map(x => x[0])
  }, [q])
  useEffect(() => { list.current?.children[i]?.scrollIntoView({ block: 'nearest' }) }, [i])
  return <div className="veil" onPointerDown={e => { if (e.target === e.currentTarget) onClose() }}><section className="menu search" role="dialog" aria-label="搜索知识点">
    <input autoFocus value={q} placeholder={`在 ${g.nodes.length} 个知识点、${total} 道题里找`} aria-label="搜索" onChange={e => { setQ(e.target.value); setI(0) }} onKeyDown={e => { if (e.nativeEvent.isComposing) return; if (e.key === 'ArrowDown') { e.preventDefault(); setI(Math.min(hits.length - 1, i + 1)) } if (e.key === 'ArrowUp') { e.preventDefault(); setI(Math.max(0, i - 1)) } if (e.key === 'Enter' && hits[i]) onPick(hits[i].id) }} />
    <ul ref={list}>{hits.map((n, k) => <li key={n.id}><button className={k === i ? 'at' : ''} onMouseEnter={() => setI(k)} onClick={() => onPick(n.id)} style={{ '--dye': g.lobes[n.lobe].dye } as React.CSSProperties}><i /><b>{n.title}</b><em>{n.en}</em><span>{g.regions[n.region].name}</span></button></li>)}</ul>
    {!hits.length && <p className="none">没有找到“{q}”。换个更短的词，或试试英文名。</p>}</section></div>
}
/** 时间轴：每个知识点是一道年轮 */
function Rings({ years, pos, onChange, year }: { years: number[]; pos: number; onChange(p: number): void; year: number }) {
  const marks = useMemo(() => [1943, 1956, 1986, 2012, 2017, 2022].map(y => [y, years.findIndex(v => v >= y) / years.length] as const), [years])
  return <div className="rings"><svg viewBox={`0 0 ${years.length} 20`} preserveAspectRatio="none" aria-hidden="true">{years.map((_, i) => <line key={i} x1={i + 0.5} x2={i + 0.5} y1={10 - (3 + ((i * 7) % 5))} y2={10 + (3 + ((i * 7) % 5))} className={i / years.length < pos ? 'in' : ''} />)}</svg>
    <input type="range" min={0} max={1000} value={Math.round(pos * 1000)} onChange={e => onChange(+e.target.value / 1000)} aria-label="时间" aria-valuetext={`${year} 年`} />
    {marks.map(([y, x]) => <small key={y} style={{ left: `${x * 100}%` }}>{y}</small>)}</div>
}
/** 脑电图：直接画引擎里的瞬时活动量 */
function Eeg({ eng }: { eng: React.RefObject<BrainEngine | null> }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const el = ref.current!, c = el.getContext('2d')!, buf = new Float32Array(900); let raf = 0, at = 0, ph = 0
    const f = () => {
      raf = requestAnimationFrame(f); const a = eng.current?.activity ?? 0; ph += 0.35 + a * 0.5
      for (let k = 0; k < 2; k++) { buf[at] = Math.sin(ph + k * 0.4) * (0.05 + a * 0.75) * (0.6 + 0.4 * Math.sin(ph * 0.37)) + (Math.random() - 0.5) * (0.05 + a * 0.35); at = (at + 1) % buf.length }
      const r = Math.min(2, devicePixelRatio), w = el.clientWidth, h = el.clientHeight; if (el.width !== w * r) { el.width = w * r; el.height = h * r }
      c.setTransform(r, 0, 0, r, 0, 0); c.clearRect(0, 0, w, h); c.lineWidth = 1; c.strokeStyle = '#8d82c8'; c.beginPath()
      for (let i = 0; i < buf.length; i++) { const v = buf[(at + i) % buf.length], x = (i / (buf.length - 1)) * w; i ? c.lineTo(x, h / 2 - v * h * 0.45) : c.moveTo(x, h / 2 - v * h * 0.45) } c.stroke()
    }
    f(); return () => cancelAnimationFrame(raf)
  }, [])
  return <canvas className="eeg" ref={ref} aria-hidden="true" />
}

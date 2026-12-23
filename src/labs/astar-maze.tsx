import { useMemo, useRef, useState } from 'react'
import { C, LabFrame, reducedMotion, rng, useCanvas, useLoop } from './kit'
import './astar-maze.css'

const W = 21, H = 13, MUD = 5
const id = (x: number, y: number) => y * W + x, man = (a: number, b: number) => Math.abs(a % W - b % W) + Math.abs(Math.floor(a / W) - Math.floor(b / W))
const nb = (a: number) => { const x = a % W, y = Math.floor(a / W), o: number[] = []; if (x < W - 1) o.push(a + 1); if (y < H - 1) o.push(a + W); if (x > 0) o.push(a - 1); if (y > 0) o.push(a - W); return o }
type Kind = 'bfs' | 'dij' | 'greedy' | 'astar'
export interface Res { order: number[]; path: number[]; cost: number; g: number[] }
/** grid：0 是墙，其余是走进这一格的代价 */
export function search(grid: number[], s: number, t: number, kind: Kind): Res {
  const n = W * H, g = Array<number>(n).fill(Infinity), par = Array<number>(n).fill(-1), closed = new Uint8Array(n), open: { a: number; k: number; h: number; i: number }[] = [], order: number[] = []
  let tick = 0; const push = (a: number) => { const h = man(a, t); open.push({ a, h, i: tick++, k: kind === 'bfs' ? 0 : kind === 'dij' ? g[a] : kind === 'greedy' ? h : g[a] + h }) }
  g[s] = 0; push(s)
  while (open.length) {
    let b = 0; for (let i = 1; i < open.length; i++) { const p = open[i], q = open[b]; if (p.k < q.k || p.k === q.k && (kind === 'astar' && p.h !== q.h ? p.h < q.h : p.i < q.i)) b = i }
    const { a } = open.splice(b, 1)[0]; if (closed[a]) continue
    closed[a] = 1; order.push(a); if (a === t) break
    for (const m of nb(a)) {
      if (!grid[m] || closed[m]) continue
      const ng = g[a] + grid[m]
      if (kind === 'bfs' || kind === 'greedy' ? g[m] === Infinity : ng < g[m]) { g[m] = ng; par[m] = a; push(m) }
    }
  }
  const path: number[] = []; if (closed[t]) for (let a = t; a >= 0; a = par[a]) path.unshift(a)
  return { order, path, cost: closed[t] ? g[t] : Infinity, g }
}
const KINDS: { k: Kind; n: string; c: string }[] = [{ k: 'bfs', n: 'BFS', c: C.violet }, { k: 'dij', n: 'Dijkstra', c: C.cyan }, { k: 'greedy', n: '贪心', c: C.orange }, { k: 'astar', n: 'A*', c: C.green }]
interface Map2 { g: number[]; s: number; t: number }
const blank = () => Array<number>(W * H).fill(1)
export const MAPS: [string, () => Map2][] = [
  ['口袋陷阱', () => { const g = blank(); for (let x = 7; x <= 13; x++) { g[id(x, 2)] = 0; g[id(x, 10)] = 0 } for (let y = 2; y <= 10; y++) g[id(13, y)] = 0; return { g, s: id(3, 6), t: id(18, 6) } }],
  ['一片泥潭', () => { const g = blank(); for (let y = 1; y < H; y++) for (let x = 7; x <= 13; x++) if (Math.hypot((x - 10) * 1.1, (y - 7) * .8) < 4.4) g[id(x, y)] = MUD; return { g, s: id(3, 7), t: id(17, 7) } }],
  ['随机迷宫', () => {
    const r = rng(Math.floor(Math.random() * 1e9)), g = Array<number>(W * H).fill(0), st = [id(1, 1)]; g[st[0]] = 1
    while (st.length) { const a = st.at(-1)!, x = a % W, y = Math.floor(a / W), o = [[2, 0], [-2, 0], [0, 2], [0, -2]].filter(([dx, dy]) => x + dx > 0 && x + dx < W - 1 && y + dy > 0 && y + dy < H - 1 && !g[id(x + dx, y + dy)]); if (!o.length) { st.pop(); continue } const [dx, dy] = o[Math.floor(r() * o.length)]; g[id(x + dx / 2, y + dy / 2)] = 1; g[id(x + dx, y + dy)] = 1; st.push(id(x + dx, y + dy)) }
    for (let i = 0; i < 22; i++) g[id(1 + Math.floor(r() * (W - 2)), 1 + Math.floor(r() * (H - 2)))] = 1 // 多开几个口，路就不止一条
    return { g, s: id(1, 1), t: id(W - 2, H - 2) }
  }],
  ['空地', () => ({ g: blank(), s: id(4, 9), t: id(16, 3) })],
]

export default function AstarMaze() {
  const [map, setMap] = useState<Map2>(() => MAPS[0][1]()), [sel, setSel] = useState(3), [brush, setBrush] = useState(0), [at, setAt] = useState(reducedMotion() ? 9999 : 0), [run, setRun] = useState(!reducedMotion()), [cur, setCur] = useState<number | null>(null)
  const acc = useRef(0), hold = useRef<'s' | 't' | 'draw' | null>(null)
  const all = useMemo(() => KINDS.map(k => search(map.g, map.s, map.t, k.k)), [map])
  const R = all[sel], end = R.order.length + (R.path.length || 1), pos = Math.min(at, end), shown = Math.min(pos, R.order.length), pl = Math.max(0, pos - R.order.length), done = pos >= end
  const replay = (k = sel) => { setSel(k); acc.current = 0; if (reducedMotion()) setAt(9999); else { setAt(0); setRun(true) } }
  const edit = (m: Map2) => { setMap(m); setRun(false); setAt(9999) } // 画墙时直接看结果
  const { ref } = useCanvas(w => Math.round(w * H / W), (c, w) => {
    const s = w / W, X = (a: number) => (a % W) * s, Y = (a: number) => Math.floor(a / W) * s, col = KINDS[sel].c
    c.fillStyle = C.field; c.fillRect(0, 0, w, s * H)
    const rank = new Map(R.order.slice(0, shown).map((a, i) => [a, i])), front = new Set<number>()
    for (const a of rank.keys()) for (const b of nb(a)) if (map.g[b] && !rank.has(b)) front.add(b)
    for (let a = 0; a < W * H; a++) {
      const v = map.g[a], x = X(a), y = Y(a)
      if (!v) { c.fillStyle = '#51458c'; c.beginPath(); c.roundRect(x + .5, y + .5, s - 1, s - 1, [s * .12, s * .34, s * .12, s * .34]); c.fill(); continue }
      if (v > 1) { c.fillStyle = 'rgba(255,157,69,.16)'; c.fillRect(x, y, s, s); c.fillStyle = 'rgba(255,157,69,.55)'; for (const [dx, dy] of [[.28, .3], [.7, .45], [.4, .75]]) { c.beginPath(); c.arc(x + dx * s, y + dy * s, s * .06, 0, 7); c.fill() } }
      else { c.fillStyle = 'rgba(109,99,156,.45)'; c.beginPath(); c.arc(x + s / 2, y + s / 2, 1, 0, 7); c.fill() }
      const i = rank.get(a)
      if (i !== undefined) { c.globalAlpha = .28 + .5 * (i / Math.max(1, R.order.length)) + (shown < R.order.length && shown - i < 8 ? .2 : 0); c.fillStyle = col; c.beginPath(); c.roundRect(x + 1, y + 1, s - 2, s - 2, s * .28); c.fill(); c.globalAlpha = 1 }
      else if (front.has(a) && !done) { c.strokeStyle = col; c.globalAlpha = .6; c.lineWidth = 1; c.beginPath(); c.arc(x + s / 2, y + s / 2, s * .3, 0, 7); c.stroke(); c.globalAlpha = 1 }
    }
    if (pl > 1) { c.strokeStyle = C.yellow; c.lineWidth = Math.max(2.5, s * .2); c.lineJoin = c.lineCap = 'round'; c.shadowColor = C.yellow; c.shadowBlur = 12; c.beginPath(); R.path.slice(0, pl).forEach((a, i) => i ? c.lineTo(X(a) + s / 2, Y(a) + s / 2) : c.moveTo(X(a) + s / 2, Y(a) + s / 2)); c.stroke(); c.shadowBlur = 0 }
    c.textAlign = 'center'; c.textBaseline = 'middle'; c.font = `600 ${Math.max(10, s * .52)}px "Noto Sans SC Variable", sans-serif`
    for (const [a, n, k] of [[map.s, '起', C.glow], [map.t, '终', C.yellow]] as const) { c.fillStyle = k; c.beginPath(); c.arc(X(a) + s / 2, Y(a) + s / 2, s * .48, 0, 7); c.fill(); c.fillStyle = C.field; c.fillText(n, X(a) + s / 2, Y(a) + s / 2 + 1) }
    if (cur !== null) { c.strokeStyle = C.glow; c.lineWidth = 2; c.strokeRect(X(cur) + 1, Y(cur) + 1, s - 2, s - 2) }
  }, [map, sel, pos, cur])
  useLoop(dt => { acc.current += dt * 48; const n = Math.floor(acc.current); if (n) { acc.current -= n; setAt(a => a + n); if (at + n >= end) setRun(false) } }, run, ref)

  const cell = (e: React.PointerEvent) => { const r = ref.current!.getBoundingClientRect(), x = Math.floor((e.clientX - r.left) / r.width * W), y = Math.floor((e.clientY - r.top) / r.height * H); return x < 0 || y < 0 || x >= W || y >= H ? -1 : id(x, y) }
  const paint = (a: number, v = brush) => { if (a < 0 || a === map.s || a === map.t || map.g[a] === v) return; edit({ ...map, g: map.g.map((o, i) => i === a ? v : o) }) }
  const lastCell = useRef(-1)
  const drag = (e: React.PointerEvent) => {
    const a = cell(e); if (!hold.current || a < 0) return
    if (hold.current === 'draw') { // 拖得快时补上中间的格子
      const p = lastCell.current < 0 ? a : lastCell.current, n = Math.max(1, Math.abs(a % W - p % W), Math.abs(Math.floor(a / W) - Math.floor(p / W))), g = [...map.g]
      for (let i = 0; i <= n; i++) { const q = id(Math.round(p % W + (a % W - p % W) * i / n), Math.round(Math.floor(p / W) + (Math.floor(a / W) - Math.floor(p / W)) * i / n)); if (q !== map.s && q !== map.t) g[q] = brush }
      lastCell.current = a; if (g.some((v, i) => v !== map.g[i])) edit({ ...map, g })
    } else if (map.g[a] && a !== map.s && a !== map.t) edit({ ...map, [hold.current]: a })
  }
  const key = (e: React.KeyboardEvent) => {
    const c0 = cur ?? map.s, x = c0 % W, y = Math.floor(c0 / W), d = ({ ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] } as Record<string, number[]>)[e.key]
    if (d) { e.preventDefault(); setCur(id(Math.max(0, Math.min(W - 1, x + d[0])), Math.max(0, Math.min(H - 1, y + d[1])))) }
    else if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); paint(c0, map.g[c0] === brush ? 1 : brush) }
  }
  const say = () => {
    if (!R.path.length) return done ? '无路可走。它把能到的格子全翻了一遍才敢下结论：证明“没有路”，往往比找到路更累。' : '它在找一条不存在的路，等它死心。'
    const now = R.order[Math.max(0, shown - 1)]
    if (!done && shown < R.order.length) { const g = R.g[now], h = man(now, map.t); return sel === 3 ? `正在展开的格子：已走 g=${g}，估计还剩 h=${h}，合计 f=${g + h}。A* 总是先挑 f 最小的。` : sel === 2 ? `贪心只看离终点还有多远：h=${h}。已经走了多少冤枉路，它不关心。` : sel === 1 ? `Dijkstra 按已花的代价 g=${g} 一圈圈往外推，不知道终点在哪边。` : 'BFS 按步数一圈圈往外摊，既不看方向，也不看路好不好走。' }
    const best = all[3].cost, a = all[3].order.length, d = all[1].order.length
    if (R.cost > best) return sel === 0 ? `BFS 找到的是格子数最少的路，但一头扎进泥里，代价 ${R.cost}，绕路只要 ${best}。每步代价不同时，它就不可靠了。` : `贪心展开得${R.order.length < a ? '少' : '并不少'}，可它交出的路代价 ${R.cost}，最优是 ${best}。方向感很好，记性很差。`
    if (sel === 3) return a < d * .75 ? `同样是最优路，Dijkstra 翻了 ${d} 格，A* 只翻 ${a} 格。省下的 ${d - a} 格，全靠一句“终点大概在那边”。` : `这张图里 A* 翻了 ${a} 格，只比 Dijkstra 的 ${d} 格省一点：曼哈顿距离被墙骗了，以为直走就到。启发越贴近真实，省得越多。`
    return `找到了代价最低的路 ${R.cost}，一共展开 ${R.order.length} 格。${sel === 2 ? '这回贪心运气好；换张图再看看。' : `换成 A* 只要 ${a} 格。`}`
  }
  const most = Math.max(...all.map(r => r.order.length))
  return <LabFrame title="A* 迷宫" hint="在格子上拖动就能画墙；“起”和“终”也能拖走。四种搜索同时在算，点它们的名字看各自怎么找路。">
    <div className="as-row">{MAPS.map(([n, f]) => <button key={n} className="lab-btn" onClick={() => { setMap(f()); replay() }}>{n}</button>)}</div>
    <canvas ref={ref} className="as-cv" tabIndex={0} role="application" aria-label="迷宫，方向键移动光标，空格涂改格子"
      onPointerDown={e => { const a = cell(e); e.currentTarget.setPointerCapture(e.pointerId); setCur(null); lastCell.current = -1; hold.current = a === map.s ? 's' : a === map.t ? 't' : 'draw'; if (hold.current === 'draw') drag(e) }} onPointerMove={drag} onPointerUp={() => { hold.current = null }} onPointerCancel={() => { hold.current = null }} onKeyDown={key} onBlur={() => setCur(null)} />
    <div className="lab-controls" style={{ gap: 8 }}><span style={{ color: C.haze }}>画笔</span>{([[0, '墙'], [MUD, '泥地（代价 5）'], [1, '擦掉']] as const).map(([v, n]) => <button key={n} className="lab-btn" aria-pressed={brush === v} onClick={() => setBrush(v)}>{n}</button>)}</div>
    <div className="as-race" role="group" aria-label="四种算法展开的格子数与路径代价">{KINDS.map((k, i) => <button key={k.k} aria-pressed={i === sel} style={{ '--c': k.c } as React.CSSProperties} onClick={() => replay(i)}><span>{k.n}</span><u style={{ width: all[i].order.length / most * 100 + '%' }} /><span><b>{all[i].order.length}</b> 格，{all[i].path.length ? <>代价 <b>{all[i].cost}</b></> : '无路'}</span></button>)}</div>
    <p className="as-say">{say()}</p>
    <div className="lab-controls"><input className="as-prog" type="range" aria-label="搜索进度" min={0} max={end} value={pos} onChange={e => { setRun(false); setAt(+e.target.value) }} />
      <button className="lab-btn primary" onClick={() => done ? replay() : setRun(!run)}>{done ? '重放搜索过程' : run ? '暂停' : '继续'}</button><button className="lab-btn" disabled={done} onClick={() => { setRun(false); setAt(pos + 1) }}>展开下一格</button></div>
  </LabFrame>
}

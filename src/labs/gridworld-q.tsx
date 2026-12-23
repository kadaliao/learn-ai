// 老鼠学走迷宫：表格型 Q-learning，全部实时计算。
import { useRef, useState } from 'react'
import { C, LabFrame, Slider, reducedMotion, rng, useCanvas, useLoop } from './kit'
import './gridworld-q.css'

const W = 9, H = 6, N = W * H, STEP = -0.05, CAP = 200
type Cell = '.' | '#' | 'C' | 'c' | 'X'
const REWARD: Record<string, number> = { C: 10, c: 1, X: -10 }
const DIR = [[0, -1], [1, 0], [0, 1], [-1, 0]] as const
const MAPS = {
  maze: ['S..#.....', '.#.#.##.#', '.#...#...', '.####X.#.', '......##.', '.##.#...C'],
  cliff: ['.........', '.........', '.##...##.', '.........', '.........', 'SXXXXXXXC'],
  choice: ['.........', '.###.....', '.#c.S....', '.###.....', '........C', '.........'],
}
const MAP_NAME = { maze: '小迷宫', cliff: '悬崖边', choice: '近的还是大的' }
const TOOLS: [Cell | 'S', string][] = [['#', '砌墙'], ['X', '放捕鼠夹'], ['C', '放奶酪 +10'], ['c', '撒面包屑 +1'], ['.', '擦掉'], ['S', '挪老鼠窝']]

interface World { cells: Cell[]; start: number; q: Float64Array; pos: number; steps: number; ep: number; hist: { len: number; r: number; win: boolean }[]; ret: number; trail: number[]; r: () => number }
function load(name: keyof typeof MAPS): World {
  const s = MAPS[name].join('')
  return { cells: [...s].map(c => (c === 'S' ? '.' : c) as Cell), start: s.indexOf('S'), q: new Float64Array(N * 4), pos: s.indexOf('S'), steps: 0, ep: 0, hist: [], ret: 0, trail: [], r: rng(7) }
}
function move(w: World, s: number, a: number) {
  const x = s % W + DIR[a][0], y = Math.floor(s / W) + DIR[a][1], t = y * W + x
  return x < 0 || y < 0 || x >= W || y >= H || w.cells[t] === '#' ? s : t
}
function argmax(w: World, s: number) {
  let best = -Infinity, n = 0, k = 0
  for (let a = 0; a < 4; a++) { const v = w.q[s * 4 + a]; if (v > best + 1e-12) { best = v; k = a; n = 1 } else if (v > best - 1e-12 && w.r() < 1 / ++n) k = a }
  return k
}
function step(w: World, eps: number, alpha: number, gamma: number) {
  const s = w.pos, a = w.r() < eps ? Math.floor(w.r() * 4) : argmax(w, s), t = move(w, s, a), end = w.cells[t] in REWARD
  const r = STEP + (end ? REWARD[w.cells[t]] : 0)
  const next = end ? 0 : Math.max(w.q[t * 4], w.q[t * 4 + 1], w.q[t * 4 + 2], w.q[t * 4 + 3])
  w.q[s * 4 + a] += alpha * (r + gamma * next - w.q[s * 4 + a])
  w.pos = t; w.steps++; w.ret += r; w.trail.push(s); if (w.trail.length > 14) w.trail.shift()
  if (end || w.steps >= CAP) { w.hist.push({ len: w.steps, r: w.ret, win: w.cells[t] === 'C' }); if (w.hist.length > 400) w.hist.shift(); w.ep++; w.pos = w.start; w.steps = 0; w.ret = 0; w.trail = [] }
}
const episodes = (w: World, n: number, e: number, a: number, g: number) => { const goal = w.ep + n; while (w.ep < goal) step(w, e, a, g) }
/** 不探索，只按最大 Q 走一趟 */
function rollout(w: World) {
  const path = [w.start], seen = new Set(path); let s = w.start
  for (;;) {
    let b = 0; for (let a = 1; a < 4; a++) if (w.q[s * 4 + a] > w.q[s * 4 + b]) b = a
    s = move(w, s, b); path.push(s)
    if (w.cells[s] in REWARD) return { path, end: w.cells[s] as string }
    if (seen.has(s)) return { path, end: 'loop' }
    seen.add(s)
  }
}
function shortest(w: World, kind: Cell) {
  const d = new Map([[w.start, 0]]), queue = [w.start]
  for (const s of queue) for (let a = 0; a < 4; a++) {
    const t = move(w, s, a); if (d.has(t)) continue
    d.set(t, d.get(s)! + 1); if (w.cells[t] === kind) return d.get(t)!
    if (!(w.cells[t] in REWARD)) queue.push(t)
  }
  return Infinity
}
function insight(w: World, eps: number, gamma: number) {
  const recent = w.hist.slice(-50), won = recent.filter(h => h.win).length / (recent.length || 1), best = shortest(w, 'C'), { path, end } = rollout(w), len = path.length - 1
  if (best === Infinity && shortest(w, 'c') === Infinity) return '奶酪被围死了，老鼠怎么学都白搭。擦掉一段墙，或者放一块够得着的奶酪。'
  if (w.ep === 0) return '一片空白：每一格的四个方向都是 0，老鼠只能乱撞。让它跑几局，看颜色从哪里开始冒出来。'
  if (end === 'c' && best < Infinity) return `它吃了 ${len} 步外的面包屑就收工。γ = ${gamma.toFixed(2)} 时，${best} 步外的大奶酪折算到眼前只值 ${(10 * gamma ** (best - 1)).toFixed(2)}。${10 * gamma ** (best - 1) > gamma ** (len - 1) ? `明明是奶酪划算，可它已经习惯了面包屑，很少走远。${eps < .6 ? '把 ε 调到 0.6 以上再跑，逼它多逛逛。' : '再跑几百局，让它多撞见几次奶酪。'}` : '把 γ 调高，让它看得远一点。'}`
  if (end === 'X') return '照现在的经验走，它会一头撞上捕鼠夹。多撞几次，那个方向就会变成粉色。'
  if (end === 'loop') return `奶酪的味道还没传回老鼠窝：颜色从奶酪旁边开始，每次只往回渗一格。继续训练${eps === 0 ? '；不过 ε 是 0，它从不尝试新路，可能永远卡在这里' : ''}。`
  if (len === best) return `学会了，${len} 步，正是最短路。${w.cells.includes('X') && eps > 0 && won < .75 && w.hist.length > 30 ? `可训练时只有 ${Math.round(won * 100)}% 的局吃到奶酪：Q-learning 学的是“从不失手”的最优路，贴着夹子走，而它现在还有 ${Math.round(eps * 100)}% 的时候会手滑。把 ε 调到 0 再跑。` : '现在在它的路上砌一堵墙，看旧经验怎么被慢慢改写。'}`
  return `它能吃到奶酪了，走 ${len} 步；最短只要 ${best} 步。${eps < 0.05 ? 'ε 太小，它满足于现在这条路，懒得再找。' : '再多跑几局，绕路会被磨掉。'}`
}

export default function GridworldQ() {
  const ref = useRef<World>(null)
  if (!ref.current) { ref.current = load('maze'); episodes(ref.current, 22, 0.2, 0.5, 0.95) }
  const w = ref.current
  const [map, setMap] = useState<keyof typeof MAPS>('maze'), [tool, setTool] = useState<Cell | 'S'>('#')
  const [eps, setEps] = useState(0.2), [alpha, setAlpha] = useState(0.5), [gamma, setGamma] = useState(0.95)
  const [run, setRun] = useState(false), [fast, setFast] = useState(false), [cur, setCur] = useState(-1), [, force] = useState(0)
  const acc = useRef(0), ui = useRef(0), down = useRef(false)

  const { ref: cv, repaint } = useCanvas(cw => Math.round(cw * H / W), (c, cw) => {
    const s = cw / W, scale = Math.max(1, ...Array.from(w.q, Math.abs)), roll = rollout(w)
    for (let i = 0; i < N; i++) {
      const x = i % W * s, y = Math.floor(i / W) * s, k = w.cells[i]
      c.save(); c.beginPath(); c.roundRect(x + 1.5, y + 1.5, s - 3, s - 3, [3, s * .2, 3, s * .2]); c.fillStyle = k === '#' ? '#4a3d80' : C.field; c.fill(); c.clip()
      if (k === '.') {
        let b = 0
        for (let a = 0; a < 4; a++) {
          const v = w.q[i * 4 + a]; if (v > w.q[i * 4 + b]) b = a
          const m = Math.min(1, Math.sqrt(Math.abs(v) / scale))
          c.globalAlpha = Math.abs(v) < 1e-9 ? 0 : 0.08 + 0.72 * m; c.fillStyle = v > 0 ? C.green : C.pink
          const cs = [[0, 0], [s, 0], [s, s], [0, s]], p = cs[a], q = cs[(a + 1) % 4]
          c.beginPath(); c.moveTo(x + s / 2, y + s / 2); c.lineTo(x + p[0], y + p[1]); c.lineTo(x + q[0], y + q[1]); c.fill()
        }
        c.globalAlpha = 0.55; c.strokeStyle = C.field; c.lineWidth = 1; c.beginPath(); c.moveTo(x, y); c.lineTo(x + s, y + s); c.moveTo(x + s, y); c.lineTo(x, y + s); c.stroke(); c.globalAlpha = 1
        if (w.q[i * 4 + b] > 0) { // 当前最想走的方向
          const [dx, dy] = DIR[b], mx = x + s / 2 + dx * s * .3, my = y + s / 2 + dy * s * .3
          c.fillStyle = C.field; c.beginPath(); c.moveTo(mx + dx * s * .11, my + dy * s * .11); c.lineTo(mx - dy * s * .1, my + dx * s * .1); c.lineTo(mx + dy * s * .1, my - dx * s * .1); c.fill()
        }
      } else if (k === 'C') {
        c.fillStyle = C.yellow; c.beginPath(); c.moveTo(x + s * .16, y + s * .62); c.lineTo(x + s * .7, y + s * .24); c.lineTo(x + s * .84, y + s * .5); c.lineTo(x + s * .84, y + s * .76); c.lineTo(x + s * .16, y + s * .76); c.fill()
        c.fillStyle = '#c98d1e'; for (const [a, b, r] of [[.38, .64, .06], [.62, .5, .07], [.68, .68, .045]]) { c.beginPath(); c.arc(x + s * a, y + s * b, s * r, 0, 7); c.fill() }
      } else if (k === 'c') { c.fillStyle = C.yellow; for (const [a, b, r] of [[.4, .5, .06], [.56, .42, .045], [.58, .6, .055], [.45, .66, .035]]) { c.beginPath(); c.arc(x + s * a, y + s * b, s * r, 0, 7); c.fill() } }
      else if (k === 'X') { c.strokeStyle = C.pink; c.lineWidth = Math.max(2, s * .06); c.beginPath(); for (let t = 0; t <= 6; t++) c.lineTo(x + s * (.2 + t * .1), y + s * (t % 2 ? .4 : .56)); c.moveTo(x + s * .18, y + s * .72); c.lineTo(x + s * .82, y + s * .72); c.stroke() }
      c.restore()
    }
    const at = (i: number) => [(i % W + .5) * s, (Math.floor(i / W) + .5) * s] as const
    if (w.ep) { c.strokeStyle = C.glow; c.globalAlpha = .75; c.lineWidth = 2; c.setLineDash([2, 6]); c.lineCap = 'round'; c.beginPath(); roll.path.forEach(i => c.lineTo(...at(i))); c.stroke(); c.setLineDash([]); c.globalAlpha = 1 }
    const [hx, hy] = at(w.start); c.strokeStyle = C.cyan; c.lineWidth = 2; c.beginPath(); c.arc(hx, hy, s * .4, 0, 7); c.stroke()
    // 老鼠
    const [mx, my] = at(w.pos), u = s * .2
    c.strokeStyle = '#ffb3c6'; c.lineWidth = Math.max(1.5, u * .16); c.beginPath(); c.moveTo(mx - u, my + u * .3); c.quadraticCurveTo(mx - u * 2, my + u, mx - u * 1.9, my - u * .3); c.stroke()
    c.fillStyle = C.glow; c.beginPath(); c.ellipse(mx, my + u * .1, u * 1.25, u * .85, 0, 0, 7); c.fill()
    c.fillStyle = '#ffb3c6'; c.beginPath(); c.arc(mx + u * .35, my - u * .7, u * .42, 0, 7); c.arc(mx + u * 1.3, my + u * .15, u * .17, 0, 7); c.fill()
    c.fillStyle = C.field; c.beginPath(); c.arc(mx + u * .8, my - u * .12, u * .14, 0, 7); c.fill()
    if (cur >= 0) { c.strokeStyle = C.glow; c.lineWidth = 2; c.strokeRect(cur % W * s + 2, Math.floor(cur / W) * s + 2, s - 4, s - 4) }
  }, [w, cur, map])

  const done = () => { repaint(); force(n => n + 1) }
  useLoop(dt => {
    acc.current += dt * (fast ? 6000 : 9)
    while (acc.current >= 1) { acc.current--; step(w, eps, alpha, gamma) }
    repaint(); if ((ui.current += dt) > .25) { ui.current = 0; force(n => n + 1) }
  }, run, cv)

  const paint = (i: number) => {
    if (i < 0 || i >= N) return
    if (tool === 'S') { if (w.cells[i] !== '.') return; w.start = i } else { if (i === w.start) return; w.cells[i] = tool; for (let a = 0; a < 4; a++) w.q[i * 4 + a] = 0 }
    w.pos = w.start; w.steps = 0; w.ret = 0; w.hist = []; done()
  }
  const hit = (e: React.PointerEvent) => { const b = cv.current!.getBoundingClientRect(), x = Math.floor((e.clientX - b.left) / b.width * W), y = Math.floor((e.clientY - b.top) / b.height * H); return x < 0 || y < 0 || x >= W || y >= H ? -1 : y * W + x }
  const last = w.hist.slice(-50), avg = last.reduce((a, b) => a + b.len, 0) / (last.length || 1)
  return <LabFrame title="老鼠学走迷宫" hint="每格切成四瓣，代表往四个方向走的估值：绿色是盼头，粉色是教训。虚线是它不再乱试时会走的路。选一样工具，直接在格子上涂。">
    <div className="gq-row"><span>地图</span>{(Object.keys(MAPS) as (keyof typeof MAPS)[]).map(k => <button key={k} className="lab-btn" aria-pressed={map === k} onClick={() => { ref.current = load(k); setMap(k); setRun(false) }}>{MAP_NAME[k]}</button>)}</div>
    <div className="gq-stage"><canvas ref={cv} tabIndex={0} role="application" aria-label="迷宫。方向键移动光标，空格使用当前工具"
      onPointerDown={e => { down.current = true; e.currentTarget.setPointerCapture(e.pointerId); setCur(-1); paint(hit(e)) }} onPointerMove={e => { if (down.current) paint(hit(e)) }} onPointerUp={() => { down.current = false }} onPointerCancel={() => { down.current = false }} onBlur={() => setCur(-1)}
      onKeyDown={e => {
        const k = ['ArrowUp', 'ArrowRight', 'ArrowDown', 'ArrowLeft'].indexOf(e.key)
        if (k >= 0) { e.preventDefault(); const p = cur < 0 ? w.start : cur, x = Math.min(W - 1, Math.max(0, p % W + DIR[k][0])), y = Math.min(H - 1, Math.max(0, Math.floor(p / W) + DIR[k][1])); setCur(y * W + x) }
        else if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); paint(cur) }
      }} /></div>
    <div className="gq-row" style={{ margin: '12px 0 0' }}>{TOOLS.map(([k, n]) => <button key={k} className="lab-btn" aria-pressed={tool === k} onClick={() => setTool(k)}>{n}</button>)}</div>
    <p className="gq-say">{insight(w, eps, gamma)}</p>
    <div className="lab-controls">
      <button className="lab-btn primary" onClick={() => { if (!run && reducedMotion()) { episodes(w, 20, eps, alpha, gamma); done() } else setRun(!run) }}>{run ? '停下' : '让它继续跑'}</button>
      <button className="lab-btn" aria-pressed={fast} onClick={() => setFast(!fast)}>快进</button>
      <button className="lab-btn" onClick={() => { episodes(w, 200, eps, alpha, gamma); done() }}>直接跑完 200 局</button>
      <button className="lab-btn" onClick={() => { w.q.fill(0); w.ep = 0; w.hist = []; w.pos = w.start; w.steps = 0; w.ret = 0; done() }}>让它失忆</button>
    </div>
    <div className="lab-controls">
      <Slider label="ε 乱试的概率" value={eps} min={0} max={1} step={.05} onChange={setEps} format={v => v.toFixed(2)} />
      <Slider label="α 学得多快" value={alpha} min={.05} max={1} step={.05} onChange={setAlpha} format={v => v.toFixed(2)} />
      <Slider label="γ 看得多远" value={gamma} min={.3} max={.99} step={.01} onChange={setGamma} format={v => v.toFixed(2)} />
    </div>
    <div className="lab-readout"><span>跑过<b>{w.ep} 局</b></span><span>最近平均<b>{last.length ? avg.toFixed(1) + ' 步' : '还没有'}</b></span><span>吃到奶酪<b>{last.length ? Math.round(last.filter(h => h.win).length / last.length * 100) + '%' : '还没有'}</b></span></div>
  </LabFrame>
}

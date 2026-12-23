import { useMemo, useState } from 'react'
import { C, LabFrame, Slider, useCanvas } from './kit'
import './minimax-ttt.css'

// 棋盘：0 空，1 你，2 机器。分值从“轮到谁走”的角度看（negamax）：越早赢分越高
const LINES = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]]
export const wins = (b: number[]) => LINES.find(([x, y, z]) => b[x] && b[x] === b[y] && b[y] === b[z])
const FLAT = LINES.flat()
const over3 = (b: number[]) => { for (let i = 0; i < 24; i += 3) { const v = b[FLAT[i]]; if (v !== 0 && v === b[FLAT[i + 1]] && v === b[FLAT[i + 2]]) return true } return false }
const free = (b: number[]) => b.flatMap((v, i) => v ? [] : [i])
export function nega(b: number[], who: number, depth: number, left: number, ab: boolean, alpha: number, beta: number, cnt: { n: number }): number {
  cnt.n++
  if (over3(b)) return depth - 20
  let best = -99, any = false
  for (let i = 0; i < 9; i++) if (!b[i]) {
    any = true; if (!left) return 0 // 看不下去了，当作平手
    b[i] = who; const v = -nega(b, 3 - who, depth + 1, left - 1, ab, -beta, -alpha, cnt); b[i] = 0
    if (v > best) best = v; if (ab) { if (v > alpha) alpha = v; if (alpha >= beta) break }
  }
  return any ? best + 0 : 0
}
interface Kid { m: number; n: number; v: number; cut: boolean }
interface Branch extends Kid { kids: Kid[] }
/** 从当前局面想一步。前两层手动展开，留下记录好画树。 */
const cache = new Map<string, ReturnType<typeof expand>>()
export function think(b: number[], who: number, look: number, ab: boolean) {
  const k = [b.join(''), who, look, ab].join(); let r = cache.get(k); if (!r) { r = expand(b, who, look, ab); cache.set(k, r) } return r
}
function expand(b0: number[], who: number, look: number, ab: boolean) {
  const b = [...b0], out: Branch[] = [], total = { n: 1 }; let alpha = -99
  for (const m of free(b)) {
    b[m] = who; const br: Branch = { m, n: 1, v: 0, cut: false, kids: [] }; total.n++
    const fr = free(b)
    if (wins(b)) br.v = 19; else if (!fr.length || look <= 1) br.v = 0
    else {
      let best = -99, a = -99, stop = false; const beta = ab ? -alpha : 99
      for (const r of fr) {
        if (stop) { br.kids.push({ m: r, n: 0, v: 0, cut: true }); continue }
        const c = { n: 0 }; b[r] = 3 - who; const v = -nega(b, who, 2, look - 2, ab, -beta, -a, c); b[r] = 0
        br.n += c.n; total.n += c.n; br.kids.push({ m: r, n: c.n, v: -v, cut: false })
        if (v > best) best = v; if (v > a) a = v; if (ab && a >= beta) stop = true
      }
      br.v = -best
    }
    b[m] = 0; out.push(br); if (br.v > alpha) alpha = br.v
  }
  return { out, n: total.n, best: alpha }
}
const tone = (v: number) => v > 0 ? C.green : v < 0 ? C.pink : C.cyan
const fmt = (n: number) => n.toLocaleString('en-US')
const QUIPS = ['平局。对它来说，这已经是你能拿到的最好成绩。', '又平了。两个完美的棋手，永远只能握手言和。', '平局。1983 年电影《战争游戏》里的电脑也是这样悟道的：唯一的取胜之道，就是不玩。']
const EMPTY = Array<number>(9).fill(0)

export default function MinimaxTtt() {
  const [look, setLook] = useState(9), [ab, setAb] = useState(false), [peek, setPeek] = useState(false), [aiFirst, setAiFirst] = useState(true), [score, setScore] = useState([0, 0, 0])
  const [g, setG] = useState<{ b: number[]; from: number[] }>(() => ({ b: [2, 0, 0, 0, 0, 0, 0, 0, 0], from: EMPTY })) // from：机器上一次思考时面对的局面
  const w = wins(g.b), full = g.b.every(Boolean), over = !!w || full, winner = w ? g.b[w[0]] : 0
  const A = useMemo(() => think(g.from, 2, look, false), [g.from, look]), B = useMemo(() => think(g.from, 2, look, true), [g.from, look]), T = ab ? B : A
  const mine = useMemo(() => peek && !over ? think(g.b, 1, 9, false).out : [], [g, peek, over])
  const reply = (b: number[]) => { const t = think(b, 2, look, false), best = t.out.filter(o => o.v === t.best), m = best[Math.floor(Math.random() * best.length)].m; return b.map((v, i) => i === m ? 2 : v) }
  const start = (ai = aiFirst) => { setAiFirst(ai); setG({ b: ai ? reply(EMPTY) : EMPTY, from: EMPTY }) }
  const play = (i: number) => {
    if (over || g.b[i]) return
    let b = g.b.map((v, k) => k === i ? 1 : v); const from = b; const ended = !!wins(b) || b.every(Boolean); if (!ended) b = reply(b)
    setG({ b, from: ended ? g.from : from })
    const x = wins(b); if (x || b.every(Boolean)) setScore(s => s.map((v, k) => v + (k === (x ? (b[x[0]] === 1 ? 0 : 2) : 1) ? 1 : 0)))
  }
  const tree = useCanvas(w => w < 420 ? 210 : 230, (c, W, Hh) => {
    const root = [W / 2, 18], y1 = Hh * .43, y2 = Hh - 16, n = T.out.length || 1, bw = W / n, taken = g.b.findIndex((v, i) => v === 2 && !g.from[i])
    const curve = (x0: number, ya: number, x1: number, yb: number) => { c.beginPath(); c.moveTo(x0, ya); c.bezierCurveTo(x0, (ya + yb) / 2, x1, (ya + yb) / 2, x1, yb); c.stroke() }
    T.out.forEach((o, i) => {
      const x = (i + .5) * bw, hot = o.m === taken; c.strokeStyle = hot ? C.yellow : tone(o.v); c.lineWidth = hot ? 3 : 1 + Math.log10(o.n + 1) * .35; c.globalAlpha = hot ? 1 : .55; curve(root[0], root[1], x, y1); c.globalAlpha = 1
      o.kids.forEach((k, j) => {
        const kx = x + ((j + .5) / o.kids.length - .5) * bw * .9
        if (k.cut) { c.strokeStyle = C.mist; c.lineWidth = 1; c.globalAlpha = .8; c.setLineDash([2, 4]); curve(x, y1, kx, y2 - 14); c.setLineDash([]); c.beginPath(); c.moveTo(kx - 3, y2 - 10); c.lineTo(kx + 3, y2 - 4); c.moveTo(kx + 3, y2 - 10); c.lineTo(kx - 3, y2 - 4); c.stroke(); c.globalAlpha = 1; return }
        c.strokeStyle = tone(k.v); c.globalAlpha = .4; c.lineWidth = 1; curve(x, y1, kx, y2 - 8); c.globalAlpha = .9; c.fillStyle = tone(k.v); c.beginPath(); c.arc(kx, y2 - 6, Math.max(1.4, Math.min(bw / o.kids.length * .46, .8 + Math.log10(k.n + 1) * 1.5)), 0, 7); c.fill(); c.globalAlpha = 1
      })
      c.fillStyle = C.panel; c.strokeStyle = hot ? C.yellow : tone(o.v); c.lineWidth = hot ? 2.5 : 1.5; c.beginPath(); c.roundRect(x - 12, y1 - 12, 24, 24, 3); c.fill(); c.stroke()
      for (let q = 0; q < 9; q++) { const v = q === o.m ? 2 : g.from[q], qx = x - 7 + q % 3 * 7, qy = y1 - 7 + Math.floor(q / 3) * 7; c.fillStyle = v === 1 ? C.glow : v === 2 ? C.orange : C.line; c.beginPath(); c.arc(qx, qy, v ? 2.7 : 1.2, 0, 7); c.fill() }
    })
    c.fillStyle = C.orange; c.shadowColor = C.orange; c.shadowBlur = 14; c.beginPath(); c.arc(root[0], root[1], 8, 0, 7); c.fill(); c.shadowBlur = 0
  }, [T, g])
  const say = () => {
    if (winner === 1) return look < 5 ? `你赢了！它只往前看 ${look} 步，没看见你的埋伏。算法没变，视野变了。把滑块拉回 9 再来一局？` : '你赢了？这不该发生，请把棋谱寄给我们。'
    if (winner === 2) return '它连上了三颗。你走的某一步让它看见了必胜的路，打开“每一步的结局”，下一局就知道错在哪。'
    if (full) return QUIPS[(score[1] + 2) % QUIPS.length]
    if (!g.from.some(Boolean) && g.b.some(Boolean)) return look >= 9 ? `这是它的第一步。落子之前，它已经把井字棋的所有下法走了一遍：${fmt(A.n)} 个局面。结论：怎么开局都是平局，只要你不犯错。` : `只许它看 ${look} 步，它对开局毫无头绪，每个格子在它眼里都一样。`
    if (!g.b.some(Boolean)) return '你先走。别紧张，它不会笑你。'
    if (T.best > 0) return `它已经看见了必胜的走法${look < 9 ? '' : '，剩下的只是走流程'}。绿色的枝条，就是它给你安排的结局。`
    if (ab) return `剪枝后只看 ${fmt(B.n)} 个局面，省了 ${Math.round((1 - B.n / A.n) * 100)}%，选出的分数一模一样。灰色虚线是它没看的部分：已经知道更差，就不必知道有多差。`
    return `它假设你每一步都下得最好，再从你最好的应对里挑自己最不坏的。${T.out.filter(o => o.v < 0).length ? `粉色的 ${T.out.filter(o => o.v < 0).length} 步会输，它不会碰。` : ''}`
  }
  return <LabFrame title="不可战胜的井字棋" hint="你执叉，它执圈。每走一步，下面就画出它脑子里展开的那棵树：先试自己每种走法，再试你每种应对。">
    <div className="tt-top">
      <div className="tt-board">{g.b.map((v, i) => { const h = mine.find(o => o.m === i); return <button key={i} disabled={!!v || over} className={w?.includes(i) ? 'hit' : ''} aria-label={`第 ${Math.floor(i / 3) + 1} 行第 ${i % 3 + 1} 列，${v === 1 ? '你的叉' : v === 2 ? '机器的圈' : h ? (h.v > 0 ? '走这里能赢' : h.v < 0 ? '走这里会输' : '走这里是平局') : '空'}`} onClick={() => play(i)}>
        {v === 1 ? <svg viewBox="0 0 60 60"><path d="M8 9C22 23 37 38 52 51M51 8C38 22 23 36 9 52" stroke={C.glow} /></svg> : v === 2 ? <svg viewBox="0 0 60 60"><circle cx="30" cy="30" r="22" stroke={C.orange} /></svg> : h ? <small style={{ '--c': tone(h.v) } as React.CSSProperties}>{h.v > 0 ? '赢' : h.v < 0 ? '输' : '平'}</small> : null}</button> })}</div>
      <div className="tt-side">
        <div className="tt-bar" style={{ '--c': C.violet } as React.CSSProperties}>老老实实全看一遍<b>{fmt(A.n)} 个局面</b><u style={{ width: '100%' }} /></div>
        <div className="tt-bar" style={{ '--c': C.green } as React.CSSProperties}>用 alpha-beta 剪枝<b>{fmt(B.n)} 个局面</b><u style={{ width: B.n / A.n * 100 + '%' }} /></div>
        <p>战绩：你胜 {score[0]}，平 {score[1]}，它胜 {score[2]}</p>
        <div className="lab-controls" style={{ gap: 8 }}><button className="lab-btn primary" onClick={() => start()}>重新开局</button><button className="lab-btn" onClick={() => start(!aiFirst)}>{aiFirst ? '换我先走' : '换它先走'}</button></div>
      </div>
    </div>
    <p className="tt-say" aria-live="polite">{say()}</p>
    <canvas ref={tree.ref} className="tt-tree" role="img" aria-label={`博弈树前两层：${T.out.length} 种走法`} />
    <div className="tt-key"><span><i style={{ background: C.green }} />它赢</span><span><i style={{ background: C.cyan }} />平局</span><span><i style={{ background: C.pink }} />它输</span><span><i style={{ background: C.yellow }} />它选的</span><span>圆点越大，下面藏着的局面越多</span></div>
    <div className="lab-controls"><Slider label="它往前看几步" value={look} min={1} max={9} onChange={setLook} /><button className="lab-btn" aria-pressed={ab} onClick={() => setAb(!ab)}>在树上剪枝</button><button className="lab-btn" aria-pressed={peek} onClick={() => setPeek(!peek)}>告诉我每一步的结局</button></div>
  </LabFrame>
}

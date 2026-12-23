import { useMemo, useRef, useState } from 'react'
import { C, LabFrame, reducedMotion, rng, Slider, useCanvas, useLoop } from './kit'
import './hopfield-memory.css'

const S = 12, N = S * S
const G = (s: string) => { const r = s.trim().split(/\s+/); return Int8Array.from({ length: N }, (_, i) => r[Math.floor(i / S)][i % S] === '#' ? 1 : -1) }
export const GLYPHS: [string, Int8Array][] = [
  ['心', G('............ ..###..###.. .##########. .##########. .##########. .##########. ..########.. ...######... ....####.... .....##..... ............ ............')],
  ['猫', G('#..........# ##........## ###......### ############ ############ ##..####..## ##..####..## ############ #####..##### ####.##.#### .##########. ...######...')],
  ['人', G('.....##..... .....##..... .....##..... .....##..... ....####.... ....#..#.... ...##..##... ...#....#... ..##....##.. .##......##. ##........## #..........#')],
  ['电', G('.....##..... .....##..... .##########. .#...##...#. .##########. .#...##...#. .##########. .....##....# .....##....# .....##....# ......###### ............')],
  ['棋盘', Int8Array.from({ length: N }, (_, i) => (Math.floor(i / S / 3) + Math.floor(i % S / 3)) % 2 ? 1 : -1)],
  ['方框', G('############ ############ ##........## ##........## ##........## ##........## ##........## ##........## ##........## ##........## ############ ############')],
]
type Pat = Int8Array
/** Hebb 规则：一起亮的连得更紧。对角线为 0。 */
export function hebb(ps: Pat[]) { const W = new Float32Array(N * N); for (const p of ps) for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) if (i !== j) W[i * N + j] += p[i] * p[j] / N; return W }
export const field = (W: Float32Array, s: Pat, i: number) => { let h = 0; for (let j = 0; j < N; j++) h += W[i * N + j] * s[j]; return h }
export const energy = (W: Float32Array, s: Pat) => { let e = 0; for (let i = 0; i < N; i++) e -= .5 * s[i] * field(W, s, i); return e }
export const overlap = (a: Pat, b: Pat) => { let m = 0; for (let i = 0; i < N; i++) m += a[i] * b[i]; return m / N }
const wants = (W: Float32Array, s: Pat, i: number) => { const h = field(W, s, i); return Math.abs(h) < 1e-4 ? s[i] : h > 0 ? 1 : -1 }
export const unstable = (W: Float32Array, s: Pat) => { let n = 0; for (let i = 0; i < N; i++) if (wants(W, s, i) !== s[i]) n++; return n }
export const noisy = (p: Pat, k: number, r: () => number) => { const o = p.slice(), id = Array.from({ length: N }, (_, i) => i); for (let q = 0; q < k; q++) { const j = q + Math.floor(r() * (N - q));[id[q], id[j]] = [id[j], id[q]]; o[id[q]] *= -1 } return o }
const Thumb = ({ p }: { p: Pat }) => <svg viewBox={`0 0 ${S} ${S}`} aria-hidden="true"><path fill={C.glow} d={Array.from(p).map((v, i) => v > 0 ? `M${i % S} ${Math.floor(i / S)}h1.03v1.03h-1.03z` : '').join('')} /></svg>

export default function HopfieldMemory() {
  const [bank, setBank] = useState<[string, Pat][]>(GLYPHS), [on, setOn] = useState([true, true, true, false, false, false]), [noise, setNoise] = useState(30)
  const [s, setS] = useState<Pat>(() => noisy(GLYPHS[0][1], 43, rng(3))), [run, setRun] = useState(false), [hist, setHist] = useState<number[]>([]), [flips, setFlips] = useState(0), [cur, setCur] = useState<number | null>(null), [last, setLast] = useState(0)
  const mem = bank.filter((_, i) => on[i]), W = useMemo(() => hebb(bank.filter((_, i) => on[i]).map(b => b[1])), [bank, on]), E = energy(W, s), left = useMemo(() => unstable(W, s), [W, s])
  const queue = useRef<number[]>([]), rand = useRef(rng(21)), brush = useRef(0), acc = useRef(0), flash = useRef(new Map<number, number>())
  const put = (n: Pat) => { setS(n); setRun(false); setHist([energy(W, n)]); setFlips(0) }
  /** 异步更新：每次随机点一个神经元，让它按输入的正负决定亮灭 */
  const sweep = (state: Pat, budget: number) => {
    const n = state.slice(); let e = energy(W, n), f = 0; const es: number[] = []
    while (budget-- > 0 && unstable(W, n)) { if (!queue.current.length) { const q = Array.from({ length: N }, (_, i) => i); for (let i = N - 1; i; i--) { const j = Math.floor(rand.current() * (i + 1));[q[i], q[j]] = [q[j], q[i]] } queue.current = q } const i = queue.current.pop()!, w = wants(W, n, i); if (w !== n[i]) { const h = field(W, n, i); e -= 2 * Math.abs(h); n[i] = w; f++; es.push(e); flash.current.set(i, 1) } }
    return { n, f, es }
  }
  const recall = () => { if (!hist.length) setHist([E]); if (reducedMotion()) { const r = sweep(s, 1e5); setS(r.n); setFlips(r.f); setHist(h => [...h, ...r.es]) } else setRun(true) }
  const grid = useCanvas(w => Math.min(300, w), (c, w, h) => {
    const u = Math.min(w, h) / S; for (let i = 0; i < N; i++) { const x = i % S * u, y = Math.floor(i / S) * u, lit = s[i] > 0, fl = flash.current.get(i) ?? 0; c.fillStyle = lit ? C.glow : '#0f0a28'; if (fl > 0) { c.shadowColor = C.yellow; c.shadowBlur = 16 * fl; c.fillStyle = lit ? `rgb(${236 + 19 * fl},${232 - 6 * fl},${255 - 165 * fl})` : `rgb(${15 + 200 * fl},${10 + 110 * fl},${40 + 20 * fl})` } c.beginPath(); c.roundRect(x + 1, y + 1, u - 2, u - 2, [u * .16, u * .36, u * .16, u * .36]); c.fill(); c.shadowBlur = 0 }
    if (cur !== null) { c.strokeStyle = C.yellow; c.lineWidth = 2; c.strokeRect(cur % S * u + 1, Math.floor(cur / S) * u + 1, u - 2, u - 2) }
  }, [s, cur, run])
  const syn = useCanvas(w => Math.min(150, w), (c, w, h) => { // 突触矩阵：144×144 个连接
    const im = new ImageData(N, N), top = Math.max(1, mem.length) / N; for (let i = 0; i < N * N; i++) { const v = W[i] / top, a = Math.abs(v), k = i * 4, q = v > 0 ? [92, 200, 255] : [255, 85, 131]; for (let j = 0; j < 3; j++) im.data[k + j] = 11 + (q[j] - 11) * a * .9; im.data[k + 3] = 255 }
    const t = document.createElement('canvas'); t.width = t.height = N; t.getContext('2d')!.putImageData(im, 0, 0); c.imageSmoothingEnabled = false; c.drawImage(t, 0, 0, h, h)
    if (w > h + 90) { c.font = '12.5px "Noto Sans SC Variable", sans-serif'; c.fillStyle = C.haze;[`${N}×${N} 个突触`, '蓝：同亮同灭', '粉：此亮彼灭'].forEach((l, i) => c.fillText(l, h + 12, 16 + i * 21)) }
  }, [W])
  const chart = useCanvas(78, (c, w, h) => {
    const H = hist.length ? hist : [E], lo = Math.min(-1, ...mem.map(m => energy(W, m[1])), ...H), hi = Math.max(0, ...H), Y = (v: number) => 6 + (hi - v) / (hi - lo || 1) * (h - 28), X = (i: number) => 5 + i / Math.max(50, H.length - 1) * (w - 12)
    const m = mem.length ? Math.min(...mem.map(q => energy(W, q[1]))) : lo; c.strokeStyle = C.line; c.setLineDash([4, 5]); c.beginPath(); c.moveTo(0, Y(m)); c.lineTo(w, Y(m)); c.stroke(); c.setLineDash([])
    c.strokeStyle = C.green; c.lineWidth = 2.4; c.beginPath(); H.forEach((v, i) => i ? c.lineTo(X(i), Y(v)) : c.moveTo(X(i), Y(v))); c.stroke(); c.fillStyle = C.green; c.beginPath(); c.arc(X(H.length - 1), Y(H.at(-1)!), 4, 0, 7); c.fill(); c.font = '12px "Noto Sans SC Variable", sans-serif'; c.fillStyle = C.haze; c.fillText('能量随每次翻转下降（虚线：最深的那段记忆）', 0, h - 3)
  }, [hist, W, s])
  useLoop(dt => {
    flash.current.forEach((v, k) => { const n = v - dt * 3; if (n <= 0) flash.current.delete(k); else flash.current.set(k, n) })
    acc.current += dt * 75; const b = Math.floor(acc.current); acc.current -= b
    if (left && b) { const r = sweep(s, b); setS(r.n); setFlips(v => v + r.f); if (r.es.length) setHist(h => [...h, ...r.es]) } else if (!left && !flash.current.size) setRun(false); else grid.repaint()
  }, run, grid.ref)
  const cell = (e: React.PointerEvent) => { const r = grid.ref.current!.getBoundingClientRect(), x = Math.floor((e.clientX - r.left) / r.width * S), y = Math.floor((e.clientY - r.top) / r.width * S); return x < 0 || y < 0 || x >= S || y >= S ? -1 : y * S + x }
  const prev = useRef(-1)
  const ink = (i: number, v: number, from = i) => { // 拖得快时补上中间的格子
    if (i < 0) return; const n = s.slice(), x0 = from % S, y0 = Math.floor(from / S), dx = i % S - x0, dy = Math.floor(i / S) - y0, k = Math.max(1, Math.abs(dx), Math.abs(dy))
    for (let q = 0; q <= k; q++) n[Math.round(y0 + dy * q / k) * S + Math.round(x0 + dx * q / k)] = v
    prev.current = i; if (n.some((a, j) => a !== s[j])) put(n)
  }
  const pick = (i: number) => { setLast(i); put(noisy(bank[i][1], Math.round(N * noise / 100), rand.current)) }
  const key = (e: React.KeyboardEvent) => { const p = cur ?? 0, d = ({ ArrowLeft: p % S ? -1 : 0, ArrowRight: p % S < S - 1 ? 1 : 0, ArrowUp: p >= S ? -S : 0, ArrowDown: p < N - S ? S : 0 } as Record<string, number>)[e.key]; if (d !== undefined) { e.preventDefault(); setCur(p + d) } else if (e.key === ' ') { e.preventDefault(); ink(p, -s[p]) } }
  const ms = bank.map(b => overlap(b[1], s)), act = ms.map((m, i) => ({ m, i })).filter(o => on[o.i]).sort((a, b) => Math.abs(b.m) - Math.abs(a.m)), top = act[0]
  const say = () => {
    if (!mem.length) return '它什么都没记住，突触全是零。点亮右边的图案，让它记点东西。'
    if (run) return `每次随机叫醒一个神经元，问它：“你的邻居们希望你亮还是灭？”已经改了 ${flips} 个格子，能量一路往下。`
    if (left) return `现在有 ${left} 个神经元觉得别扭。点“回想”，没有人告诉它答案，它只靠突触里的痕迹往低处滚。`
    if (top.m > .999) return `想起来了，是“${bank[top.i][0]}”，一格不差。${flips ? `翻了 ${flips} 次，能量降到了谷底。` : ''}记忆不存在某个格子里，它散在所有突触上。`
    if (top.m < -.999) return `它想起了“${bank[top.i][0]}”的底片。突触只记得谁和谁相同、谁和谁相反，所以黑白全反过来，对它来说是同一段记忆。`
    if (Math.abs(top.m) > .9) return `很像“${bank[top.i][0]}”，但有 ${Math.round((1 - Math.abs(top.m)) / 2 * N)} 格走样。记的东西互相太像，回忆就串了味。`
    return `它停在了一段从没见过的“记忆”里，混着${act.slice(0, 3).filter(o => Math.abs(o.m) > .2).map(o => `“${bank[o.i][0]}”`).join('')}的影子。这叫伪吸引子：记得太多太杂，山谷之间就会长出假的谷底。`
  }
  const learnIt = () => { const own = bank.findIndex(b => b[0] === '你画的'); if (own >= 0) { setBank(bank.map((b, i) => i === own ? [b[0], s.slice()] : b)); setOn(on.map((v, i) => i === own || v)); setLast(own) } else { setBank([...bank, ['你画的', s.slice()]]); setOn([...on, true]); setLast(bank.length) } setHist([]); setFlips(0) }
  return <LabFrame title="会回忆的网络" hint="每个格子是一个神经元，和其余 143 个都有突触。在格子上涂抹，把图案弄坏，然后让它自己想起来。">
    <div className="hm-top">
      <div className="hm-main"><canvas ref={grid.ref} tabIndex={0} role="application" aria-label="12 乘 12 像素画板，方向键移动，空格翻转" onKeyDown={key} onBlur={() => setCur(null)}
        onPointerDown={e => { e.currentTarget.setPointerCapture(e.pointerId); setCur(null); const i = cell(e); if (i >= 0) { brush.current = -s[i]; ink(i, brush.current) } }} onPointerMove={e => { if (brush.current) ink(cell(e), brush.current, prev.current) }} onPointerUp={() => { brush.current = 0 }} onPointerCancel={() => { brush.current = 0 }} /></div>
      <div className="hm-side"><p>它的记忆。点一下记住或忘掉，横条是和眼前图案的相似度。</p>
        <div className="hm-mem">{bank.map(([n, p], i) => <div key={n}><button aria-pressed={on[i]} aria-label={`${on[i] ? '忘掉' : '记住'}${n}`} onClick={() => { setOn(on.map((v, k) => k === i ? !v : v)); setRun(false); setHist([]); setFlips(0) }}><Thumb p={p} /></button><u style={{ '--m': Math.abs(ms[i]), '--c': ms[i] < 0 ? C.pink : C.cyan } as React.CSSProperties} />{n} {ms[i] < 0 ? '−' : ''}{Math.round(Math.abs(ms[i]) * 100)}%</div>)}</div>
        <div style={{ marginTop: 16 }}><canvas ref={syn.ref} className="hm-pan" role="img" aria-label="突触权重矩阵" /></div></div>
    </div>
    <p className="hm-say" aria-live="polite">{say()}</p>
    <div className="lab-controls"><button className="lab-btn primary" disabled={run || !left} onClick={recall}>回想</button>{bank.map(([n], i) => on[i] && <button key={n} className="lab-btn" aria-pressed={last === i} onClick={() => pick(i)}>弄坏的“{n}”</button>)}<Slider label="弄坏多少格子" value={noise} min={0} max={100} step={5} onChange={v => { setNoise(v); if (bank[last]) put(noisy(bank[last][1], Math.round(N * v / 100), rng(3))) }} format={v => v + '%'} />
      <button className="lab-btn" onClick={() => { const n = s.slice(); for (let i = N / 2; i < N; i++) n[i] = -1; put(n) }}>擦掉下半边</button><button className="lab-btn" disabled={left === 0 && top?.m > .999} onClick={learnIt}>记住眼前这幅</button></div>
    <div style={{ marginTop: 14 }}><canvas ref={chart.ref} className="hm-pan" role="img" aria-label="能量曲线" /></div>
  </LabFrame>
}

import { useEffect, useMemo, useRef, useState } from 'react'
import { C, LabFrame, Slider } from './kit'
import './backprop-graph.css'

type Op = 'in' | 'mul' | 'add' | 'sub' | 'sig' | 'sq'
interface Node { id: string; op: Op; from: string[]; wide: [number, number]; tall: [number, number]; v?: number; learn?: boolean }
interface Graph { name: string; hint: string; nodes: Node[] }
const SYM: Record<Op, string> = { in: '', mul: '×', add: '+', sub: '−', sig: 'σ', sq: '²' }, SAY: Record<Op, string> = { in: '', mul: '乘', add: '加', sub: '减', sig: '过 S 形函数', sq: '平方' }
export const GRAPHS: Graph[] = [
  { name: '一个神经元', hint: '', nodes: [
    { id: 'x', op: 'in', from: [], v: 1.5, wide: [40, 45], tall: [70, 34] }, { id: 'w', op: 'in', from: [], v: .8, learn: true, wide: [40, 165], tall: [230, 34] }, { id: 'b', op: 'in', from: [], v: -.4, learn: true, wide: [172, 215], tall: [255, 140] }, { id: 'y', op: 'in', from: [], v: 0, wide: [425, 215], tall: [45, 345] },
    { id: 'm', op: 'mul', from: ['w', 'x'], wide: [165, 100], tall: [150, 125] }, { id: 's', op: 'add', from: ['m', 'b'], wide: [288, 100], tall: [185, 220] }, { id: 'a', op: 'sig', from: ['s'], wide: [405, 100], tall: [185, 318] }, { id: 'e', op: 'sub', from: ['a', 'y'], wide: [510, 100], tall: [150, 418] }, { id: 'L', op: 'sq', from: ['e'], wide: [605, 100], tall: [150, 512] }] },
  { name: '分岔的路', hint: '', nodes: [
    { id: 'b', op: 'in', from: [], v: 2, learn: true, wide: [50, 40], tall: [55, 40] }, { id: 'a', op: 'in', from: [], v: 1.5, learn: true, wide: [50, 135], tall: [160, 40] }, { id: 'c', op: 'in', from: [], v: 1, learn: true, wide: [50, 230], tall: [262, 40] },
    { id: 'q', op: 'mul', from: ['a', 'b'], wide: [245, 70], tall: [90, 180] }, { id: 'r', op: 'add', from: ['a', 'c'], wide: [245, 200], tall: [230, 180] }, { id: 'L', op: 'mul', from: ['q', 'r'], wide: [450, 135], tall: [160, 330] }] },
]
const sig = (z: number) => 1 / (1 + Math.exp(-z))
export function forward(g: Graph, inp: Record<string, number>) {
  const v: Record<string, number> = {}
  for (const n of g.nodes) { const [p, q] = n.from.map(f => v[f]); v[n.id] = n.op === 'in' ? inp[n.id] : n.op === 'mul' ? p * q : n.op === 'add' ? p + q : n.op === 'sub' ? p - q : n.op === 'sig' ? sig(p) : p * p }
  return v
}
/** 节点对第 i 个输入的局部导数 */
export const local = (n: Node, v: Record<string, number>, i: number) => { const [p, q] = n.from.map(f => v[f]); return n.op === 'mul' ? (i ? p : q) : n.op === 'add' ? 1 : n.op === 'sub' ? (i ? -1 : 1) : n.op === 'sig' ? v[n.id] * (1 - v[n.id]) : 2 * p }
/** 反向走 k 个节点后，各处积累的梯度 */
export function backward(g: Graph, v: Record<string, number>, k = Infinity) {
  const d: Record<string, number> = { [g.nodes.at(-1)!.id]: 1 }, ops = g.nodes.filter(n => n.op !== 'in').reverse()
  ops.slice(0, k).forEach(n => n.from.forEach((f, i) => { d[f] = (d[f] ?? 0) + d[n.id] * local(n, v, i) })); return d
}
const f = (x: number) => { const r = Math.abs(x) < .0005 ? 0 : x; return (r !== 0 && Math.abs(r) < .01 ? r.toFixed(4) : r.toFixed(2)).replace('-', '−') }, par = (x: number) => x < 0 ? `(${f(x)})` : f(x)

export default function BackpropGraph() {
  const [gi, setGi] = useState(0), g = GRAPHS[gi], defaults = (i: number) => Object.fromEntries(GRAPHS[i].nodes.filter(n => n.op === 'in').map(n => [n.id, n.v!]))
  const [inp, setInp] = useState(() => defaults(0)), ops = g.nodes.filter(n => n.op !== 'in'), K = ops.length, end = 2 * K + 1
  const [at, setAt] = useState(K), [tall, setTall] = useState(false), [trail, setTrail] = useState<number[]>([]), box = useRef<HTMLDivElement>(null) // at：0..K 前向，K+1 种下 dL/dL=1，之后逐个反向
  useEffect(() => { const ro = new ResizeObserver(e => setTall(e[0].contentRect.width < 480)); ro.observe(box.current!); return () => ro.disconnect() }, [])
  const v = useMemo(() => forward(g, inp), [g, inp]), back = Math.max(0, at - K - 1), d = at > K ? backward(g, v, back) : {}
  const seen = (id: string) => g.nodes.find(n => n.id === id)!.op === 'in' || ops.findIndex(n => n.id === id) < at
  const cur = at <= K ? ops[at - 1] : back ? ops[K - back] : null, pos = (n: Node) => tall ? n.tall : n.wide, by = (id: string) => g.nodes.find(n => n.id === id)!
  const edge = (a: Node, b: Node) => { const [x0, y0] = pos(a), [x1, y1] = pos(b); return tall ? `M${x0} ${y0}C${x0} ${(y0 + y1) / 2} ${x1} ${(y0 + y1) / 2} ${x1} ${y1}` : `M${x0} ${y0}C${(x0 + x1) / 2} ${y0} ${(x0 + x1) / 2} ${y1} ${x1} ${y1}` }
  const anchor = tall ? { textAnchor: 'start' as const } : undefined, Lid = 'L', learn = g.nodes.filter(n => n.learn), lr = gi ? .05 : .8
  const descend = () => { const full = backward(g, v), n = { ...inp }; learn.forEach(p => { n[p.id] = Math.max(-5, Math.min(5, n[p.id] - lr * full[p.id])) }); setTrail(t => [...(t.length ? t : [v.L]), forward(g, n).L].slice(-6)); setInp(n); setAt(end) }
  const num = (id: string) => { const h = 1e-4; return (forward(g, { ...inp, [id]: inp[id] + h }).L - forward(g, { ...inp, [id]: inp[id] - h }).L) / (2 * h) }
  const switchTo = (i: number) => { setGi(i); setInp(defaults(i)); setAt(GRAPHS[i].nodes.filter(n => n.op !== 'in').length); setTrail([]) }
  const say = () => {
    if (at === 0) return '只有输入。每个圆圈只会做一件小事：乘、加、减，仅此而已。点“前进一步”，让数字流起来。'
    if (at < K) return <>前向：{cur!.id} 把收到的数{SAY[cur!.op]}一下，得到 {f(v[cur!.id])}。它顺手记住了自己的输入，回程要用。</>
    if (at === K) return <>前向走完，L = {f(v.L)}。现在的问题是：每个输入该为这个结果负多少责任？接着点，梯度会从最右端往回走。</>
    if (at === K + 1) return <>从终点出发。L 对自己的导数当然是 1，这是整条反向链的种子。</>
    if (at < end) {
      const n = cur!
      return <>反向：{n.id} 手里的梯度是 {f(d[n.id])}，乘上局部导数，分给它的输入。{n.from.map((q, i) => <span key={q + i}> <code>∂L/∂{q}{g.nodes.filter(o => o.from.includes(q)).length > 1 ? ' += ' : ' = '}{par(backward(g, v, back)[n.id])} × {par(local(n, v, i))} = {f(d[n.id] * local(n, v, i))}</code></span>)}{n.op === 'add' ? ' 加法不加不减，原样转发。' : n.op === 'mul' ? ' 乘法会交换：分到的是对方的数值。' : n.op === 'sig' && local(n, v, 0) < .05 ? ' S 形函数已经饱和，坡太平，信号走到这里快断了。' : ''}</>
    }
    if (trail.length > 1) return <>损失 {trail.map(f).join(' → ')}。每一步都只是把参数往梯度的反方向挪一点点，整个深度学习就是把这件事重复几亿次。{gi ? '（这张图的 L 没有底，会一直往负走，看个热闹就好。）' : ''}</>
    if (gi) return <>a 同时走了两条路：经过 q 分到 {f(d.q * v.b)}，经过 r 分到 {f(d.r)}。<code>∂L/∂a = {f(d.q * v.b)} + {par(d.r)} = {f(d.a)}</code> 路有几条，责任就加几份。</>
    if (Math.abs(v.s) > 3.5) return <>σ 的输入是 {f(v.s)}，已经在平坦区，w 只分到 {f(d.w)} 的梯度。{v.L > .5 ? '错得离谱，却几乎学不动，这就是梯度消失。' : ''}</>
    return <>一趟回程，所有责任都算清了：w 增加一点点，L 就按 {f(d.w)} 倍变化。{Math.abs(d.x) > 0 ? '注意 x 也有梯度，前面若还有一层，就从这里接着往回传。' : ''}</>
  }
  return <LabFrame title="逆流而上的梯度" hint={gi ? 'L = (a × b) × (a + c)。同一个 a 被用了两次，回程时会发生什么？' : 'L = (σ(w·x + b) − y)²。先从左往右算出结果，再从右往左追究责任。随时拧下面的输入，全图立刻重算。'}>
    <div className="bg-row">{GRAPHS.map((q, i) => <button key={q.name} className="lab-btn" aria-pressed={gi === i} onClick={() => switchTo(i)}>{q.name}</button>)}</div>
    <div ref={box}><svg className="bg-svg" viewBox={tall ? `0 0 340 ${gi ? 385 : 565}` : `0 0 ${gi ? 520 : 650} ${gi ? 300 : 285}`} role="img" aria-label="计算图">
      {ops.flatMap(n => n.from.map((q, i) => { const p = by(q), used = ops.indexOf(n) < at, done = back > 0 && ops.indexOf(n) >= K - back, active = n === cur, [x0, y0] = pos(p), [x1, y1] = pos(n); return <g key={n.id + i}>
        <path d={edge(p, n)} fill="none" stroke={done ? C.orange : used ? C.cyan : C.line} strokeWidth={done ? 1.5 + Math.min(5, Math.abs(d[n.id] * local(n, v, i)) * 2) : 2} opacity={done || used ? .6 : 1} />
        {active && <path key={at} className={`bg-pulse${at > K ? ' back' : ''}`} d={edge(p, n)} fill="none" stroke={at > K ? C.yellow : C.glow} strokeWidth="6" />}
        {done && <text className="loc" x={(x0 + x1) / 2} y={(y0 + y1) / 2 + 4}>×{f(local(n, v, i))}</text>}</g> }))}
      {g.nodes.map(n => { const [x, y] = pos(n), on = seen(n.id), active = n === cur || at === K + 1 && n.id === Lid; return <g key={n.id}>
        {active && <circle cx={x} cy={y} r="29" fill="none" stroke={C.yellow} strokeWidth="2" />}
        {n.op === 'in' ? <path d={`M${x - 22} ${y - 18}h30a14 14 0 0 1 14 14v22h-30a14 14 0 0 1 -14 -14z`} fill={C.raised} stroke={n.learn ? C.green : C.mist} strokeWidth="1.5" /> : <circle cx={x} cy={y} r="23" fill={C.raised} stroke={on ? C.cyan : C.line} strokeWidth="1.5" />}
        <text className="op" x={x} y={y + 6}>{n.op === 'in' ? n.id : n.op === 'sq' ? 'e²' : SYM[n.op]}</text>
        <text className="val" x={x + (tall ? 30 : 0)} style={anchor} y={y + (tall ? -4 : 41)}>{on ? (n.op === 'in' ? '' : n.id + '=') + f(v[n.id]) : '?'}</text>
        {d[n.id] !== undefined && <text className="grad" x={x + (tall ? 30 : 0)} style={anchor} y={y + (tall ? 13 : 58)}>{f(d[n.id])}</text>}</g> })}
    </svg></div>
    <div className="bg-key"><span style={{ color: C.cyan }}>蓝：前向的数值</span><span style={{ color: C.orange }}>橙：L 对它的梯度，线上是局部导数</span><span style={{ color: C.green }}>绿框：可以学习的参数</span></div>
    <p className="bg-say">{say()}</p>
    <div className="lab-controls" style={{ marginTop: 4 }}><button className="lab-btn primary" disabled={at >= end} onClick={() => setAt(at + 1)}>{at < K ? '前进一步' : at === end ? '走完了' : '反向一步'}</button><button className="lab-btn" disabled={!at} onClick={() => setAt(at - 1)}>退一步</button><button className="lab-btn" disabled={at >= end} onClick={() => setAt(end)}>一口气算完</button><button className="lab-btn" onClick={() => { setAt(0); setTrail([]) }}>从头开始</button><button className="lab-btn" disabled={at < end} onClick={descend}>让绿框参数下降一步</button></div>
    <div className="lab-controls">{g.nodes.filter(n => n.op === 'in').map(n => <Slider key={n.id} label={n.id === 'y' ? 'y（正确答案）' : n.id} value={+inp[n.id].toFixed(3)} min={n.id === 'y' ? 0 : -5} max={n.id === 'y' ? 1 : 5} step={.05} onChange={x => { setInp({ ...inp, [n.id]: x }); setTrail([]) }} format={f} />)}</div>
    {at === end && <table className="bg-tab"><thead><tr><th>验算</th>{g.nodes.filter(n => n.op === 'in').map(n => <th key={n.id}>∂L/∂{n.id}</th>)}</tr></thead><tbody><tr><th>反向传播，一趟</th>{g.nodes.filter(n => n.op === 'in').map(n => <td key={n.id}>{f(d[n.id])}</td>)}</tr><tr><th>笨办法，挨个拨动</th>{g.nodes.filter(n => n.op === 'in').map(n => <td key={n.id}>{f(num(n.id))}</td>)}</tr></tbody></table>}
  </LabFrame>
}

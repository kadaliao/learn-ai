// 走进一个 Transformer 块：一个真正训练过的小模型（d=12），前向每一步都是现算的。
import { useEffect, useMemo, useRef, useState } from 'react'
import { C, LabFrame, reducedMotion, useCanvas, useLoop } from './kit'
import { CHARS, VOCAB, WEIGHTS } from './transformer-anatomy.weights'
import './transformer-anatomy.css'

const D = 12, FF = 48, CTX = 12, NV = VOCAB.length
const HEADC = [C.cyan, C.orange, C.pink, C.green]
const FONT = '"Noto Sans SC Variable","PingFang SC",sans-serif'
type Net = Record<string, Float64Array>
const nets = new Map<string, Net>()
function load(key: string): Net {
  let n = nets.get(key)
  if (!n) {
    n = {}
    for (const [k, [s, str]] of Object.entries(WEIGHTS[key])) n[k] = Float64Array.from(str, ch => (CHARS.indexOf(ch) - 45) * s)
    nets.set(key, n)
  }
  return n
}
type M = number[][]
const matmul = (x: M, w: Float64Array, c: number): M => x.map(r => Array.from({ length: c }, (_, j) => r.reduce((s, v, k) => s + v * w[k * c + j], 0)))
const norm = (x: M, g: Float64Array): M => x.map(r => { const n = Math.sqrt(r.reduce((s, v) => s + v * v, 0) / r.length + 1e-6); return r.map((v, j) => v / n * g[j]) })
const softmax = (a: number[]) => { const m = Math.max(...a), e = a.map(v => Math.exp(v - m)), z = e.reduce((s, v) => s + v, 0); return e.map(v => v / z) }
type Cut = { res: boolean; attn: boolean; ffn: boolean }
type Layer = { x0: M; heads: M[]; aOut: M; x1: M; act: M; fOut: M; x2: M }
type Run = { x: M; layers: Layer[]; final: M }
const lens = (P: Net, row: number[]) => { const h = norm([row], P.N)[0]; return softmax(VOCAB.map((_, v) => h.reduce((s, a, j) => s + a * P.E[v * D + j], 0))) }

function forward(P: Net, L: number, H: number, ids: number[], cut: Cut): Run {
  let x: M = ids.map((id, i) => Array.from({ length: D }, (_, j) => P.E[id * D + j] + P.P[i * D + j]))
  const start = x, layers: Layer[] = [], dh = D / H
  const add = (a: M, b: M) => cut.res ? b : a.map((r, i) => r.map((v, j) => v + b[i][j]))
  for (let l = 0; l < L; l++) {
    const h = norm(x, P['n' + l]), q = matmul(h, P['q' + l], D), k = matmul(h, P['k' + l], D), v = matmul(h, P['v' + l], D)
    const heads: M[] = [], z: M = x.map(() => [])
    for (let n = 0; n < H; n++) {
      const A = q.map((qi, i) => { const s = softmax(k.slice(0, i + 1).map(kj => { let t = 0; for (let c = n * dh; c < (n + 1) * dh; c++) t += qi[c] * kj[c]; return t / Math.sqrt(dh) })); return ids.map((_, j) => s[j] ?? 0) })
      heads.push(A)
      A.forEach((w, i) => { for (let c = n * dh; c < (n + 1) * dh; c++) z[i].push(w.reduce((s, a, j) => s + a * v[j][c], 0)) })
    }
    const aOut = matmul(z, P['o' + l], D).map(r => cut.attn ? r.map(() => 0) : r), x0 = x, x1 = add(x, aOut)
    const act = matmul(norm(x1, P['m' + l]), P['u' + l], FF).map(r => r.map((a, j) => cut.ffn ? 0 : Math.max(0, a + P['b' + l][j])))
    const fOut = matmul(act, P['d' + l], D)
    x = add(x1, fOut)
    layers.push({ x0, heads, aOut, x1, act, fOut, x2: x })
  }
  return { x: start, layers, final: x }
}
const best = (p: number[]) => { const i = p.indexOf(Math.max(...p)); return { w: VOCAB[i], p: p[i], i } }
const pc = (p: number) => p > 0.995 ? '>99%' : p < 0.005 ? '<1%' : Math.round(p * 100) + '%'

type Kind = 'embed' | 'attn' | 'add1' | 'ffn' | 'add2' | 'head'
type Step = { k: Kind; l: number }
const stepsOf = (L: number): Step[] => [{ k: 'embed', l: 0 }, ...Array.from({ length: L }, (_, l) => (['attn', 'add1', 'ffn', 'add2'] as Kind[]).map(k => ({ k, l }))).flat(), { k: 'head', l: L - 1 }]

const PETS = ['小猫', '小狗', '兔子', '熊猫'], FOOD = ['鱼', '骨头', '萝卜', '竹子']
const SCENES = [
  { n: '饿了', f: (a: number) => `${PETS[a]} 饿 了 ， 它 想 吃` },
  { n: '困了', f: (a: number) => `${PETS[a]} 困 了 ， 它 想` },
  { n: '混进另一只', f: (a: number) => `${PETS[(a + 1) % 4]} 爱 吃 ${FOOD[(a + 1) % 4]} ， ${PETS[a]} 爱 吃` },
]
const enc = (s: string) => s.split(' ').map(w => VOCAB.indexOf(w))
const LAYER_H = 122, TOP = 62, BOT = 34
const heightOf = (L: number) => TOP + BOT + L * LAYER_H
/** 每一站在画布里的高度（从下往上走） */
const yOf = (s: Step, H: number) => {
  const base = H - BOT - s.l * LAYER_H
  return s.k === 'embed' ? H - BOT + 8 : s.k === 'attn' ? base - 28 : s.k === 'add1' ? base - 52 : s.k === 'ffn' ? base - 82 : s.k === 'add2' ? base - 110 : 34
}

function Vec({ v, name, max }: { v: number[]; name: string; max: number }) {
  return <div className="txa-vec"><span>{name}</span><div>{v.map((x, i) => {
    const h = Math.min(1, Math.abs(x) / max) * 50
    return <i key={i} title={x.toFixed(2)}><b style={{ height: `${h}%`, [x > 0 ? 'bottom' : 'top']: '50%', background: x > 0 ? C.orange : C.cyan }} /></i>
  })}</div></div>
}
function Bars({ rows, color }: { rows: { n: string; p: number }[]; color: string }) {
  return <ul className="txa-bars">{rows.map((r, i) => <li key={i}><span>{r.n}</span><i><b style={{ width: `${r.p * 100}%`, background: color }} /></i><em>{pc(r.p)}</em></li>)}</ul>
}

const MODELS = [
  { n: '这个小模型', v: NV, ctx: CTX, d: D, ff: FF, l: 0, h: 0 },
  { n: 'GPT-2 small', v: 50257, ctx: 1024, d: 768, ff: 3072, l: 12, h: 12 },
  { n: 'GPT-3', v: 50257, ctx: 2048, d: 12288, ff: 49152, l: 96, h: 96 },
]
const human = (n: number) => n >= 1e8 ? (n / 1e8).toFixed(n >= 1e10 ? 0 : 2) + ' 亿' : n >= 1e4 ? (n / 1e4).toFixed(0) + ' 万' : n.toLocaleString()

export default function TransformerAnatomy() {
  const [L, setL] = useState(2), [H, setH] = useState(2)
  const [pet, setPet] = useState(0), [scene, setScene] = useState(0)
  const [ids, setIds] = useState(() => enc(SCENES[0].f(0)))
  const [pos, setPos] = useState(6)
  const [step, setStep] = useState(5), [play, setPlay] = useState(false)
  const [cut, setCut] = useState<Cut>({ res: false, attn: false, ffn: false })
  const [big, setBig] = useState(0)
  const P = useMemo(() => load(`${L}x${H}`), [L, H])
  const run = useMemo(() => forward(P, L, H, ids, cut), [P, L, H, ids, cut])
  const intact = useMemo(() => forward(P, L, H, ids, { res: false, attn: false, ffn: false }), [P, L, H, ids])
  const steps = useMemo(() => stepsOf(L), [L]), cur = steps[Math.min(step, steps.length - 1)]
  const T = ids.length, i = Math.min(pos, T - 1), word = VOCAB[ids[i]]
  const probs = lens(P, run.final[i]), out = best(probs), was = best(lens(P, intact.final[i]))
  const still = useRef(reducedMotion()).current

  const reset = (a: number, s: number) => { const n = enc(SCENES[s].f(a)); setPet(a); setScene(s); setIds(n); setPos(n.length - 1) }
  const Lr = useRef(L); Lr.current = L
  const wrap = useRef<HTMLDivElement>(null), row = useRef<HTMLDivElement>(null)
  const anim = useRef({ t: 0, hold: 0 })
  useEffect(() => { anim.current = { t: still ? 1 : 0, hold: 0 } }, [step, ids, i, L, H])

  const cv = useCanvas(() => heightOf(Lr.current), (c, w, h) => {
    const dye = getComputedStyle(c.canvas).getPropertyValue('--dye').trim() || C.violet
    const btns = row.current ? [...row.current.children] as HTMLElement[] : []
    const xs = ids.map((_, j) => btns[j] ? btns[j].offsetLeft + btns[j].offsetWidth / 2 : 20 + j * 34)
    const right = w - 60, now = Math.min(step, steps.length - 1), a = anim.current, e = Math.min(1, a.t), X = xs[i]
    const line = (x0: number, y0: number, x1: number, y1: number) => { c.beginPath(); c.moveTo(x0, y0); c.lineTo(x1, y1); c.stroke() }
    const code = (r: number[], x: number, y: number, on: boolean) => { // 向量条码
      const cw = on ? 2.4 : 1.7, hh = on ? 11 : 6, m = Math.max(...r.map(Math.abs)) || 1
      c.globalAlpha = 1; c.fillStyle = C.field; c.fillRect(x - 6 * cw - 1, y - hh / 2 - 1, 12 * cw + 2, hh + 2)
      r.forEach((v, k) => { c.globalAlpha = (on ? 1 : .5) * (.12 + .88 * Math.abs(v) / m); c.fillStyle = v > 0 ? C.orange : C.cyan; c.fillRect(x - 6 * cw + k * cw, y - hh / 2, cw, hh) })
      c.globalAlpha = 1
    }
    c.lineCap = 'round'; c.textBaseline = 'middle'
    // 层的分区
    for (let l = 0; l < L; l++) {
      const y = h - BOT - l * LAYER_H, active = cur.l === l && cur.k !== 'embed' && cur.k !== 'head'
      c.fillStyle = active ? C.raised : C.field; c.globalAlpha = active ? .55 : .45
      c.beginPath(); c.roundRect(0, y - LAYER_H + 4, right + 4, LAYER_H - 8, [4, 18, 4, 18]); c.fill(); c.globalAlpha = 1
    }
    // 残差主干
    const yNow = yOf(cur, h), yPrev = now ? yOf(steps[now - 1], h) : h, front = yPrev + (yNow - yPrev) * Math.min(1, e * 1.2)
    xs.forEach((x, j) => {
      const on = j === i
      c.strokeStyle = C.line; c.lineWidth = on ? 3 : 1.5; line(x, h, x, 46)
      c.strokeStyle = on ? dye : C.mist; c.globalAlpha = on ? 1 : .55; c.lineWidth = on ? 3 : 1.5; line(x, h, x, Math.max(front, 46)); c.globalAlpha = 1
    })
    if (cut.res) for (let l = 0; l < L; l++) for (const k of ['attn', 'ffn'] as Kind[]) { const y = yOf({ k, l }, h); xs.forEach(x => { c.fillStyle = C.field; c.fillRect(x - 4, y - 5, 8, 8) }); c.strokeStyle = C.pink; c.lineWidth = 1.5; line(X - 6, y - 8, X + 6, y - 2); line(X - 6, y + 3, X + 6, y + 9) }
    steps.forEach((s, n) => {
      const y = yOf(s, h), done = n < now, act = n === now, vis = done ? 1 : act ? e : 0, Ly = run.layers[s.l]
      c.font = `${act ? 600 : 400} 11.5px ${FONT}`; c.textAlign = 'left'
      if (s.k === 'attn') {
        c.fillStyle = act ? C.glow : C.mist; c.fillText('注意力', right + 10, y)
        if (!vis || cut.attn) return
        const y0 = y + 20, y1 = y - 16
        Ly.heads.forEach((A, n2) => A[i].forEach((wt, j) => {
          if (wt < .03) return
          const off = (n2 - (H - 1) / 2) * (H > 2 ? 3.5 : 6), x0 = xs[j], lift = 12 + (n2 + 1) * (22 / H)
          c.strokeStyle = HEADC[n2]; c.globalAlpha = (act ? .45 + .55 * wt : .15 + .4 * wt) * Math.min(1, vis * 2); c.lineWidth = .8 + wt * 4.5
          c.beginPath(); c.moveTo(x0 + off, y0); c.bezierCurveTo(x0 + off, y0 - lift, X + off, y1 + lift, X + off, y1); c.stroke()
          if (act && !still) for (let q = 0; q < 2; q++) { // 沿突触走的脉冲
            const t = (a.t * .7 + q * .5 + n2 * .13) % 1, u = 1 - t, bx = u ** 3 * (x0 + off) + 3 * u * u * t * (x0 + off) + 3 * u * t * t * (X + off) + t ** 3 * (X + off), by = u ** 3 * y0 + 3 * u * u * t * (y0 - lift) + 3 * u * t * t * (y1 + lift) + t ** 3 * y1
            c.globalAlpha = Math.min(1, .25 + wt); c.fillStyle = C.glow; c.beginPath(); c.arc(bx, by, 1.2 + wt * 2.4, 0, 7); c.fill()
          }
        }))
        c.globalAlpha = 1
      } else if (s.k === 'ffn') {
        c.fillStyle = act ? C.glow : C.mist; c.fillText('前馈', right + 10, y)
        const r = Ly.act[i], m = Math.max(...r) || 1
        r.forEach((v, k) => {
          const x = 8 + (k + .5) * (right - 12) / FF, z = v / m * vis
          if (z > .02) { c.strokeStyle = C.green; c.globalAlpha = z * (act ? .5 : .16); c.lineWidth = .8; c.beginPath(); c.moveTo(X, y + 20); c.quadraticCurveTo(X + (x - X) * .8, y + 12, x, y); if (!act || e > .5) c.quadraticCurveTo(X + (x - X) * .8, y - 12, X, y - 20); c.stroke() }
          c.globalAlpha = z > .02 ? .35 + .65 * z : .5; c.fillStyle = z > .02 ? C.green : C.line; c.beginPath(); c.arc(x, y, z > .02 ? 1.4 + z * 1.6 : 1.2, 0, 7); c.fill()
        }); c.globalAlpha = 1
      } else if (s.k === 'add1' || s.k === 'add2') {
        const x = s.k === 'add1' ? Ly.x1 : Ly.x2
        if (vis) xs.forEach((q, j) => { if (j !== i) code(x[j], q, y, false) })
        if (vis) { code(x[i], X, y, true); const b = best(lens(P, x[i])); c.globalAlpha = vis * (act ? 1 : .75); c.fillStyle = act ? C.yellow : C.haze; c.fillText(`${b.w} ${pc(b.p)}`, right + 10, y); c.globalAlpha = 1 }
        else { c.fillStyle = C.panel; c.strokeStyle = C.mist; c.lineWidth = 1; c.beginPath(); c.arc(X, y, 6, 0, 7); c.fill(); c.stroke(); line(X - 3, y, X + 3, y); line(X, y - 3, X, y + 3) }
      } else if (s.k === 'embed') { xs.forEach((q, j) => code(run.x[j], q, y, j === i)); c.fillStyle = act ? C.glow : C.mist; c.fillText('嵌入', right + 10, y) }
      else {
        c.fillStyle = act ? C.glow : C.mist; c.fillText('输出', right + 10, 24)
        c.textAlign = 'center'
        if (vis) { c.globalAlpha = vis; c.fillStyle = C.yellow; c.font = `400 ${18 + 6 * out.p}px Spectral,"Zhuque Fangsong (technical preview)",FangSong,serif`; c.fillText(out.w, Math.max(26, Math.min(right - 26, X)), 24); c.globalAlpha = 1 }
        else { c.strokeStyle = C.mist; c.setLineDash([3, 4]); c.lineWidth = 1; c.beginPath(); c.arc(X, 24, 15, 0, 7); c.stroke(); c.setLineDash([]); c.fillStyle = C.haze; c.fillText('?', X, 25) }
      }
    })
    if (e < 1 || (play && !still)) { c.fillStyle = C.yellow; c.beginPath(); c.arc(X, Math.max(front, 46), 4, 0, 7); c.fill() }
  }, [run, step, i, L, H, still])
  useLoop(dt => {
    const a = anim.current; a.t += dt * 1.4
    if (play) { a.hold += dt; if (a.hold > 2.3) { a.hold = -9; if (step >= steps.length - 1) setPlay(false); else setStep(step + 1) } }
    if (!still && (a.t < 1.2 || cur.k === 'attn' || play)) cv.repaint()
  }, true, wrap)
  useEffect(() => { document.fonts?.ready.then(() => cv.repaint()) }, [])

  const go = (n: number) => { setPlay(false); setStep(Math.max(0, Math.min(steps.length - 1, n))) }
  const ly = run.layers[cur.l], where = L > 1 ? `第 ${cur.l + 1} 层，` : ''
  const say = (r: number[]) => best(lens(P, r))
  let title = '', shape = '', text = '', body: React.ReactNode = null
  if (cur.k === 'embed') {
    title = '嵌入：把词换成一串数'; shape = `${T} 个编号 → ${T} × ${D}`
    text = `「${word}」在词表里排第 ${ids[i]} 号。查表取出 ${D} 个数，再加上“我在第 ${i + 1} 位”的位置向量。这时它还完全不知道旁边有谁。`
    body = <Vec name={word} v={run.x[i]} max={Math.max(...run.x[i].map(Math.abs))} />
  } else if (cur.k === 'attn') {
    const tops = ly.heads.map(A => { const j = A[i].indexOf(Math.max(...A[i])); return { j, p: A[i][j] } })
    title = `${where}注意力：向前文打听`; shape = `${H} 个头，每头 ${T} × ${T} 的权重表，Q/K/V 宽 ${D / H}`
    text = cut.attn ? '注意力被你关掉了。每个词只能对着自己发呆，前文说了什么它一概不知。'
      : `「${word}」` + tops.map((t, n) => `${H > 1 ? `头 ${n + 1} ` : ''}最关注「${VOCAB[ids[t.j]]}」（${pc(t.p)}）`).join('，') + '。没人规定头该看哪儿，这是训练自己长出来的。'
    body = cut.attn ? null : <div className="txa-heads">{ly.heads.map((A, n) => <div key={n}><small style={{ color: HEADC[n] }}>头 {n + 1}</small><Bars color={HEADC[n]} rows={A[i].slice(0, i + 1).map((p, j) => ({ n: VOCAB[ids[j]], p }))} /></div>)}</div>
  } else if (cur.k === 'add1' || cur.k === 'add2') {
    const a = cur.k === 'add1', from = a ? ly.x0 : ly.x1, d = a ? ly.aOut : ly.fOut, to = a ? ly.x1 : ly.x2, b0 = say(from[i]), b1 = say(to[i]), mx = Math.max(...[from, d, to].flatMap(m => m[i].map(Math.abs)))
    title = `${where}残差：加上去，不覆盖`; shape = `${T} × ${D} + ${T} × ${D} → ${T} × ${D}`
    text = (cut.res ? '残差被你剪断了，旧向量直接丢掉，只剩这一步的输出。' : `${a ? '打听来的消息' : '前馈层想出来的东西'}被加到原来的向量上。`) + (b0.w === b1.w ? `现在就让它开口，它还是会说「${b1.w}」，把握${pc(b0.p) === pc(b1.p) ? '仍是' : `从 ${pc(b0.p)} 到`} ${pc(b1.p)}。` : `要是现在就让它开口，答案从「${b0.w}」变成了「${b1.w}」（${pc(b1.p)}）。`)
    body = <>{!cut.res && <Vec name="原来" v={from[i]} max={mx} />}<Vec name={a ? '注意力' : '前馈'} v={d[i]} max={mx} /><Vec name="结果" v={to[i]} max={mx} /></>
  } else if (cur.k === 'ffn') {
    const on = ly.act[i].filter(v => v > 0).length, m = Math.max(...ly.act[i]) || 1
    title = `${where}前馈：自己想一想`; shape = `${T} × ${D} → ${T} × ${FF} → ${T} × ${D}`
    text = cut.ffn ? '前馈层被你关掉了，48 个神经元全部静默。' : `向量先展开到 ${FF} 个神经元，负的归零，这次亮了 ${on} 个，再压回 ${D} 个数。每个词各算各的，互不来往。`
    body = <div className="txa-ffn">{ly.act[i].map((v, k) => <i key={k} style={{ opacity: v > 0 ? .3 + .7 * v / m : 1, background: v > 0 ? C.green : C.line }} />)}</div>
  } else {
    title = '输出：给词表里每个词打分'; shape = `${T} × ${D} → ${T} × ${NV}`
    text = `最后的向量和 ${NV} 个词的嵌入逐一做点积，得到 ${NV} 个分数（logits），softmax 后变成概率。它接「${out.w}」的把握是 ${pc(out.p)}。`
    body = <Bars color={C.yellow} rows={probs.map((p, k) => ({ n: VOCAB[k], p })).sort((a, b) => b.p - a.p).slice(0, 5)} />
  }
  const cuts = [cut.res && '剪断残差', cut.attn && '关掉注意力', cut.ffn && '关掉前馈'].filter(Boolean).join('、')
  const verdict = word === '。' ? `训练语料里每句话到句号就结束，它从没见过后面该接什么，于是乱猜了个「${out.w}」（${pc(out.p)}）。模型对没学过的事也照样给得出概率。`
    : !cuts ? `完整的模型读到「${word}」，下一个词猜「${out.w}」（${pc(out.p)}）。试着切掉一个部件，看它还答不答得出来。`
    : was.w === out.w && cut.attn && i > 0 ? `${cuts}之后，它照样猜「${out.w}」，但这只是蒙对的。前文听不见了，不管主角是谁，它在这个位置都会这么答，换只动物就露馅。`
    : was.w === out.w ? `${cuts}之后，它照样猜「${out.w}」（${pc(was.p)} → ${pc(out.p)}）。这个位置不太靠它，换个词或换句话再切一次。`
      : `${cuts}之后，答案从「${was.w}」变成「${out.w}」（${pc(out.p)}）。${cut.attn && !cut.res && !cut.ffn ? '没有注意力，它听不见前文，只能按最后一个词和位置瞎猜。' : cut.res ? '每一步都把前面的记忆冲掉，信息没能活着走到顶层。' : '缺了这一步加工，信息搬到了却没用好。'}`

  const M0 = MODELS[big], bl = big ? M0.l : L
  const parts = big
    ? [(M0.v + M0.ctx) * M0.d, bl * (4 * M0.d ** 2 + 4 * M0.d), bl * (2 * M0.d * M0.ff + M0.ff + M0.d), bl * 4 * M0.d + 2 * M0.d]
    : [(NV + CTX) * D, L * 4 * D * D, L * (2 * D * FF + FF), (2 * L + 1) * D]
  const total = parts.reduce((s, v) => s + v, 0), pn = ['嵌入', '注意力', '前馈', '归一化'], pcx = [C.violet, C.cyan, C.green, C.mist]
  const seg = (vals: number[], v: number, set: (n: number) => void, unit: string) => <span className="txa-seg" role="group" aria-label={unit}>{vals.map(n => <button key={n} className="lab-btn" aria-pressed={v === n} onClick={() => { set(n); setBig(0) }}>{n} {unit}</button>)}</span>

  return <LabFrame title="走进一个 Transformer 块" hint={<>这是一个真的训练过的迷你模型，词表 {NV} 个词，语料只有几十句“小猫爱吃鱼”。信号从下往上走，右侧黄字是“如果现在就让它开口”会说的词。点下面任意一个词，跟着它走一趟。</>}>
    <div className="txa-pick">
      <span role="group" aria-label="主角">{PETS.map((p, a) => <button key={p} className="lab-btn" aria-pressed={pet === a} onClick={() => reset(a, scene)}>{p}</button>)}</span>
      <span role="group" aria-label="情节">{SCENES.map((s, n) => <button key={n} className="lab-btn" aria-pressed={scene === n} onClick={() => reset(pet, n)}>{s.n}</button>)}</span>
    </div>
    <div className="txa-main">
      <div className="txa-scope" ref={wrap}>
        <canvas ref={cv.ref} style={{ touchAction: 'pan-y' }} role="img" aria-label={`数据流剖面，当前：${title}`} />
        <div className="txa-toks" ref={row}>{ids.map((id, j) => <button key={j} aria-pressed={j === i} onClick={() => setPos(j)} aria-label={`跟踪第 ${j + 1} 个词 ${VOCAB[id]}`}>{VOCAB[id]}</button>)}</div>
      </div>
      <div className="txa-info">
        <div className="txa-nav">
          <button className="lab-btn" onClick={() => go(step - 1)} disabled={step === 0}>上一步</button>
          <button className="lab-btn primary" onClick={() => { if (!play && step >= steps.length - 1) setStep(0); setPlay(!play); anim.current.hold = 0 }}>{play ? '暂停' : '播放'}</button>
          <button className="lab-btn" onClick={() => go(step + 1)} disabled={step >= steps.length - 1}>下一步</button>
        </div>
        <input type="range" className="txa-scrub" aria-label="步骤" aria-valuetext={title} min={0} max={steps.length - 1} value={Math.min(step, steps.length - 1)} onChange={e => go(+e.target.value)} />
        <h4>{title}</h4><code>{shape}</code><p>{text}</p>{body}
      </div>
    </div>
    <div className="lab-controls txa-cut" role="group" aria-label="做手术">
      <span>动手术</span>
      {([['res', '剪断残差'], ['attn', '关掉注意力'], ['ffn', '关掉前馈']] as const).map(([k, n]) => <button key={k} className="lab-btn" aria-pressed={cut[k]} onClick={() => setCut({ ...cut, [k]: !cut[k] })}>{n}</button>)}
      {T < CTX && VOCAB[ids[T - 1]] !== '。' && <button className="lab-btn" onClick={() => { const n = best(lens(P, run.final[T - 1])).i; setIds([...ids, n]); setPos(T) }}>接上「{best(lens(P, run.final[T - 1])).w}」继续写</button>}
      {T > enc(SCENES[scene].f(pet)).length && <button className="lab-btn" onClick={() => reset(pet, scene)}>擦掉续写</button>}
    </div>
    <p className="txa-say" aria-live="polite">{verdict}</p>
    <div className="txa-size">
      <div className="lab-controls">{seg([1, 2, 3], L, setL, '层')}{seg([1, 2, 4], H, setH, '头')}</div>
      <div className="txa-total"><b>{human(total)}</b> 个参数<span role="group" aria-label="代入哪个模型">{MODELS.map((m, n) => <button key={n} aria-pressed={big === n} onClick={() => setBig(n)}>{m.n}</button>)}</span></div>
      <div className="txa-stack" role="img" aria-label={pn.map((n, k) => `${n} ${pc(parts[k] / total)}`).join('，')}>{parts.map((v, k) => <i key={k} style={{ flexGrow: v / total, background: pcx[k] }} />)}</div>
      <ul className="txa-legend">{pn.map((n, k) => <li key={n}><i style={{ background: pcx[k] }} />{n} {pc(parts[k] / total)}</li>)}</ul>
      <p className="lab-hint">{big ? `代入 ${M0.n} 的尺寸：${M0.l} 层、${M0.h} 头、宽 ${M0.d}。结构和上面这只小虫子一样，只是大了 ${human(Math.round(total / ((NV + CTX) * D + L * (4 * D * D + 2 * D * FF + FF) + (2 * L + 1) * D)))}倍。` : '加一层，参数就多一份；换头数，参数一个不变，因为头只是把同样宽的向量切成几份各看各的。九种搭配都单独训练过。'}</p>
    </div>
  </LabFrame>
}

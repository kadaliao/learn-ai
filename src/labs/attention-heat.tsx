// 注意力之眼：特征向量与 W_Q、W_K 是手工写的示意，QKᵀ/√d → softmax → 加权平均全部现算。
import { useEffect, useMemo, useRef, useState } from 'react'
import { C, gauss, LabFrame, reducedMotion, rng, Slider, useCanvas, useLoop } from './kit'
import './attention-heat.css'

const FONT = '"Noto Sans SC Variable","PingFang SC",sans-serif'
type Feat = Record<string, number>
// 词 → 语义特征（示意）。on 是每个词都有的常数方向。
const LEX: Record<string, Feat> = {
  始: { bos: 1 }, 小猫: { n: 1, anim: 1 }, 小狗: { n: 1, anim: 1 }, 桌子: { n: 1, tall: 1 }, 蛋糕: { n: 1 }, 奖杯: { n: 1, item: 1 }, 箱子: { n: 1, cont: 1 },
  跳上: { v: 1 }, 塞不进: { v: 1 }, 画画: { v: 1 }, 偷吃: { v: 1 }, 没: { adv: 1 }, 又: { adv: 1 }, 会: { adv: 1 }, 昨天: { adv: 1 }, 因为: {}, 了: {}, 的: {}, 那只: { det: 1 }, 太: { deg: 1 },
  它: { pron: 1 }, 累: { adj: 1, needAnim: 1 }, 高: { adj: 1, needTall: 1 }, 大: { adj: 1, needItem: 1 }, 小: { adj: 1, needCont: 1 },
}
const FEATS = ['on', 'bos', 'n', 'anim', 'tall', 'item', 'cont', 'v', 'adv', 'det', 'deg', 'pron', 'adj', 'needAnim', 'needTall', 'needItem', 'needCont']
// Q/K 空间的 8 个方向
const DIMS = ['名词', '开头', '会累的活物', '有高度的东西', '要被装的东西', '装东西的容器', '动作', '形容词']
type Sparse = [string, number, number][]
const SENTS = [
  { w: ['始', '小猫', '没', '跳上', '桌子', '因为', '它', '太', '*', '了'], alt: ['累', '高'], pick: 6 },
  { w: ['始', '奖杯', '塞不进', '箱子', '因为', '它', '太', '*', '了'], alt: ['大', '小'], pick: 5 },
  { w: ['始', '昨天', '会', '画画', '的', '那只', '小狗', '又', '偷吃', '了', '蛋糕'], alt: [], pick: 8 },
]
const OM = [0.3, 0.7, 1.3, 2.1]
const softmax = (a: number[]) => { const m = Math.max(...a), e = a.map(v => Math.exp(v - m)), z = e.reduce((s, v) => s + v, 0); return e.map(v => v / z) }
const proj = (x: number[], W: Sparse) => { const o = Array(8).fill(0); for (const [f, d, w] of W) o[d] += x[FEATS.indexOf(f)] * w; return o as number[] }
const dot = (a: number[], b: number[]) => a.reduce((s, v, i) => s + v * b[i], 0)

const NEED: Sparse = [['needAnim', 2, 8], ['needTall', 3, 8], ['needItem', 4, 8], ['needCont', 5, 8]]
const COREF = {
  Q: [['on', 1, 3], ['pron', 1, -3], ['adj', 1, -3], ['pron', 0, 3], ...NEED] as Sparse,
  K: [['bos', 1, 3], ['n', 0, 2], ['anim', 2, 1], ['tall', 3, 1], ['item', 4, 1], ['cont', 5, 1]] as Sparse,
}
const GRAM = {
  Q: [['on', 1, 3], ['v', 1, -3], ['n', 1, -3], ['adv', 1, -3], ['det', 1, -3], ['deg', 1, -3], ['pron', 1, -3], ['adj', 1, -3], ['v', 0, 3], ['v', 2, 1.5], ['n', 6, 3], ['adv', 6, 3], ['det', 0, 3], ['deg', 7, 3], ['adj', 0, 3], ['pron', 7, 3]] as Sparse,
  K: [['bos', 1, 3], ['n', 0, 3], ['pron', 0, 4], ['anim', 2, 1], ['v', 6, 3], ['adj', 7, 3]] as Sparse,
}
const HEADS = [
  { n: '指代头', c: C.yellow, d: '代词找它说的是谁' },
  { n: '前一个词头', c: C.cyan, d: '只看位置，不看意思' },
  { n: '语法头', c: C.green, d: '动词找主语和宾语' },
  { n: '没训练的头', c: C.pink, d: '矩阵是随机数' },
]

function compute(toks: string[], head: number, tau: number, causal: boolean, seed: number) {
  const N = toks.length, x = toks.map(t => FEATS.map(f => f === 'on' ? 1 : LEX[t][f] ?? 0))
  const att = (q: number[][], k: number[][], t: number) => q.map((qi, i) => { const raw = k.map(kj => dot(qi, kj)), s = raw.map(r => r / Math.sqrt(8) / t), p = softmax(s.filter((_, j) => !causal || j <= i)); return { raw, s, p: raw.map((_, j) => p[j] ?? 0) } })
  // 第 1 层：代词先去看形容词，把“需要什么样的主语”抄回来
  const q1 = x.map(v => proj(v, [['on', 1, 3], ['pron', 1, -3], ['pron', 7, 3]])), k1 = x.map(v => proj(v, [['bos', 1, 5], ['adj', 7, 5]]))
  const a1 = att(q1, k1, 1), hint = FEATS.map(f => f.startsWith('need'))
  const h = x.map((v, i) => v.map((a, f) => hint[f] ? a + a1[i].p.reduce((s, w, j) => s + w * x[j][f], 0) : a))
  let q: number[][], k: number[][]
  if (head === 1) { // 位置编码：把查询旋转一格
    const pe = (p: number) => OM.flatMap(o => [Math.cos(o * p), Math.sin(o * p)]).map(v => v * 2.05)
    q = x.map((_, i) => pe(i - 1)); k = x.map((_, i) => pe(i))
  } else if (head === 3) {
    const r = rng(seed), W = () => FEATS.map(() => Array.from({ length: 8 }, () => gauss(r) * 1.1)), a = W(), b = W(), m = (v: number[], w: number[][]) => Array.from({ length: 8 }, (_, d) => v.reduce((s, z, f) => s + z * w[f][d], 0))
    q = h.map(v => m(v, a)); k = h.map(v => m(v, b))
  } else { const H = head ? GRAM : COREF; q = h.map(v => proj(v, H.Q)); k = h.map(v => proj(v, H.K)) }
  return { N, q, k, rows: att(q, k, tau) }
}
const pc = (p: number) => p > .995 ? '100%' : p < .005 ? '0%' : Math.round(p * 100) + '%'

export default function AttentionHeat() {
  const [sent, setSent] = useState(0), [alt, setAlt] = useState(0), [head, setHead] = useState(0)
  const [lt, setLt] = useState(0), [causal, setCausal] = useState(false), [seed, setSeed] = useState(3)
  const [pin, setPin] = useState(6), [hov, setHov] = useState<number | null>(null)
  const S = SENTS[sent], toks = useMemo(() => S.w.map(w => w === '*' ? S.alt[alt] : w), [S, alt])
  const tau = 2 ** lt, sel = Math.min(hov ?? pin, toks.length - 1)
  const R = useMemo(() => compute(toks, head, tau, causal, seed), [toks, head, tau, causal, seed])
  const row = R.rows[sel], N = R.N, still = useRef(reducedMotion()).current
  const W = useRef<number[][]>([]), foc = useRef<number[]>([]), time = useRef(0)
  if (W.current.length !== N) { W.current = R.rows.map(r => [...r.p]); foc.current = toks.map((_, i) => i === sel ? 1 : 0) }
  const wrap = useRef<HTMLDivElement>(null), rowEl = useRef<HTMLDivElement>(null)
  const col = HEADS[head].c

  const arcs = useCanvas(w => Math.min(210, Math.max(140, w * .36)), (c, _w, h) => {
    const b = rowEl.current ? [...rowEl.current.children] as HTMLElement[] : []
    if (b.length !== N) return
    const xs = b.map(e => e.offsetLeft + e.offsetWidth / 2), base = h - 20, span = xs[N - 1] - xs[0]
    c.lineCap = 'round'
    for (let i = 0; i < N; i++) {
      const f = foc.current[i]
      for (let j = 0; j < N; j++) {
        const p = W.current[i][j]; if (p < .02) continue
        const a = .1 * p * (p > .2 ? 1 : 0) + f * (.12 + .88 * p); if (a < .02) continue
        const x0 = xs[j], x1 = xs[i], self = i === j, H = self ? 26 : 22 + (base - 40) * Math.pow(Math.abs(x1 - x0) / span, .75) * 1.25
        c.strokeStyle = f > .3 ? col : C.haze; c.globalAlpha = a; c.lineWidth = .7 + p * 6 * (.25 + .75 * f)
        const c0 = self ? x0 - 15 : x0, c1 = self ? x1 + 15 : x1
        c.beginPath(); c.moveTo(x0, base); c.bezierCurveTo(c0, base - H, c1, base - H, x1, base); c.stroke()
        if (f > .5 && p > .04) {
          const dots = still ? [.5] : [0, 1 / 3, 2 / 3].map(o => (time.current * .45 + o) % 1)
          for (const t of dots) { const u = 1 - t, bx = u ** 3 * x0 + 3 * u * u * t * c0 + 3 * u * t * t * c1 + t ** 3 * x1, by = base - H * 3 * t * u; c.globalAlpha = f * Math.min(1, .35 + p); c.fillStyle = C.glow; c.beginPath(); c.arc(bx, by, 1 + p * 3, 0, 7); c.fill() }
        }
      }
    }
    c.textAlign = 'center'; c.textBaseline = 'middle'
    for (let j = 0; j < N; j++) {
      const p = foc.current.reduce((s, f, i) => s + f * W.current[i][j], 0)
      c.globalAlpha = Math.max(.35, Math.min(1, p * 2)); c.fillStyle = p > .15 ? col : C.haze; c.font = `${p > .15 ? 600 : 400} ${span < 330 ? 10 : 12}px ${FONT}`
      c.fillText(causal && j > sel ? '×' : pc(p), xs[j], h - 8)
    }
    c.globalAlpha = 1
  }, [R, sel, still])

  const geo = useRef({ L: 38, T: 22, s: 20 })
  const heat = useCanvas(w => Math.min(w, 330) - 14, (c, w) => {
    const size = Math.min(w, 330) - 2, L = 42, T = 24, s = (size - L) / N; geo.current = { L, T, s }
    c.font = `${N > 10 ? 10.5 : 11.5}px ${FONT}`; c.textBaseline = 'middle'
    for (let i = 0; i < N; i++) {
      c.globalAlpha = 1; c.fillStyle = i === sel ? C.glow : C.haze; c.textAlign = 'right'; c.fillText(toks[i], L - 6, T + (i + .5) * s * .95)
      c.textAlign = 'center'; c.fillStyle = C.haze; c.fillText(toks[i][0], L + (i + .5) * s, T - 10)
      for (let j = 0; j < N; j++) {
        const x = L + j * s, y = T + i * s * .95, off = causal && j > i
        c.globalAlpha = 1; c.fillStyle = C.field; c.beginPath(); c.roundRect(x + 1, y + 1, s - 2, s * .95 - 2, 3); c.fill()
        if (off) { c.strokeStyle = C.line; c.lineWidth = 1; c.beginPath(); c.moveTo(x + 5, y + s * .95 - 5); c.lineTo(x + s - 5, y + 5); c.stroke() }
        else { c.globalAlpha = Math.pow(W.current[i][j], .7); c.fillStyle = col; c.fill() }
      }
    }
    c.globalAlpha = 1; c.strokeStyle = C.glow; c.lineWidth = 1.5; c.beginPath(); c.roundRect(L - .5, T + sel * s * .95 - .5, s * N + 1, s * .95 + 1, 4); c.stroke()
  }, [R, sel])

  useLoop(dt => {
    time.current += dt; const k = still ? 1 : 1 - Math.exp(-dt * 9); let d = 0
    W.current.forEach((r, i) => r.forEach((v, j) => { const e = (R.rows[i]?.p[j] ?? 0) - v; d += Math.abs(e); r[j] += e * k }))
    foc.current = foc.current.map((v, i) => { const e = (i === sel ? 1 : 0) - v; d += Math.abs(e); return v + e * k })
    if (!still) arcs.repaint(); else if (d > 1e-4) arcs.repaint()
    if (d > 1e-3) heat.repaint()
  }, true, wrap)
  useEffect(() => { document.fonts?.ready.then(() => { arcs.repaint(); heat.repaint() }) }, [])

  const order = row.p.map((p, j) => ({ p, j })).sort((a, b) => b.p - a.p), eff = Math.exp(-row.p.reduce((s, p) => s + (p > 0 ? p * Math.log(p) : 0), 0))
  const me = toks[sel], top = order[0], tn = toks[top.j]
  const seek = R.q[sel].map((v, d) => ({ v, d })).filter(a => a.v > 1.2).map(a => DIMS[a.d])
  const asks = head === 1 ? '我前面那一位是谁？' : head === 3 ? '（一串随机数，没有含义）' : seek[0] === '开头' || !seek.length ? '没什么要找的，先把目光停在开头。' : `我找${seek.slice(0, 2).join('，最好是')}。`
  const isPron = me === '它' && head === 0, adj = toks.find(t => LEX[t].adj)
  let say: string
  if (isPron && causal) say = `遮住后文，「它」还没读到「${adj}」，只好在${toks.filter(t => LEX[t].n).map(t => `「${t}」`).join('和')}之间各押一半。GPT 这类只看前文的模型，就要等读到后面的词才能弄清楚。`
  else if (lt >= 1.5) say = `温度太高，分数差距被压平了。「${me}」相当于同时看着 ${eff.toFixed(1)} 个词，谁都看，等于谁都没看清。`
  else if (lt <= -1.5) say = `温度很低，赢家通吃，「${me}」几乎把全部注意力给了「${tn}」。训练时这样会让梯度变得很小，所以公式里要除以 √d。`
  else if (isPron) say = `「它」把 ${pc(top.p)} 的注意力给了「${tn}」，因为后面说的是「${adj}」。把「${adj}」换成「${S.alt[1 - alt]}」，别的字都不动，再看它指向谁。`
  else if (head === 1) say = sel ? `每个词都盯着自己左边那位，「${me}」看「${tn}」。换哪句话都一样，这个头只认位置。` : '开头前面没有词，它只能看看身边。'
  else if (head === 3) say = `随机矩阵也会算出一张像模像样的热力图，「${me}」最看「${tn}」，但毫无道理。注意力看哪里，全靠训练。`
  else if (tn === '始') say = `「${me}」在这个头里没什么可找的，就把 ${pc(top.p)} 的注意力停在句首。真实的大模型也常这样做，叫“注意力汇”。`
  else if (head === 0) say = `「${me}」在找谁配得上这个形容，最看「${tn}」（${pc(top.p)}）。点一下「它」试试。`
  else if (me === '画画') say = '「画画」找到了「小狗」，可是连「蛋糕」也一起抓来了。这个手写的头只认“动词配名词”，不懂蛋糕不是画出来的。真实模型靠很多层、很多头来补这种漏洞。'
  else say = `「${me}」主要在看${order.filter(o => o.p > .18).slice(0, 3).map(o => `「${toks[o.j]}」`).join('和')}。${LEX[me].v ? '动词把做事的和被做的都找齐了' : '隔着几个词也能一步连上'}，中间插多少字都不碍事。`
  const mx = Math.max(...row.s.map((v, j) => causal && j > sel ? -9 : v))

  return <LabFrame title="注意力之眼" hint="点一个词，它就是提问的人（Query）。弧线越粗，说明它越看重弧线那头的词；光点把那头的内容搬回来。词的特征和各个头的矩阵是手工写的示意，分数、softmax 都是现算的。">
    <div className="ath-bar" role="group" aria-label="换一句话">
      {SENTS.map((s, n) => <button key={n} className="lab-btn" aria-pressed={n === sent} onClick={() => { setSent(n); setAlt(0); setPin(s.pick); if (n === 2) setHead(2); else if (sent === 2) setHead(0) }}>{['猫和桌子', '奖杯和箱子', '小狗偷吃'][n]}</button>)}
      {S.alt.length > 0 && <span className="ath-swap">因为它太<button onClick={() => setAlt(1 - alt)} aria-label={`把${S.alt[alt]}换成${S.alt[1 - alt]}`}><b>{S.alt[alt]}</b><s>{S.alt[1 - alt]}</s></button>了</span>}
    </div>
    <div ref={wrap} className="ath-scope">
      <canvas ref={arcs.ref} style={{ touchAction: 'pan-y' }} role="img" aria-label={say} />
      <div className="ath-toks" ref={rowEl} onPointerLeave={() => setHov(null)}>
        {toks.map((t, i) => <button key={i} className={t === '始' ? 'ath-bos' : ''} aria-pressed={i === pin} style={i === sel ? { color: col } : undefined}
          onPointerEnter={e => e.pointerType === 'mouse' && setHov(i)} onClick={() => { setPin(i); setHov(null) }}>{t}</button>)}
      </div>
    </div>
    <p className="ath-say" style={{ borderColor: col }} aria-live="polite">{say}</p>
    <div className="ath-bar" role="group" aria-label="换一个注意力头">
      {HEADS.map((h, n) => <button key={n} className="lab-btn" aria-pressed={n === head} style={n === head ? { background: h.c } : undefined} onClick={() => n === 3 && head === 3 ? setSeed(seed + 1) : setHead(n)}>{n === 3 && head === 3 ? '再随机一次' : h.n}</button>)}
      <small>{HEADS[head].d}</small>
    </div>
    <div className="ath-two">
      <div className="ath-heat">
        <canvas ref={heat.ref} style={{ touchAction: 'pan-y', cursor: 'pointer' }} role="img" aria-label="注意力矩阵，每行一个提问的词，每列一个被看的词"
          onPointerMove={e => { if (e.pointerType !== 'mouse') return; const g = geo.current, i = Math.floor((e.nativeEvent.offsetY - g.T) / g.s / .95); setHov(i >= 0 && i < N ? i : null) }} onPointerLeave={() => setHov(null)}
          onClick={e => { const g = geo.current, i = Math.floor((e.nativeEvent.offsetY - g.T) / g.s / .95); if (i >= 0 && i < N) setPin(i) }} />
        <p>每行是一个词的目光，加起来是 100%</p>
      </div>
      <div className="ath-calc">
        <p>「{me}」问：<em style={{ color: col }}>{asks}</em></p>
        <table><thead><tr><th>词</th><th>Q·K</th><th>÷√8{lt ? '÷τ' : ''}</th><th>softmax</th></tr></thead>
          <tbody>{toks.map((t, j) => { const off = causal && j > sel; return <tr key={j} className={off ? 'ath-off' : ''}><td>{t}</td><td>{off ? '−∞' : row.raw[j].toFixed(1)}</td><td>{off ? '−∞' : row.s[j].toFixed(2)}</td><td><i><b style={{ width: `${row.p[j] * 100}%`, background: col, opacity: !off && row.s[j] === mx ? 1 : .65 }} /></i><span>{pc(row.p[j])}</span></td></tr> })}</tbody></table>
        <p>新的「{me}」= {order.filter(o => o.p > .03).slice(0, 3).map(o => `${o.p.toFixed(2)} × ${toks[o.j]}`).join(' + ')}{order.filter(o => o.p > .005).length > 3 ? ' + 零头' : ''}</p>
      </div>
    </div>
    <div className="lab-controls">
      <Slider label="温度 τ" min={-3} max={3} step={.25} value={lt} onChange={setLt} format={() => tau.toFixed(2)} />
      <button className="lab-btn" aria-pressed={causal} onClick={() => setCausal(!causal)}>遮住后文（GPT 的看法）</button>
      <span className="ath-eff">相当于在看 <b>{eff.toFixed(1)}</b> 个词</span>
    </div>
  </LabFrame>
}

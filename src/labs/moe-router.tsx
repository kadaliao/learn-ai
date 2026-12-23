// 专家调度台：一个真的在用梯度下降训练的小型 MoE。路由器 softmax + top-k，均衡损失用 Switch Transformer 的形式。
import { useMemo, useRef, useState } from 'react'
import { C, gauss, LabFrame, reducedMotion, rng, Slider, useCanvas, useLoop } from './kit'
import './moe-router.css'

const DM = 8, B = 32, LR = .08
const TYPES = [
  { n: '代码', c: C.cyan, w: ['def', 'for', 'null', '{ }', 'git'] }, { n: '数学', c: C.yellow, w: ['π', '√2', '积分', '质数', '∑'] }, { n: '古诗', c: C.pink, w: ['明月', '孤舟', '落花', '长亭'] },
  { n: '英文', c: C.green, w: ['the', 'moon', 'very', 'cat'] }, { n: '菜谱', c: C.orange, w: ['葱花', '小火', '少许', '焯水'] }, { n: '标点', c: C.haze, w: ['，', '。', '？', '……'] },
]
const TY = TYPES.length
function make(N: number, seed: number) {
  const r = rng(seed), vec = (s: number) => Array.from({ length: DM }, () => gauss(r) * s)
  return { N, r, cen: TYPES.map((_, t) => vec(.15).map((v, d) => v + (d === t ? 1.6 : 0))), tgt: TYPES.map(() => vec(1)), W: Array.from({ length: N }, () => vec(.1)), b: Array.from({ length: N }, (_, i) => i === 2 ? 1.2 : gauss(r) * .2), m: Array.from({ length: N }, () => vec(.3)), f: Array<number>(N).fill(1 / N), mix: Array.from({ length: N }, () => Array<number>(TY).fill(0)), loss: 0, t: 0 }
}
type Net = ReturnType<typeof make>
const route = (s: Net, x: number[], k: number) => { const l = s.W.map((w, e) => w.reduce((a, v, d) => a + v * x[d], s.b[e])), mx = Math.max(...l), ex = l.map(v => Math.exp(v - mx)), z = ex.reduce((a, b) => a + b), p = ex.map(v => v / z); return { p, top: p.map((_, i) => i).sort((a, b) => p[b] - p[a]).slice(0, k) } }
const token = (s: Net, r: () => number) => { const t = Math.floor(r() * TY); return { t, x: s.cen[t].map(v => v + gauss(r) * .3) } }
/** 一步 SGD：输出 Σ_topk p_e·m_e 逼近目标；λ·N·Σ f_e·P_e 是负载均衡损失。没被选中的专家拿不到主损失的梯度。 */
function train(s: Net, k: number, lam: number) {
  const { N } = s, gW = s.W.map(() => Array<number>(DM).fill(0)), gb = Array<number>(N).fill(0), gm = s.W.map(() => Array<number>(DM).fill(0)), cnt = Array<number>(N).fill(0), mix = s.W.map(() => Array<number>(TY).fill(0)); let L = 0
  for (let q = 0; q < B; q++) {
    const { t, x } = token(s, s.r), { p, top } = route(s, x, k), g = x.map((_, d) => 2 * (top.reduce((a, e) => a + p[e] * s.m[e][d], 0) - s.tgt[t][d]))
    L += g.reduce((a, v) => a + v * v / 4, 0) / B
    const dg = s.m.map(m => m.reduce((a, v, d) => a + v * g[d], 0)), fp = p.reduce((a, v, e) => a + v * s.f[e], 0), S = top.reduce((a, e) => a + p[e] * dg[e], 0)
    for (let j = 0; j < N; j++) { const gl = ((top.includes(j) ? p[j] * dg[j] : 0) - p[j] * S + lam * N * p[j] * (s.f[j] - fp)) / B; gb[j] += gl; for (let d = 0; d < DM; d++) gW[j][d] += gl * x[d] }
    top.forEach(e => { cnt[e]++; mix[e][t]++; for (let d = 0; d < DM; d++) gm[e][d] += p[e] * g[d] / B })
  }
  for (let j = 0; j < N; j++) { s.b[j] -= LR * gb[j]; for (let d = 0; d < DM; d++) { s.W[j][d] -= LR * gW[j][d]; s.m[j][d] -= LR * 2 * gm[j][d] } s.f[j] = .85 * s.f[j] + .15 * cnt[j] / (B * k); for (let t = 0; t < TY; t++) s.mix[j][t] = .9 * s.mix[j][t] + .1 * mix[j][t] }
  s.loss = s.t ? .95 * s.loss + .05 * L : L; s.t++
}
type Fly = { w: string; t: number; top: number[]; p: number[]; a: number; x: number }

export default function MoeRouter() {
  const [N, setN] = useState(8), [k, setK] = useState(2), [bal, setBal] = useState(false), [run, setRun] = useState(true), [seed, setSeed] = useState(3), [, tick] = useState(0)
  const still = useRef(reducedMotion()).current
  const s = useMemo(() => { const m = make(N, seed); for (let i = 0; i < (still ? 400 : 60); i++) train(m, Math.min(k, N), 0); return m }, [N, seed])
  const fl = useRef<Fly[]>([]), clock = useRef({ sp: 0, tr: 0, ui: 0 }), wrap = useRef<HTMLDivElement>(null), fr = useRef(rng(8)), pulse = useRef<number[]>([])
  const kk = Math.min(k, N)
  const cv = useCanvas(w => w < 420 ? 320 : 340, (c, w, h) => {
    c.fillStyle = C.field; c.beginPath(); c.roundRect(0, 0, w, h, [4, 20, 4, 20]); c.fill(); c.save(); c.clip()
    const dye = getComputedStyle(c.canvas).getPropertyValue('--dye').trim() || C.violet
    const rx = w / 2, ry = 104, cols = N, step = w / cols, ey = (i: number) => h - 92 + (N > 8 ? (i % 2 ? 22 : -22) : (i % 2 ? 10 : -10)), ex = (i: number) => (i + .5) * step, avg = 1 / N, R = (i: number) => Math.min(step * (N > 8 ? .85 : .5) - 2, (N > 8 ? 13 : 20) * Math.sqrt(.12 + s.f[i] / avg * .8))
    c.lineCap = 'round'; c.font = '13px "Noto Sans SC Variable","PingFang SC",sans-serif'; c.textAlign = 'center'; c.textBaseline = 'middle'
    for (let i = 0; i < N; i++) { const x = ex(i), y = ey(i), q = s.f[i]; c.strokeStyle = C.line; c.globalAlpha = .5 + Math.min(.5, q * 3); c.lineWidth = .8 + q * 14; c.beginPath(); c.moveTo(rx, ry); c.bezierCurveTo(rx, ry + 60, x, y - 90, x, y - R(i)); c.stroke() }
    c.globalAlpha = 1
    for (let i = 0; i < N; i++) { // 专家：越忙细胞越大，内部是它吃进去的内容构成
      const x = ex(i), y = ey(i), r = R(i), tot = s.mix[i].reduce((a, b) => a + b, 0), over = s.f[i] / avg, idle = over < .1
      if (idle) { c.setLineDash([3, 4]); c.strokeStyle = C.mist; c.lineWidth = 1; c.beginPath(); c.arc(x, y, r, 0, 7); c.stroke(); c.setLineDash([]) }
      else { let a = -Math.PI / 2; s.mix[i].forEach((v, t) => { const e = a + v / tot * Math.PI * 2; c.fillStyle = TYPES[t].c; c.globalAlpha = .85; c.beginPath(); c.moveTo(x, y); c.arc(x, y, r, a, e); c.fill(); a = e }); c.globalAlpha = 1; c.fillStyle = C.field; c.beginPath(); c.arc(x, y, r * .5, 0, 7); c.fill()
        const pu = pulse.current[i] ?? 0; if (over > 2 || pu > .02) { c.strokeStyle = over > 2 ? C.pink : C.glow; c.globalAlpha = over > 2 ? .9 : pu; c.lineWidth = 1.5; c.beginPath(); c.arc(x, y, r + 4 + pu * 4, 0, 7); c.stroke(); c.globalAlpha = 1 } }
      if (step > 26 || i % 2 === 0 || N <= 8) { c.fillStyle = over > 2 ? C.pink : idle ? C.mist : C.haze; c.font = `${step < 34 ? 10 : 12}px "Noto Sans SC Variable",sans-serif`; c.fillText(idle ? '闲' : Math.round(s.f[i] * 100) + '%', x, h - (N > 8 ? 12 : 22)) }
    }
    c.fillStyle = C.panel; c.strokeStyle = dye; c.lineWidth = 2; c.beginPath(); for (let a = 0; a <= 48; a++) { const q = a / 48 * Math.PI * 2, r = 30 + 3 * Math.sin(q * 5 + 1); c.lineTo(rx + r * 1.25 * Math.cos(q), ry + r * .8 * Math.sin(q)) } c.fill(); c.stroke(); c.fillStyle = C.glow; c.font = '13px "Noto Sans SC Variable","PingFang SC",sans-serif'; c.fillText('路由器', rx, ry)
    for (const q of fl.current) {
      const col = TYPES[q.t].c
      if (q.a < 1) { const e = q.a, x = q.x * w * (1 - e) + rx * e, y = 18 + (ry - 44) * e * e; c.globalAlpha = Math.min(1, e * 5) * (e > .85 ? (1 - e) * 6.6 : 1); c.font = '500 14px "Noto Sans SC Variable","PingFang SC",sans-serif'; c.fillStyle = col; c.fillText(q.w, x, y) }
      else { const t = Math.min(1, q.a - 1), u = 1 - t; q.top.forEach(i => { const x = ex(i), y = ey(i) - R(i), bx = u ** 3 * rx + 3 * u * u * t * rx + 3 * u * t * t * x + t ** 3 * x, by = u ** 3 * ry + 3 * u * u * t * (ry + 60) + 3 * u * t * t * (y - 90 + R(i)) + t ** 3 * y; c.globalAlpha = 1; c.fillStyle = col; c.beginPath(); c.arc(bx, by, 2 + 5 * Math.sqrt(q.p[i]), 0, 7); c.fill() }) }
      c.globalAlpha = 1
    }
    c.restore()
  }, [s, k, bal])
  useLoop(dt => {
    const c = clock.current; c.tr += dt; c.ui += dt; c.sp += dt
    while (c.tr > .04) { c.tr -= .04; train(s, kk, bal ? 1 : 0) }
    if (!still) {
      if (c.sp > .2) { c.sp = 0; const q = token(s, fr.current), r = route(s, q.x, kk), W = TYPES[q.t].w; fl.current.push({ w: W[Math.floor(fr.current() * W.length)], t: q.t, ...r, a: 0, x: .08 + .84 * fr.current() }) }
      pulse.current = Array.from({ length: N }, (_, i) => (pulse.current[i] ?? 0) * Math.exp(-dt * 6))
      fl.current = fl.current.filter(q => { q.a += dt * 1.25; if (q.a >= 2) q.top.forEach(i => { pulse.current[i] = 1 }); return q.a < 2 && q.top.every(i => i < N) })
      cv.repaint()
    }
    if (c.ui > .3) { c.ui = 0; tick(n => n + 1); if (still) cv.repaint() }
  }, run, wrap)
  const mx = Math.max(...s.f) * N, idle = s.f.filter(v => v * N < .1).length, busy = s.f.indexOf(Math.max(...s.f))
  const tot = s.mix[busy].reduce((a, b) => a + b, 0) || 1, spec = s.mix.map((m, i) => { const z = m.reduce((a, b) => a + b, 0); const j = m.indexOf(Math.max(...m)); return { i, j, p: z > .5 ? m[j] / z : 0 } }).sort((a, b) => b.p - a.p)[0]
  // Mixtral 8×7B 的公开尺寸：共 46.7B，每个 token 激活 12.9B（top-2 / 8）→ 每位专家约 5.63B，共享约 1.63B
  const EX = 5.633, SH = 1.633, all = SH + N * EX, act = SH + kk * EX
  const say = !bal && idle ? `一共 ${N} 位专家，${idle} 位没活干。有一位专家开局多了点偏爱，越常被选中就学得越快，越快又越常被选中。最忙的那位什么都接，结果哪样都不精。`
    : !bal ? `没人管的时候，最忙的专家扛着平均值 ${mx.toFixed(1)} 倍的活。继续看，闲着的专家没被选中就没有梯度，很难自己翻身。`
      : mx > 2 ? '均衡损失刚打开，它专挑拥挤的专家加价，路由器正在学着把词分给别人。再等几秒。'
        : `活儿摊开了，最忙的也只有平均的 ${mx.toFixed(1)} 倍，误差降到 ${s.loss.toFixed(2)}。分工是自己长出来的：现在有位专家 ${Math.round(spec.p * 100)}% 的活都是「${TYPES[spec.j].n}」。`
  return <LabFrame title="专家调度台" hint="每个词进来，路由器只叫醒最合适的几位专家，其余的继续睡。这个小模型正在你眼前训练：细胞越大越忙，里面的颜色是它接到的词类。六类词是人工造的数据，梯度是真的。">
    <div ref={wrap}><canvas ref={cv.ref} style={{ touchAction: 'pan-y' }} role="img" aria-label={say} /></div>
    <ul className="moe-key">{TYPES.map(t => <li key={t.n}><i style={{ background: t.c }} />{t.n}</li>)}</ul>
    <p className="moe-say" aria-live="off">{say}</p>
    <div className="lab-controls">
      <button className={`lab-btn${bal ? '' : ' primary'}`} aria-pressed={bal} onClick={() => setBal(!bal)}>{bal ? '均衡损失：开' : '打开均衡损失'}</button>
      <button className="lab-btn" onClick={() => setRun(!run)}>{run ? '暂停' : '继续训练'}</button>
      <button className="lab-btn" onClick={() => { fl.current = []; setBal(false); setSeed(seed + 1) }}>换一批新专家</button>
      <Slider label="每个词叫醒几位（top-k）" min={1} max={4} value={k} onChange={setK} />
      <Slider label="专家总数" min={4} max={16} step={4} value={N} onChange={v => { fl.current = []; setN(v) }} />
    </div>
    <div className="lab-readout"><span>训练步数<b>{s.t}</b></span><span>任务误差<b>{s.loss.toFixed(2)}</b></span><span>最忙是平均的<b>{mx.toFixed(1)} 倍</b></span><span>闲置<b>{idle} 位</b></span></div>
    <div className="moe-size"><div role="img" aria-label={`激活 ${Math.round(act / all * 100)}%`}><i style={{ flex: SH }} className="moe-on" />{Array.from({ length: N }, (_, i) => <i key={i} style={{ flex: EX }} className={i < kk ? 'moe-on' : ''} />)}</div>
      <p>按 Mixtral 8×7B 的单个专家大小折算，总共 <b>{(all * 10).toFixed(0)} 亿</b>参数，每个词只用到 <b>{(act * 10).toFixed(0)} 亿</b>，占 <b>{Math.round(act / all * 100)}%</b>。{N === 8 && kk === 2 ? '这正是它的真实配置。' : ''}专家忙闲不均时，整批要等最忙的那位，省下的时间又赔回去了。</p></div>
  </LabFrame>
}

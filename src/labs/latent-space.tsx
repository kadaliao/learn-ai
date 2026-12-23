// 潜空间漫步：编码位置与解码器都是手工示意。解码 = 对训练样本做核回归，远离样本的地方会胡乱猜。
import { useMemo, useRef, useState } from 'react'
import { C, gauss, LabFrame, reducedMotion, rng, Slider, useCanvas, useLoop } from './kit'
import './latent-space.css'

// 脸参数：耳长 耳尖 耳距 脸宽 脸高 眼大 嘴角 胡须 天线 | r g b
const KIND = [
  { n: '猫', a: -2.45, p: [.5, 1, .62, 1, .86, .15, .5, 1, 0, 255, 157, 69] },
  { n: '兔', a: -.95, p: [1.25, .35, .34, .8, .95, .13, .3, .3, 0, 255, 120, 160] },
  { n: '熊', a: .35, p: [.34, 0, .78, 1.08, .95, .09, -.1, 0, 0, 255, 214, 100] },
  { n: '机器人', a: 1.55, p: [.12, 0, .95, 1, .8, .22, 0, 0, 1, 92, 200, 255] },
  { n: '幽灵', a: 2.85, p: [0, 0, .5, .78, 1.12, .2, -.6, 0, 0, 177, 140, 255] },
]
const RAW = [3.0, 2.5, 2.9, 2.6, 3.0], PER = 42, NP = 12, R = 3.6
type P2 = [number, number]
const DATA = (() => { const r = rng(21); return KIND.flatMap((k, i) => Array.from({ length: PER }, () => { const u = gauss(r), v = gauss(r), p = k.p.slice(); p[6] += u * .35; p[5] *= 1 + v * .22; p[0] *= 1 + v * .12; p[3] *= 1 + u * .06; return { i, u, v, p } })) })()
const place = (b: number): P2[] => DATA.map(d => { const rad = RAW[d.i] + (1.12 - RAW[d.i]) * b, s = .2 + .36 * b, a = KIND[d.i].a; return [rad * Math.cos(a) + s * d.u, rad * Math.sin(a) + s * d.v] })
function decode(z: P2, pos: P2[], b: number) {
  const h = .28 + .1 * b, d2 = pos.map(p => ((p[0] - z[0]) ** 2 + (p[1] - z[1]) ** 2) / (2 * h * h)), m = Math.min(...d2), out = Array(NP).fill(0) as number[], share = [0, 0, 0, 0, 0]
  let W = 0; DATA.forEach((d, k) => { const w = Math.exp(m - d2[k]); W += w; share[d.i] += w; for (let j = 0; j < NP; j++) out[j] += w * d.p[j] })
  const dens = d2.reduce((s, v) => s + Math.exp(-v), 0), conf = dens / (dens + 1.2), e = 1 - conf
  const wob = (j: number) => Math.sin(z[0] * (3.1 + j * 1.7) + j * 2.3) * Math.cos(z[1] * (2.7 + j * 1.3) - j)
  return { p: out.map((v, j) => v / W + (j < 9 ? wob(j) * e * [.7, .8, .3, .3, .3, .16, 1.3, .7, .5][j] : 0)), conf, share: share.map(v => v / W) }
}
type Face = ReturnType<typeof decode>
function draw(c: CanvasRenderingContext2D, x: number, y: number, r: number, f: Face, alpha = 1) {
  const [el, pt, gap, fw, fh, eye, mouth, wh, ant] = f.p, e = 1 - f.conf, w = r * .72 * fw, h = r * .66 * fh, col = `rgb(${f.p.slice(9).map(v => Math.round(v * (1 - e * .55))).join(',')})`
  c.save(); c.translate(x, y + r * .16); c.globalAlpha = alpha; c.fillStyle = col; c.strokeStyle = C.field; c.lineCap = c.lineJoin = 'round'
  for (const s of [-1, 1]) { // 耳朵
    const L = Math.max(0, el) * r * .8, ex = s * gap * w * (1 + (s > 0 ? e * .3 : 0)), ew = r * .22, sh = 1 - Math.max(0, Math.min(1, pt))
    if (L > r * .06) { c.beginPath(); c.moveTo(ex - ew, -h * .55); c.bezierCurveTo(ex - ew * (.6 + sh * .8), -h * .7 - L, ex + ew * (.6 + sh * .8) * (pt > .5 ? .2 : 1), -h * .7 - L, ex + ew, -h * .5); c.closePath(); c.fill() }
  }
  if (ant > .15) { c.strokeStyle = col; c.lineWidth = r * .06; c.beginPath(); c.moveTo(0, -h); c.lineTo(e * r * .3, -h - r * .3 * ant); c.stroke(); c.beginPath(); c.arc(e * r * .3, -h - r * .3 * ant, r * .08, 0, 7); c.fill() }
  c.beginPath() // 头：越没把握，轮廓越歪
  for (let k = 0; k <= 40; k++) { const a = k / 40 * Math.PI * 2, q = 1 + e * .16 * Math.sin(3 * a + f.p[0] * 5) + e * .08 * Math.sin(7 * a), sq = 1 + ant * .16 * Math.abs(Math.sin(2 * a)); c.lineTo(Math.cos(a) * w * q * sq, Math.sin(a) * h * q * sq) }
  c.closePath(); c.fill(); c.fillStyle = c.strokeStyle = C.field
  if (r > 9) {
    for (const s of [-1, 1]) { c.beginPath(); c.arc(s * w * .4, -h * .08 + (s > 0 ? e * r * .16 : 0), Math.max(.8, Math.abs(eye) * r * (1 + (s > 0 ? e * .5 : 0))), 0, 7); c.fill() }
    c.lineWidth = Math.max(1, r * .05); c.beginPath(); c.moveTo(-w * .26, h * .42); c.quadraticCurveTo(e * r * .1, h * (.42 + mouth * .4), w * .26, h * (.42 + e * .2)); c.stroke()
    if (r > 20 && wh > .25) { c.strokeStyle = col; c.globalAlpha = alpha * Math.min(1, wh); c.lineWidth = r * .03; for (const s of [-1, 1]) for (const q of [-.1, .12]) { c.beginPath(); c.moveTo(s * w * .85, h * (.25 + q)); c.lineTo(s * (w + r * .26), h * (.2 + q * 2.4)); c.stroke() } }
  }
  c.restore()
}
const cen = (i: number, b: number): P2 => { const r = RAW[i] + (1.12 - RAW[i]) * b; return [r * Math.cos(KIND[i].a), r * Math.sin(KIND[i].a)] }

export default function LatentSpace() {
  const [b, setB] = useState(1), [z, setZ] = useState<P2>([-.35, -.75]), [A, setA] = useState<P2>(() => cen(0, 1)), [B, setBB] = useState<P2>(() => cen(3, 1))
  const [walk, setWalk] = useState(false), [shots, setShots] = useState<P2[]>([])
  const pos = useMemo(() => place(b), [b]), f = useMemo(() => decode(z, pos, b), [z, pos, b])
  const tw = useRef(0), seed = useRef(5), drag = useRef(''), moved = useRef(false), wrap = useRef<HTMLDivElement>(null), still = useRef(reducedMotion()).current
  const bg = useMemo(() => { const g: { z: P2; f: Face }[] = []; for (let y = -3; y <= 3.01; y += .75) for (let x = -3; x <= 3.01; x += .75) { const q: P2 = [x, y]; g.push({ z: q, f: decode(q, pos, b) }) } return g }, [pos, b])
  const lineF = useMemo(() => Array.from({ length: 7 }, (_, i) => decode([A[0] + (B[0] - A[0]) * i / 6, A[1] + (B[1] - A[1]) * i / 6], pos, b)), [A, B, pos, b])
  const G = useRef(1)
  const map = useCanvas(w => Math.min(w, 400), (c, w, h) => {
    const s = h / 2 / R; G.current = s; const X = (p: P2) => w / 2 + p[0] * s, Y = (p: P2) => h / 2 + p[1] * s
    c.fillStyle = C.field; c.beginPath(); c.roundRect(0, 0, w, h, [4, 20, 4, 20]); c.fill(); c.save(); c.clip()
    c.strokeStyle = C.mist; c.lineWidth = 1; c.setLineDash([2, 5]); for (const q of [1, 2]) { c.globalAlpha = .9; c.beginPath(); c.arc(w / 2, h / 2, q * s, 0, 7); c.stroke() } c.setLineDash([])
    c.fillStyle = C.mist; c.globalAlpha = 1; c.font = '11px "Noto Sans SC Variable","PingFang SC",sans-serif'; c.textAlign = 'center'; c.fillText('1σ', w / 2, h / 2 - s - 4); c.fillText('2σ', w / 2, h / 2 - 2 * s - 4)
    bg.forEach(g => draw(c, X(g.z), Y(g.z), s * .33, g.f, .12 + .7 * g.f.conf))
    pos.forEach((p, k) => { c.globalAlpha = .75; c.fillStyle = `rgb(${KIND[DATA[k].i].p.slice(9).join(',')})`; c.beginPath(); c.arc(X(p), Y(p), 1.6, 0, 7); c.fill() })
    c.globalAlpha = 1
    shots.forEach(p => { c.strokeStyle = decode(p, pos, b).conf < .5 ? C.pink : C.green; c.lineWidth = 1.5; c.beginPath(); c.moveTo(X(p) - 3, Y(p) - 3); c.lineTo(X(p) + 3, Y(p) + 3); c.moveTo(X(p) + 3, Y(p) - 3); c.lineTo(X(p) - 3, Y(p) + 3); c.stroke() })
    c.strokeStyle = C.glow; c.globalAlpha = .6; c.lineWidth = 1.2; c.beginPath(); c.moveTo(X(A), Y(A)); c.lineTo(X(B), Y(B)); c.stroke(); c.globalAlpha = 1
    c.textBaseline = 'middle'; c.font = '600 11px sans-serif'
    for (const [p, n] of [[A, 'A'], [B, 'B']] as [P2, string][]) { c.fillStyle = C.glow; c.beginPath(); c.arc(X(p), Y(p), 10, 0, 7); c.fill(); c.fillStyle = C.field; c.fillText(n, X(p), Y(p) + .5) }
    c.strokeStyle = C.yellow; c.lineWidth = 2; c.beginPath(); c.arc(X(z), Y(z), 14, 0, 7); c.stroke(); c.beginPath(); c.arc(X(z), Y(z), 2.5, 0, 7); c.fillStyle = C.yellow; c.fill()
    c.restore()
  }, [bg, z, A, B, shots])
  const big = useCanvas(w => Math.min(w, 190), (c, w, h) => { draw(c, w / 2, h / 2 + h * .1, h * .52, f) }, [f])
  const strip = useCanvas(w => Math.min(70, w / 7), (c, w, h) => lineF.forEach((q, i) => draw(c, (i + .5) * w / 7, h / 2, Math.min(h * .55, w / 7 * .55), q)), [lineF])
  useLoop(dt => { tw.current = Math.min(1, tw.current + dt * .35); const t = tw.current; setZ([A[0] + (B[0] - A[0]) * t, A[1] + (B[1] - A[1]) * t]); if (t >= 1) setWalk(false) }, walk, wrap)
  const at = (e: React.PointerEvent): P2 => { const r = e.currentTarget.getBoundingClientRect(), k = (v: number) => Math.max(-R + .1, Math.min(R - .1, v)); return [k((e.clientX - r.left - r.width / 2) / G.current), k((e.clientY - r.top - r.height / 2) / G.current)] }
  const near = (p: P2, q: P2) => Math.hypot(p[0] - q[0], p[1] - q[1]) * G.current < 18
  const put = (p: P2) => { if (drag.current !== 'z') moved.current = true; if (drag.current === 'A') setA(p); else if (drag.current === 'B') setBB(p); if (drag.current) setZ(p) }
  const shoot = (n: number) => { const r = rng(seed.current++), s = Array.from({ length: n }, () => [gauss(r), gauss(r)].map(v => Math.max(-3.4, Math.min(3.4, v))) as P2); setShots(s); setZ(s[n - 1]) }
  const bad = useMemo(() => { const r = rng(77); let n = 0; for (let i = 0; i < 300; i++) if (decode([gauss(r), gauss(r)], pos, b).conf < .5) n++; return Math.round(n / 3) }, [pos, b])
  const o = f.share.map((v, i) => ({ v, i })).sort((x, y) => y.v - x.v)
  const say = f.conf < .35 ? '你踩进了空洞。训练时没有任何样本被编码到这里，解码器只能硬猜，脸就歪了。' : o[0].v > .85 ? `这里住着${KIND[o[0].i].n}。小步挪动，脸只会一点点变，这说明附近的编码是连续的。` : `你站在两群中间，${Math.round(o[0].v * 100)}% 像${KIND[o[0].i].n}，${Math.round(o[1].v * 100)}% 像${KIND[o[1].i].n}。训练集里没有这张脸，它是插值出来的。`
  const say2 = b < .35 ? `没有 KL 约束时，每群样本各占一角。随手从标准正态里抽一个点，有 ${bad}% 会掉进空洞，这样的自编码器没法拿来生成。` : b < .8 ? `KL 约束正把各群往中心拉。现在随机抽点，掉进空洞的概率是 ${bad}%。` : `各群挤到了标准正态的范围里，随机抽点只有 ${bad}% 掉进空洞。代价是邻居互相重叠，交界处的脸有点四不像。`

  return <LabFrame title="潜空间漫步" hint="每个小点是一张训练过的脸被压缩成的两个数。拖动黄圈，右边就现场解码出那个位置的脸；A、B 也能拖。样本位置和解码器是手工做的示意。">
    <div className="lsp-main" ref={wrap}>
      <div><canvas ref={map.ref} tabIndex={0} role="application" aria-label="潜空间地图，方向键移动" style={{ cursor: 'grab' }}
        onPointerDown={e => { const p = at(e); setWalk(false); drag.current = near(p, z) ? 'z' : near(p, A) ? 'A' : near(p, B) ? 'B' : 'z'; e.currentTarget.setPointerCapture(e.pointerId); put(p) }}
        onPointerMove={e => drag.current && put(at(e))} onPointerUp={() => { drag.current = '' }} onPointerCancel={() => { drag.current = '' }}
        onKeyDown={e => { const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key]; if (d) { e.preventDefault(); setWalk(false); setZ(q => [Math.max(-3.5, Math.min(3.5, q[0] + d[0] * .12)), Math.max(-3.5, Math.min(3.5, q[1] + d[1] * .12))]) } }} /></div>
      <div className="lsp-side"><canvas ref={big.ref} style={{ touchAction: 'pan-y' }} role="img" aria-label="解码出的脸" /><code>z = ({z[0].toFixed(2)}, {(-z[1]).toFixed(2)})</code></div>
      <p className="lsp-say" aria-live="polite">{say}</p>
    </div>
    <div className="lsp-strip"><b>A</b><div><canvas ref={strip.ref} style={{ touchAction: 'pan-y' }} role="img" aria-label="从 A 到 B 的七张插值脸" /></div><b>B</b></div>
    <p className="lsp-kl">{say2}</p>
    <div className="lab-controls">
      <Slider label="KL 约束强度" min={0} max={1} step={.02} value={b} onChange={v => { setB(v); setShots([]); setWalk(false); if (!moved.current) { setA(cen(0, v)); setBB(cen(3, v)) } }} format={v => v < .02 ? '没有' : v.toFixed(2)} />
      <button className="lab-btn primary" onClick={() => { if (still) return setZ(B); tw.current = 0; setWalk(true) }}>从 A 走到 B</button>
      <button className="lab-btn" onClick={() => shoot(1)}>随机抽一张脸</button>
      <button className="lab-btn" onClick={() => shoot(60)}>抽 60 个点</button>
    </div>
  </LabFrame>
}

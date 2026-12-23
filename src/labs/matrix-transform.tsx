import { useRef, useState } from 'react'
import { C, LabFrame, reducedMotion, Slider, useCanvas, useLoop } from './kit'
import './matrix-transform.css'

type M = [number, number, number, number] // [a b; c d]：i 帽 = (a,c)，j 帽 = (b,d)
type V = [number, number]
const ap = (m: M, x: number, y: number): V => [m[0] * x + m[1] * y, m[2] * x + m[3] * y]
const mix = (m: M, t: number): M => [1 + (m[0] - 1) * t, m[1] * t, m[2] * t, 1 + (m[3] - 1) * t]
export const det = (m: M) => m[0] * m[3] - m[1] * m[2]
export function eigen([a, b, c, d]: M): { l: number; v: V }[] | null {
  const tr = a + d, D = (a - d) ** 2 + 4 * b * c; if (D < -1e-9) return null
  const s = Math.sqrt(Math.max(0, D)), out: { l: number; v: V }[] = []
  for (const l of s < 1e-6 ? [tr / 2] : [(tr + s) / 2, (tr - s) / 2]) {
    const p: V = [b, l - a], q: V = [l - d, c], v = Math.hypot(...p) > Math.hypot(...q) ? p : q, n = Math.hypot(...v)
    out.push({ l, v: n < 1e-6 ? [1, 0] : [v[0] / n, v[1] / n] })
  }
  return out
}
const R = Math.SQRT1_2
const PRE: [string, M][] = [['旋转 45°', [R, -R, R, R]], ['推歪（剪切）', [1, 1, 0, 1]], ['横拉竖压', [2, 0, 0, .5]], ['照镜子', [-1, 0, 0, 1]], ['拍扁', [1, 1, .5, .5]], ['斜着拉长', [1.5, .5, .5, 1.5]]]
const HEAD: V[] = [[.13, .32], [.1, .94], [.34, .74], [.66, .74], [.9, .94], [.87, .32], [.68, .1], [.32, .1]]
const near = (a: number, b: number) => Math.abs(a - b) < .015

export default function MatrixTransform() {
  const [m, setM] = useState<M>([1.4, .5, .3, 1.2]), [t, setT] = useState(1), [play, setPlay] = useState(false), hold = useRef<number | null>(null)
  const cur = mix(m, t), dt = det(cur), eg = eigen(cur), scalar = near(cur[1], 0) && near(cur[2], 0) && near(cur[0], cur[3])
  const unit = (w: number, h: number) => Math.min(w / 6.4, h / 4.6)
  const { ref } = useCanvas(w => Math.round(Math.min(430, Math.max(w * .68, 250))), (c, w, h) => {
    const u = unit(w, h), P = (x: number, y: number): V => [w / 2 + x * u, h / 2 - y * u], A = (x: number, y: number) => P(...ap(cur, x, y))
    const line = (p: V, q: V) => { c.beginPath(); c.moveTo(...p); c.lineTo(...q); c.stroke() }
    c.lineWidth = 1; c.strokeStyle = 'rgba(109,99,156,.28)'
    for (let k = -8; k <= 8; k++) { line(P(k, -8), P(k, 8)); line(P(-8, k), P(8, k)) }
    for (let k = -12; k <= 12; k++) { c.strokeStyle = k ? 'rgba(92,200,255,.34)' : 'rgba(92,200,255,.8)'; line(A(-14, k), A(14, k)); c.strokeStyle = k ? 'rgba(255,157,69,.3)' : 'rgba(255,157,69,.75)'; line(A(k, -14), A(k, 14)) }
    // 单位正方形的像：面积 = |det|
    c.fillStyle = dt < 0 ? 'rgba(255,85,131,.24)' : 'rgba(177,140,255,.26)'; c.beginPath(); ([[0, 0], [1, 0], [1, 1], [0, 1]] as V[]).forEach((p, i) => i ? c.lineTo(...A(...p)) : c.moveTo(...A(...p))); c.fill()
    // 单位圆的像
    c.strokeStyle = C.green; c.lineWidth = 1.8; c.beginPath(); for (let i = 0; i <= 80; i++) { const a = i / 40 * Math.PI, q = A(Math.cos(a), Math.sin(a)); i ? c.lineTo(...q) : c.moveTo(...q) } c.stroke()
    // 小猫
    c.strokeStyle = C.glow; c.lineWidth = 2; c.lineJoin = 'round'; c.beginPath(); HEAD.forEach((p, i) => i ? c.lineTo(...A(...p)) : c.moveTo(...A(...p))); c.closePath(); c.stroke()
    c.fillStyle = C.glow; c.beginPath(); for (let i = 0; i <= 16; i++) { const a = i / 8 * Math.PI; c.lineTo(...A(.34 + .055 * Math.cos(a), .5 + .08 * Math.sin(a))) } c.fill()
    c.lineWidth = 1.6; line(A(.58, .5), A(.72, .53)); for (const y of [.26, .34]) { line(A(.02, y - .02), A(.24, y)); line(A(.98, y - .02), A(.76, y)) }
    c.beginPath(); ([[.42, .24], [.5, .3], [.58, .24]] as V[]).forEach((p, i) => i ? c.lineTo(...A(...p)) : c.moveTo(...A(...p))); c.stroke()
    c.font = '13px "Noto Sans SC Variable", sans-serif'
    if (eg && !scalar) for (const e of eg) {
      c.setLineDash([7, 6]); c.strokeStyle = C.yellow; c.lineWidth = 1.6; line(P(-9 * e.v[0], -9 * e.v[1]), P(9 * e.v[0], 9 * e.v[1])); c.setLineDash([])
      const s = e.v[1] < -.01 ? -1 : 1, k = Math.min((w / 2 - 44) / u / Math.max(.01, Math.abs(e.v[0])), (h / 2 - 16) / u / Math.max(.01, Math.abs(e.v[1]))), q = P(e.v[0] * k * s, e.v[1] * k * s)
      const txt = `×${e.l.toFixed(2)}`; c.fillStyle = '#0b0820cc'; c.fillRect(q[0] - 24, q[1] - 11, 48, 20); c.fillStyle = C.yellow; c.textAlign = 'center'; c.fillText(txt, q[0], q[1] + 4)
    }
    const arrow = (x: number, y: number, col: string, name: string) => {
      const o = P(0, 0), q = P(x, y), L = Math.hypot(x, y) || 1; c.strokeStyle = col; c.lineWidth = 3.5; line(o, q); c.fillStyle = col; c.shadowColor = col; c.shadowBlur = 12; c.beginPath(); c.arc(...q, 9, 0, 7); c.fill(); c.shadowBlur = 0
      c.fillStyle = C.glow; c.textAlign = 'center'; c.fillText(name, q[0] + x / L * 20, q[1] - y / L * 20 + 5)
    }
    arrow(cur[1], cur[3], C.orange, 'j'); arrow(cur[0], cur[2], C.cyan, 'i'); c.textAlign = 'left'
  }, [m, t])
  useLoop(d => { const n = Math.min(1, t + d * .9); setT(n); if (n >= 1) setPlay(false) }, play, ref)
  const go = (n: M) => { setM(n); if (reducedMotion()) setT(1); else { setT(0); setPlay(true) } }
  const at = (e: React.PointerEvent): V => { const r = ref.current!.getBoundingClientRect(), u = unit(r.width, r.height); return [(e.clientX - r.left - r.width / 2) / u, (r.height / 2 - e.clientY + r.top) / u] }
  const move = (e: React.PointerEvent) => {
    const k = hold.current; if (k === null) return
    const r = ref.current!.getBoundingClientRect(), u = unit(r.width, r.height), lim = [r.width / 2 / u - .15, r.height / 2 / u - .15], [x, y] = at(e).map((v, i) => Math.round(Math.max(-lim[i], Math.min(lim[i], v)) * 10) / 10)
    setM(o => k ? [o[0], x, o[2], y] : [x, o[1], y, o[3]])
  }
  const down = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const [x, y] = at(e), di = Math.hypot(x - cur[0], y - cur[2]), dj = Math.hypot(x - cur[1], y - cur[3]); if (Math.min(di, dj) > .6) return
    e.currentTarget.setPointerCapture(e.pointerId); setPlay(false); setM(cur.map(v => Math.round(v * 100) / 100) as M); setT(1); hold.current = di <= dj ? 0 : 1
  }
  const say = () => {
    if (near(cur[0], 1) && near(cur[1], 0) && near(cur[2], 0) && near(cur[3], 1)) return '现在什么都没变：这是单位矩阵。抓住蓝点或橙点拖一下，整个空间会跟着走。'
    if (Math.abs(dt) < .03) return '啪。整个平面被压成了一条线，小猫只剩一道影子。行列式是 0，信息丢了，没有任何矩阵能把它变回来。'
    const area = `面积变成原来的 ${Math.abs(dt).toFixed(2)} 倍`
    if (dt < 0) return `小猫翻了个面，眨的眼睛换了边：行列式是负数，说明空间被翻转过，${area}。`
    if (!eg) return `没有黄线了：每个方向都被转动，没有谁还指着原来的方向，所以没有实数特征向量。${near(dt, 1) ? '面积一点没变。' : area + '。'}`
    if (scalar) return `每个方向都一样伸缩 ${cur[0].toFixed(2)} 倍，所以每个方向都是特征方向。`
    if (eg.length === 1) return `只剩一个特征方向：剪切时，这条黄线上的点只在线上滑动，其他点都被推歪了。${area}。`
    return `沿黄线的向量不改方向，只伸缩 ${eg.map(e => e.l.toFixed(2)).join(' 和 ')} 倍。两个倍数相乘正好是行列式 ${dt.toFixed(2)}，也就是面积的变化。`
  }
  const cell = (i: number, name: string) => <input type="number" step={.1} min={-5} max={5} aria-label={name} style={{ '--c': i % 2 ? C.orange : C.cyan } as React.CSSProperties} value={+m[i].toFixed(2)} onChange={e => { const v = Math.max(-5, Math.min(5, +e.target.value || 0)); setPlay(false); setT(1); setM(m.map((o, k) => k === i ? v : o) as M) }} />
  return <LabFrame title="掰弯空间" hint="矩阵的两列，就是两个基向量落脚的地方。拖动蓝色的 i 和橙色的 j，网格、绿色单位圆和小猫都会跟着变形。">
    <div className="mt-row">{PRE.map(([n, p]) => <button key={n} className="lab-btn" aria-pressed={p.every((v, i) => near(v, m[i]))} onClick={() => go(p)}>{n}</button>)}<button className="lab-btn" onClick={() => { setPlay(false); setT(1); setM([1, 0, 0, 1]) }}>恢复原状</button></div>
    <canvas ref={ref} className="mt-cv" role="img" aria-label={`矩阵 ${m.map(v => v.toFixed(1)).join(' ')} 作用后的平面，也可以用下面的数字框修改`} onPointerDown={down} onPointerMove={move} onPointerUp={() => { hold.current = null }} onPointerCancel={() => { hold.current = null }} />
    <div className="mt-num"><div className="mt-m">{cell(0, 'i 的横坐标')}{cell(1, 'j 的横坐标')}{cell(2, 'i 的纵坐标')}{cell(3, 'j 的纵坐标')}</div>
      <span>行列式<b style={{ color: dt < 0 ? C.pink : undefined }}>{dt.toFixed(2)}</b></span><span>特征值<b>{eg ? eg.map(e => e.l.toFixed(2)).join('，') : '复数'}</b></span>
      <Slider label="变形进度" value={t} min={0} max={1} step={.01} onChange={v => { setPlay(false); setT(v) }} format={v => Math.round(v * 100) + '%'} /></div>
    <p className="mt-say">{say()}</p>
  </LabFrame>
}

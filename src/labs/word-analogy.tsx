// 词的星座：手工构造的 22 维词向量（示意）。类比在原空间里做向量加减和余弦排序，画面只是一个投影。
import { useEffect, useMemo, useRef, useState } from 'react'
import { C, gauss, LabFrame, reducedMotion, rng, useCanvas, useLoop } from './kit'
import './word-analogy.css'

const DIM = ['人', '男', '王', '幼', '亲', '国', '都', '食', '中', '法', '日', '意', '兽', '狗', '猫', '更', '冷', '高', '大', '职', '医', '码']
const H = (o: Record<string, number>) => o
const LEX: Record<string, Record<string, number>> = {
  男人: H({ 人: 1, 男: 1 }), 女人: H({ 人: 1, 男: -1 }), 男孩: H({ 人: 1, 男: 1, 幼: 1 }), 女孩: H({ 人: 1, 男: -1, 幼: 1 }), 父亲: H({ 人: 1, 男: 1, 亲: 1.1 }), 母亲: H({ 人: 1, 男: -1, 亲: 1.1 }),
  国王: H({ 人: .9, 男: 1, 王: 1.4 }), 王后: H({ 人: .9, 男: -1, 王: 1.4 }), 王子: H({ 人: .9, 男: 1, 王: 1.3, 幼: 1 }), 公主: H({ 人: .9, 男: -1, 王: 1.3, 幼: 1 }),
  中国: H({ 国: 1, 中: 1.2 }), 法国: H({ 国: 1, 法: 1.2 }), 日本: H({ 国: 1, 日: 1.2 }), 意大利: H({ 国: 1, 意: 1.2 }), 北京: H({ 都: 1, 中: 1.2 }), 巴黎: H({ 都: 1, 法: 1.2 }), 东京: H({ 都: 1, 日: 1.2 }), 罗马: H({ 都: 1, 意: 1.2 }),
  饺子: H({ 食: 1.2, 中: 1 }), 法棍: H({ 食: 1.2, 法: 1 }), 寿司: H({ 食: 1.2, 日: 1 }), 披萨: H({ 食: 1.2, 意: 1 }),
  狗: H({ 兽: 1, 狗: 1 }), 小狗: H({ 兽: 1, 狗: 1, 幼: 1 }), 猫: H({ 兽: 1, 猫: 1 }), 小猫: H({ 兽: 1, 猫: 1, 幼: 1 }),
  冷: H({ 冷: 1.2 }), 更冷: H({ 冷: 1.2, 更: 1 }), 高: H({ 高: 1.2 }), 更高: H({ 高: 1.2, 更: 1 }), 大: H({ 大: 1.2 }), 更大: H({ 大: 1.2, 更: 1 }),
  程序员: H({ 职: 1, 码: 1, 男: .6 }), 护士: H({ 职: 1, 医: .7, 男: -.8 }), 医生: H({ 职: 1, 医: 1, 男: .35 }),
}
const WORDS = Object.keys(LEX), ND = DIM.length
const V = (() => { const r = rng(12); return WORDS.map(w => DIM.map(d => (LEX[w][d] ?? 0) + gauss(r) * .07)) })()
const COL = (w: string) => { const f = LEX[w]; return f.兽 ? C.orange : f.国 || f.都 || f.食 ? C.cyan : f.更 || f.冷 || f.高 || f.大 ? C.green : f.职 ? C.violet : C.pink }
const dot = (a: number[], b: number[]) => a.reduce((s, v, i) => s + v * b[i], 0)
const len = (a: number[]) => Math.sqrt(dot(a, a)) || 1
const PRE = [['国王', '男人', '女人'], ['北京', '中国', '法国'], ['寿司', '日本', '意大利'], ['小狗', '狗', '猫'], ['更冷', '冷', '高'], ['程序员', '男人', '女人']]
/** 相机平面：转到能看清这三个词的角度，再略微倾斜。任何线性投影都会把平行四边形投成平行四边形。 */
function plane(a: number[], b: number[], c: number[]) {
  const r = rng(4), t1 = DIM.map(() => gauss(r) * .11), t2 = DIM.map(() => gauss(r) * .11)
  const u = a.map((v, i) => v - b[i]), v = c.map((x, i) => x - b[i])
  const e1 = v.map((x, i) => x / len(v) + t1[i]), n1 = len(e1), f1 = e1.map(x => x / n1)
  const raw = u.map((x, i) => x / len(u) + t2[i]), k = dot(raw, f1), e2 = raw.map((x, i) => x - k * f1[i]), n2 = len(e2)
  return [f1, e2.map(x => -x / n2)]
}

export default function WordAnalogy() {
  const [sel, setSel] = useState(PRE[0]), [slot, setSlot] = useState(0), [own, setOwn] = useState(false)
  const id = sel.map(w => WORDS.indexOf(w)), [a, b, c] = id.map(i => V[i])
  const q = useMemo(() => a.map((v, i) => v - b[i] + c[i]), [a, b, c])
  const rank = useMemo(() => WORDS.map((w, i) => ({ w, i, s: dot(q, V[i]) / len(q) / len(V[i]) })).filter(r => own || !sel.includes(r.w)).sort((x, y) => y.s - x.s), [q, own, sel])
  const top = rank[0], target = useMemo(() => plane(a, b, c), [a, b, c])
  const cam = useRef(target.map(r => [...r])), mid = useRef(q.map((v, i) => (v + b[i]) / 2)), prog = useRef(1), sc = useRef(0), spots = useRef<{ i: number; x: number; y: number }[]>([]), wrap = useRef<HTMLDivElement>(null)
  const still = useRef(reducedMotion()).current
  useEffect(() => { prog.current = still ? 1 : 0 }, [q])
  const cv = useCanvas(w => Math.min(w * .72, 400), (g, w, h) => {
    g.fillStyle = C.field; g.beginPath(); g.roundRect(0, 0, w, h, [4, 20, 4, 20]); g.fill(); g.save(); g.clip()
    const S = sc.current || 80, P = (v: number[]) => { const d = v.map((x, i) => x - mid.current[i]); return [w / 2 + dot(d, cam.current[0]) * S, h / 2 + dot(d, cam.current[1]) * S] }
    const pts = V.map(P), [pa, pb, pc] = id.map(i => pts[i]), pq = P(q), t = prog.current
    const near = rank.slice(0, 3).map(r => r.i)
    g.lineWidth = 1; g.strokeStyle = C.line // 星座连线：每颗星连向最近的邻居
    LINKS.forEach(([i, j]) => { g.beginPath(); g.moveTo(pts[i][0], pts[i][1]); g.lineTo(pts[j][0], pts[j][1]); g.stroke() })
    const arrow = (p: number[], r: number[], col: string, k: number, dash = false) => { const x = p[0] + (r[0] - p[0]) * k, y = p[1] + (r[1] - p[1]) * k, an = Math.atan2(r[1] - p[1], r[0] - p[0]); g.strokeStyle = g.fillStyle = col; g.lineWidth = 2.2; if (dash) g.setLineDash([5, 5]); g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(x, y); g.stroke(); g.setLineDash([]); if (k > .1) { g.beginPath(); g.moveTo(x, y); g.lineTo(x - 9 * Math.cos(an - .4), y - 9 * Math.sin(an - .4)); g.lineTo(x - 9 * Math.cos(an + .4), y - 9 * Math.sin(an + .4)); g.fill() } }
    arrow(pb, pa, C.yellow, 1); arrow(pc, pq, C.yellow, t, true)
    g.strokeStyle = C.mist; g.lineWidth = 1; g.beginPath(); g.moveTo(pb[0], pb[1]); g.lineTo(pc[0], pc[1]); g.stroke(); if (t > .9) { g.beginPath(); g.moveTo(pa[0], pa[1]); g.lineTo(pq[0], pq[1]); g.stroke() }
    pts.forEach((p, i) => { const on = id.includes(i) || near[0] === i; g.fillStyle = COL(WORDS[i]); g.globalAlpha = on ? 1 : .8; g.beginPath(); g.arc(p[0], p[1], on ? 5 : 2.6, 0, 7); g.fill() }); g.globalAlpha = 1
    if (t > .9) { g.strokeStyle = C.yellow; g.lineWidth = 1.5; g.beginPath(); g.arc(pq[0], pq[1], 11, 0, 7); g.stroke() }
    const box: number[][] = []; g.textBaseline = 'middle' // 标签避让，重要的先占位
    const ord = [...id, ...near, ...WORDS.map((_, i) => i)].filter((v, i, r) => r.indexOf(v) === i)
    ord.forEach((i, n) => {
      const key = id.includes(i) || (i === near[0] && t > .9), fs = key ? 17 : 12.5; g.font = key ? `400 ${fs}px Spectral,"Zhuque Fangsong (technical preview)",FangSong,serif` : `${fs}px "Noto Sans SC Variable","PingFang SC",sans-serif`
      const tw = g.measureText(WORDS[i]).width, [x, y] = pts[i]
      for (const [dx, dy] of [[9, 0], [-9 - tw, 0], [-tw / 2, -15], [-tw / 2, 16]]) { const r = [x + dx, y + dy - fs / 2, x + dx + tw, y + dy + fs / 2]; if (r[0] < 2 || r[2] > w - 2 || r[1] < 2 || r[3] > h - 2) continue; if (n && box.some(o => r[0] < o[2] + 2 && r[2] > o[0] - 2 && r[1] < o[3] && r[3] > o[1])) continue; box.push(r); g.fillStyle = key ? C.glow : C.haze; g.fillText(WORDS[i], r[0], y + dy); break }
    })
    spots.current = pts.map((p, i) => ({ i, x: p[0], y: p[1] })); g.restore()
  }, [q, rank])
  useLoop(dt => {
    const k = still ? 1 : 1 - Math.exp(-dt * 6), el = cv.ref.current!, w = el.clientWidth, h = el.clientHeight, m = q.map((v, i) => (v + b[i]) / 2); let d = 0
    cam.current.forEach((r, n) => r.forEach((v, i) => { const e = target[n][i] - v; d += Math.abs(e); r[i] += e * k }))
    mid.current.forEach((v, i) => { const e = m[i] - v; d += Math.abs(e); mid.current[i] += e * k })
    const c4 = [a, b, c, q].map(v => v.map((x, i) => x - m[i])), sx = Math.max(...c4.map(v => Math.abs(dot(v, target[0])))), sy = Math.max(...c4.map(v => Math.abs(dot(v, target[1])))), S = Math.min((w * .5 - 58) / sx, (h * .5 - 40) / sy, 210), e = S - sc.current
    d += Math.abs(e) / 50; sc.current = sc.current ? sc.current + e * k : S
    if (prog.current < 1) { prog.current = Math.min(1, prog.current + dt * 1.1); d = 1 }
    if (d > .002) cv.repaint()
  }, true, wrap)
  const set = (n: number, w: string) => setSel(sel.map((v, i) => i === n ? w : v))
  const bias = sel[0] === '程序员' && sel[1] === '男人' && sel[2] === '女人', same = sel[0] === sel[1] || sel[1] === sel[2]
  const say = same ? '两个词一样，减完就抵消了，箭头没有长度。换一个词再试。'
    : bias ? `答案是「${top.w}」。这个偏见是我们故意放进示意数据里的，但 2016 年的研究在用新闻训练的真实词向量里发现过同类结果：语料怎么写，向量就怎么学。`
      : own && sel.includes(top.w) ? `放开限制后，最近的居然是题目里的「${top.w}」自己。论文里漂亮的类比结果，通常都先把三个原词排除掉了。`
        : top.s > .9 ? `从「${sel[1]}」到「${sel[0]}」的箭头，原样搬到「${sel[2]}」身上，落点旁边就是「${top.w}」（余弦 ${top.s.toFixed(2)}）。同一种关系，在空间里是同一个方向。`
          : top.s > .7 ? `落点附近最像的是「${top.w}」，但余弦只有 ${top.s.toFixed(2)}，算是勉强沾边。这组关系在这片星空里没有现成的对应词。`
            : `落点周围空荡荡，最近的「${top.w}」余弦也才 ${top.s.toFixed(2)}。算式总能给出一个答案，不代表答案有意义。`

  return <LabFrame title="词的星座" hint={`${WORDS.length} 个词，每个词是一串 ${ND} 维的数（手工构造的示意数据）。先选空格，再点星星，看“甲 − 乙 + 丙”落在谁身边。`}>
    <div className="wa-eq">{sel.map((w, n) => <span key={n}>{n > 0 && <b>{n === 1 ? '−' : '+'}</b>}<select className={slot === n ? 'wa-on' : ''} aria-label={`第 ${n + 1} 个词`} value={w} onFocus={() => setSlot(n)} onChange={e => set(n, e.target.value)}>{WORDS.map(v => <option key={v}>{v}</option>)}</select></span>)}<span><b>≈</b><strong>{top.w}</strong></span></div>
    <div ref={wrap}><canvas ref={cv.ref} style={{ touchAction: 'pan-y', cursor: 'pointer' }} role="img" aria-label={say} onClick={e => { const { offsetX: x, offsetY: y } = e.nativeEvent, s = [...spots.current].sort((p, r) => Math.hypot(p.x - x, p.y - y) - Math.hypot(r.x - x, r.y - y))[0]; if (Math.hypot(s.x - x, s.y - y) < 34) { set(slot, WORDS[s.i]); setSlot((slot + 1) % 3) } }} /></div>
    <p className="wa-say" aria-live="polite">{say}</p>
    <div className="wa-two">
      <ol>{rank.slice(0, 5).map(r => <li key={r.w}><span>{r.w}</span><i><b style={{ width: `${Math.max(0, r.s) * 100}%`, background: COL(r.w) }} /></i><em>{r.s.toFixed(2)}</em></li>)}</ol>
      <div className="wa-pre" role="group" aria-label="现成的题">{PRE.map(p => <button key={p[0]} className="lab-btn" aria-pressed={p.every((w, i) => w === sel[i])} onClick={() => setSel(p)}>{p[0]} − {p[1]} + {p[2]}</button>)}
        <button className="lab-btn" aria-pressed={own} onClick={() => setOwn(!own)}>允许答案是原来的词</button></div>
    </div>
  </LabFrame>
}
const LINKS: [number, number][] = V.flatMap((v, i) => { const n = V.map((u, j) => ({ j, d: i === j ? 9 : Math.hypot(...u.map((x, k) => x - v[k])) })).sort((p, r) => p.d - r.d); return [[i, n[0].j], [i, n[1].j]] as [number, number][] })

// 多数表决：蒙特卡洛模拟“投票”与“验证器选优”随采样数的准确率。
import { useMemo, useState } from 'react'
import { C, LabFrame, Slider, gauss, rng, useCanvas } from './kit'
import './self-consistency.css'

const ANS = ['0.5 元', '1 元', '10 元', '0.1 元', '1.5 元', '5.5 元', '11 元'], NMAX = 40 // 第 0 个是正确答案，第 1 个是最诱人的错法
/** 把“验证器让对的赢过错的”的概率 q 换成分数间距：d = √2·Φ⁻¹(q) */
function gap(q: number) { let lo = -6, hi = 6; for (let i = 0; i < 40; i++) { const m = (lo + hi) / 2, t = 1 / (1 + .2316419 * Math.abs(m)), a = .3989423 * Math.exp(-m * m / 2) * t * (.3193815 + t * (-.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274)))); if ((m > 0 ? 1 - a : a) < q) lo = m; else hi = m } return Math.SQRT2 * lo }
const draw = (r: () => number, p: number, clump: number) => { const u = r(), v = r(), w = r(); return u < p ? 0 : v < clump ? 1 : 2 + Math.floor(w * (ANS.length - 2)) }
function curves(p: number, q: number, clump: number) {
  const vote = new Float64Array(NMAX + 1), best = new Float64Array(NMAX + 1), r = rng(3), d = gap(q), RUNS = 2500
  for (let k = 0; k < RUNS; k++) { const cnt = new Array(ANS.length).fill(0); let top = -Infinity, ok = 0
    for (let n = 1; n <= NMAX; n++) { const a = draw(r, p, clump), s = gauss(r) + (a === 0 ? d : 0); cnt[a]++; if (s > top) { top = s; ok = a === 0 ? 1 : 0 } best[n] += ok / RUNS; const m = Math.max(...cnt); if (cnt[0] === m) vote[n] += 1 / cnt.filter(c => c === m).length / RUNS } }
  return { vote, best }
}

export default function SelfConsistency() {
  const [p, setP] = useState(.42), [n, setN] = useState(15), [q, setQ] = useState(.75), [clump, setClump] = useState(.3), [seed, setSeed] = useState(4)
  const cv = useMemo(() => curves(p, q, clump), [p, q, clump])
  const draws = useMemo(() => { const r = rng(seed * 101), d = gap(q); return Array.from({ length: NMAX }, () => { const a = draw(r, p, clump); return { a, s: gauss(r) + (a === 0 ? d : 0) } }) }, [seed, p, q, clump]).slice(0, n)
  const cnt = ANS.map((_, i) => draws.filter(d => d.a === i).length), max = Math.max(...cnt), winners = cnt.flatMap((c, i) => c === max ? [i] : []), pick = draws.reduce((b, d, i) => d.s > draws[b].s ? i : b, 0)
  const V = cv.vote[n], B = cv.best[n], pct = (v: number) => Math.round(v * 100) + '%'
  const { ref } = useCanvas(220, (c, w, h) => {
    const L = 40, R = 74, Bm = 24, X = (k: number) => L + (k - 1) / (NMAX - 1) * (w - L - R), Y = (v: number) => 10 + (1 - v) * (h - Bm - 14)
    c.font = '12px sans-serif'; c.textAlign = 'right'; for (const v of [0, .5, 1]) { c.strokeStyle = C.line; c.lineWidth = 1; c.beginPath(); c.moveTo(L, Y(v)); c.lineTo(w - R, Y(v)); c.stroke(); c.fillStyle = C.haze; c.fillText(pct(v), L - 6, Y(v) + 4) }
    c.textAlign = 'center'; for (const k of [1, 10, 20, 30, 40]) c.fillText(String(k), X(k), h - 6)
    c.setLineDash([3, 5]); c.strokeStyle = C.haze; c.beginPath(); for (let k = 1; k <= NMAX; k++) c.lineTo(X(k), Y(1 - (1 - p) ** k)); c.stroke(); c.setLineDash([])
    const ends = ([['至少对一条', C.haze, 1 - (1 - p) ** NMAX], ['验证器选', C.yellow, cv.best[NMAX]], ['投票', C.green, cv.vote[NMAX]]] as [string, string, number][]).map(e => ({ e, y: Y(e[2]) })).sort((a, b) => a.y - b.y); for (let i = 1; i < 3; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 15)
    const over = Math.max(0, ends[2].y - (h - Bm)); c.textAlign = 'left'; for (const { e, y } of ends) { c.fillStyle = e[1]; c.fillText(e[0], w - R + 8, y - over + 4) }
    for (const [d, col] of [[cv.best, C.yellow], [cv.vote, C.green]] as const) { c.strokeStyle = col; c.lineWidth = 2.5; c.beginPath(); for (let k = 1; k <= NMAX; k++) c.lineTo(X(k), Y(d[k])); c.stroke(); c.fillStyle = col; c.beginPath(); c.arc(X(n), Y(d[n]), 5, 0, 7); c.fill() }
  }, [cv, n, p])
  const trap = (1 - p) * (clump + (1 - clump) * 0), say = n === 1 ? `只抽一条，没什么可投的，准确率就是 ${pct(p)}。多抽几条。`
    : trap > p + .01 ? `投票只有 ${pct(V)}，${V < p ? '比只抽一条还差' : '帮不上忙'}。大家错得太一致，“1 元”的呼声盖过了正确答案，人越多越错。${B > V + .1 ? '这时要靠验证器，它看的是对不对，不是人多不多。' : ''}`
      : V > p + .1 && p < .5 ? `单条只有 ${pct(p)} 对，${n} 条投票却有 ${pct(V)}。对的答案只有一个，错的各错各的，票就散了。${q < .55 ? '而验证器在瞎猜，抽再多也没用。' : ''}`
        : B > V + .04 ? `验证器选优（${pct(B)}）胜过投票（${pct(V)}）：只要有一条做对，就有机会被挑出来。` : `投票把 ${pct(p)} 提到了 ${pct(V)}。${n > 25 ? '曲线已经平了，再多抽只是烧钱。' : `验证器选优是 ${pct(B)}。`}`
  return <LabFrame title="多数表决" hint="让模型把同一道题独立做很多遍，再决定信谁。每个点是一条模拟的推理；曲线来自每组参数 2500 次模拟。">
    <p className="sc-q">“球拍和球一共 11 元，球拍比球贵 10 元。球多少钱？”</p>
    <div className="sc-votes">{ANS.map((a, i) => (cnt[i] > 0 || i < 2) && <div key={a} className={'sc-row' + (i === 0 ? ' ok' : '')}><span>{a}</span><span className="sc-dots" style={{ '--c': i === 0 ? C.green : i === 1 ? C.pink : C.mist } as React.CSSProperties}>{draws.map((d, k) => d.a === i && <i key={k} className={k === pick ? 'pick' : ''} />)}</span><output>{cnt[i]}</output></div>)}</div>
    <p className="sc-key">这一轮投票选出 {winners.map(i => ANS[i]).join(' 和 ')}{winners.length > 1 ? '，打平了' : winners[0] === 0 ? '，对了' : '，错了'}；验证器给分最高的是黄圈那条：{ANS[draws[pick].a]}{draws[pick].a === 0 ? '，对了' : '，错了'}。</p>
    <canvas ref={ref} style={{ touchAction: 'pan-y' }} role="img" aria-label={`采样 ${n} 条时，投票 ${pct(V)}，验证器选优 ${pct(B)}`} />
    <p className="sc-say">{say}</p>
    <div className="lab-controls" style={{ marginTop: 0 }}>
      <Slider label="抽几条推理" value={n} min={1} max={NMAX} onChange={setN} />
      <Slider label="单条做对的概率" value={p} min={.05} max={.95} step={.01} onChange={setP} format={pct} />
      <Slider label="验证器分得清对错的概率" value={q} min={.5} max={.99} step={.01} onChange={setQ} format={v => v === .5 ? '50%，瞎猜' : pct(v)} />
      <Slider label="做错的人里，答“1 元”的占" value={clump} min={0} max={1} step={.05} onChange={setClump} format={pct} />
      <button className="lab-btn primary" onClick={() => setSeed(seed + 1)}>重新抽一轮</button>
    </div>
    <div className="lab-readout"><span>投票<b>{pct(V)}</b></span><span>验证器选优<b>{pct(B)}</b></span><span>花费<b>{n} 倍算力</b></span></div>
  </LabFrame>
}

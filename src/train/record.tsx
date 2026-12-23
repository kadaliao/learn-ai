// 学习记录的两张图：遗忘曲线上的记忆、十二周脉冲记录。
import { useMemo, useState } from 'react'
import { DAY, recall, today, type Trace } from '../lib/store'
import { dyeOf, hasTopic } from '../lib/data'
import { useWidth } from '../quiz/util'

export const topicOf = (qid: string) => (qid.includes('>') ? qid.split('>')[1] : qid.split('#')[0])

/** 所有记忆都落在同一条曲线上：横轴是“过了几个稳定期”，纵轴是还记得的概率 */
export function MemoryCurve({ traces }: { traces: Record<string, Trace> }) {
  const [ref, w] = useWidth<HTMLDivElement>(), H = 220, L = 8, R = 14, T = 30, B = 30
  const now = Date.now(), MAX = 14
  const X = (k: number) => L + Math.sqrt(Math.min(k, MAX) / MAX) * (w - L - R)
  const Y = (k: number) => T + (1 - (Math.pow(0.9, k) - 0.2) / 0.8) * (H - T - B)
  const dots = useMemo(() => {
    const heap = new Map<number, number>(), out: { x: number; y: number; dye: string; due: boolean }[] = []
    if (!w) return out
    for (const [id, t] of Object.entries(traces)) {
      if (!t.good || !hasTopic(topicOf(id))) continue
      const k = Math.max(0, (now - t.last) / DAY / t.s), slot = Math.round(X(k) / 9), n = heap.get(slot) ?? 0
      heap.set(slot, n + 1); if (n > 13) continue
      const base = Y(MAX * ((slot * 9 - L) / (w - L - R)) ** 2)
      out.push({ x: slot * 9, y: n < 3 ? base - n * 9 : base + (n - 2) * 9, dye: dyeOf(topicOf(id)), due: recall(t, now) < 0.9 })
    }
    return out
  }, [traces, w])
  const line = Array.from({ length: 61 }, (_, i) => { const k = MAX * (i / 60) ** 2; return `${i ? 'L' : 'M'}${X(k).toFixed(1)} ${Y(k).toFixed(1)}` }).join('')
  const due = dots.filter(d => d.due).length
  return <div className="th-curve" ref={ref}>{w > 0 && <svg width={w} height={H} role="img" aria-label={`遗忘曲线：${dots.length} 条记忆里有 ${due} 条已经降到九成以下`}>
    <path className="area" d={`M${X(1)} ${T - 14}H${w - R}V${H - B}H${X(1)}Z`} /><path className="thr" d={`M${X(1)} ${T - 14}V${H - B}`} />
    <path className="crv" d={line} />
    {dots.map((d, i) => <circle key={i} cx={d.x} cy={d.y} r={d.due ? 4 : 3.2} fill={d.dye} opacity={d.due ? 1 : 0.55} />)}
    <text x={X(1) + (w < 420 ? 0 : 6)} y={H - 8}>该复习了</text><text x={L} y={H - 8}>刚记住</text><text x={w - R} y={H - 8} textAnchor="end">快忘光了</text>
  </svg>}</div>
}

const WEEK = ['一', '二', '三', '四', '五', '六', '日']
/** 每周一条记录线，每答一天题就有一次动作电位，幅度随题数增高 */
export function PulseRecord({ days }: { days: Record<string, number> }) {
  const [ref, w] = useWidth<HTMLDivElement>(), [on, setOn] = useState<{ r: number; c: number } | null>(null)
  const rows = useMemo(() => {
    const d = new Date(); d.setHours(12, 0, 0, 0); const wd = (d.getDay() + 6) % 7
    return Array.from({ length: 12 }, (_, r) => Array.from({ length: 7 }, (_, c) => {
      const t = new Date(d); t.setDate(d.getDate() - wd - (11 - r) * 7 + c)
      return { t, n: days[today(+t)] ?? 0, future: (11 - r) * 7 + wd - c < 0 }
    }))
  }, [days])
  const all = rows.flat(), top = Math.max(20, ...all.map(d => d.n)), total = all.reduce((s, d) => s + d.n, 0), active = all.filter(d => d.n).length
  const L = 64, P = 31, T = 62, H = T + P * 11 + 26, dw = (w - L - 6) / 7
  const label = (t: Date) => `${t.getMonth() + 1}月${t.getDate()}日`
  const x = (c: number, f = 0.5) => L + (c + f) * dw, y = (r: number) => T + r * P
  const amp = (n: number) => (n ? 9 + Math.sqrt(n / top) * 47 : 0)
  const trace = (row: typeof all, r: number) => {
    const b = y(r); let d = `M${L} ${b}`
    row.forEach((day, c) => {
      if (day.future) return
      const a = amp(day.n)
      if (a) d += `L${x(c, 0.3)} ${b}Q${x(c, 0.42)} ${b - 1} ${x(c, 0.45)} ${b - a * 0.16}L${x(c, 0.5)} ${b - a}L${x(c, 0.56)} ${b + Math.min(8, a * 0.16)}Q${x(c, 0.62)} ${b + 3} ${x(c, 0.76)} ${b}`
      d += `L${x(c, 1)} ${b}`
    })
    return d
  }
  const pick = on && rows[on.r][on.c]
  return <div className="th-pulse" ref={ref}>
    <p className="th-say" role="status">{pick ? `${label(pick.t)}，周${WEEK[on.c]}，${pick.n ? `答了 ${pick.n} 题` : '没有放电'}` : total ? `十二周里有 ${active} 天放过电，一共答了 ${total} 题` : '还是一片静息电位。答一题，这里就会跳起第一个尖峰。'}</p>
    {w > 0 && <svg width={w} height={H} aria-hidden="true" onPointerLeave={() => setOn(null)}>
      {WEEK.map((d, c) => <text key={d} x={x(c)} y={H - 4} textAnchor="middle">{d}</text>)}
      {rows.map((row, r) => { const d = trace(row, r), last = row.reduce((s, q, c) => (q.future ? s : c + 1), 0)
        return <g key={r}><path className="fill" d={`${d}V${y(r) + 9}H${L}Z`} /><path className={'ln' + (r === 11 ? ' now' : '')} d={d} />
          <text x={0} y={y(r) + 4}>{label(row[0].t)}</text>{r === 11 && <circle className="tip" cx={x(last - 1, 1)} cy={y(r)} r={4} />}</g> })}
      {pick && pick.n > 0 && <circle className="tip" cx={x(on.c)} cy={y(on.r) - amp(pick.n)} r={5} />}
      {rows.map((row, r) => row.map((q, c) => !q.future && <rect key={r + '-' + c} x={x(c, 0)} y={y(r) - P + 4} width={dw} height={P} fill="transparent" onPointerEnter={() => setOn({ r, c })} onPointerDown={() => setOn({ r, c })} />))}
    </svg>}
    <table className="sr"><caption>近十二周作答数</caption><tbody>{all.filter(d => d.n).map(d => <tr key={+d.t}><th>{label(d.t)}</th><td>{d.n} 题</td></tr>)}</tbody></table>
  </div>
}

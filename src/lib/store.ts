// 学习进度：掌握度、突触强度、遗忘曲线。全部存 localStorage。
import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import type { Question, TopicMeta } from './types'
import { getGraph, getMeta } from './data'
import { bus } from './bus'

export const DAY = 86_400_000
export interface Trace {
  /** 作答次数 / 答对次数 / 连对 */
  n: number; ok: number; streak: number
  /** 最近一次是否答对、时间戳 */
  good: boolean; last: number
  /** 稳定度（天）：过了这么多天，记住的概率降到 90% */
  s: number
}
interface State {
  traces: Record<string, Trace>
  read: Record<string, number>
  /** YYYY-MM-DD -> 当天作答数 */
  days: Record<string, number>
  sound: boolean
  answer: (q: Question, correct: boolean) => void
  markRead: (id: string) => void
  setSound: (v: boolean) => void
  exportJson: () => string
  importJson: (s: string) => void
  reset: () => void
}
const dayKey = (t = Date.now()) => { const d = new Date(t); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}` }

export const useStore = create<State>()(persist((set, get) => ({
  traces: {}, read: {}, days: {}, sound: true,
  answer(q, correct) {
    const now = Date.now(), old = get().traces[q.id]
    let s: number
    if (!old) s = correct ? 1 : 0.4
    else if (!correct) s = Math.max(0.4, old.s * 0.35)
    else {
      // 间隔效应：越接近遗忘时想起来，稳定度涨得越多；当天反复刷涨得很少
      const r = recall(old, now)
      s = old.good ? old.s * (1 + 12 * (1 - r)) : Math.max(1, old.s)
      s = Math.min(365, Math.max(old.s, s))
    }
    const t: Trace = { n: (old?.n ?? 0) + 1, ok: (old?.ok ?? 0) + (correct ? 1 : 0), streak: correct ? (old?.streak ?? 0) + 1 : 0, good: correct, last: now, s }
    const k = dayKey(now)
    set(st => ({ traces: { ...st.traces, [q.id]: t }, days: { ...st.days, [k]: (st.days[k] ?? 0) + 1 } }))
    if (!correct) bus.emit({ type: 'miss', id: q.topic })
    else if (q.edge) bus.emit({ type: 'transmit', from: q.edge[0], to: q.edge[1], strength: 1 })
    else bus.emit({ type: 'fire', id: q.topic, strength: 0.5 + q.level * 0.17 })
  },
  markRead(id) {
    if (get().read[id]) return
    set(st => ({ read: { ...st.read, [id]: Date.now() } }))
    bus.emit({ type: 'fire', id, strength: 0.6 })
  },
  setSound: sound => set({ sound }),
  exportJson: () => { const { traces, read, days } = get(); return JSON.stringify({ app: 'learn-ai', v: 1, traces, read, days }) },
  importJson(str) {
    const o = JSON.parse(str)
    if (o?.app !== 'learn-ai' || typeof o.traces !== 'object') throw new Error('这不是本站导出的进度文件')
    set({ traces: o.traces ?? {}, read: o.read ?? {}, days: o.days ?? {} })
  },
  reset: () => set({ traces: {}, read: {}, days: {} }),
}), { name: 'learn-ai-progress' }))

/** 现在还记得的概率 0..1 */
export const recall = (t: Trace, now = Date.now()) => Math.pow(0.9, (now - t.last) / DAY / t.s)
/** 该复习了：答错过还没补上，或记忆降到 90% 以下 */
export const isDue = (t: Trace, now = Date.now()) => !t.good || recall(t, now) < 0.9

type Snap = Pick<State, 'traces' | 'read'>
/** 掌握度 0..1：读过占 15%，答对八成题即满 */
export function mastery(st: Snap, m: TopicMeta): number {
  let good = 0
  for (let i = 0; i < m.quizCount; i++) if (st.traces[`${m.id}#${i}`]?.good) good++
  const quiz = m.quizCount ? Math.min(1, good / (m.quizCount * 0.8)) : 0
  return (st.read[m.id] ? 0.15 : 0) + 0.85 * quiz
}
/** 记忆鲜活度 0..1：没答过题时为 1 */
export function vitality(st: Snap, m: TopicMeta, now = Date.now()): number {
  let sum = 0, n = 0
  for (let i = 0; i < m.quizCount; i++) { const t = st.traces[`${m.id}#${i}`]; if (t?.good) { sum += recall(t, now); n++ } }
  return n ? sum / n : 1
}
/** 突触强度 0..1：突触题答对占大头，两端都掌握（共同激活）也会加固 */
export function synapse(st: Snap, from: string, to: string, now = Date.now()): number {
  const t = st.traces[`${from}>${to}`]
  const link = t?.good ? 0.35 + 0.25 * recall(t, now) : 0
  const hebb = Math.min(mastery(st, getMeta(from)), mastery(st, getMeta(to)))
  return Math.min(1, link + 0.4 * hebb)
}
export function overall(st: Snap) {
  const g = getGraph(); let lit = 0, sum = 0, syn = 0, edges = 0
  for (const n of g.nodes) {
    const m = mastery(st, n); sum += m; if (m >= 0.8) lit++
    for (const p of n.prereqs) { edges++; if (synapse(st, p, n.id) >= 0.3) syn++ }
  }
  return { total: g.nodes.length, mastered: lit, progress: sum / g.nodes.length, synapses: syn, edges }
}
export const today = dayKey

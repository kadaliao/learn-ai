// 三个面板共用的小工具。
import { useLayoutEffect, useRef, useState, type CSSProperties } from 'react'
import { dyeOf, hasTopic } from '../lib/data'

export function shuffle<T>(a: readonly T[]): T[] {
  const r = [...a]
  for (let i = r.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [r[i], r[j]] = [r[j], r[i]] }
  return r
}
/** 换染料时，派生色要在同一个元素上重新计算，否则会继承 :root 上算好的那份。 */
// 黄色与靛墨混合会变成灰，单独给一支赭墨
const INK: Record<string, string> = { '#ffe25a': '#6a5000' }
export const dyeVars = (dye: string) => ({
  '--dye': dye,
  '--dye-ink': INK[dye] ?? `color-mix(in oklab, ${dye} 38%, #1d1247)`,
  '--dye-wash': `color-mix(in oklab, ${dye} 22%, var(--paper))`,
}) as CSSProperties
export const topicDye = (id: string) => dyeVars(hasTopic(id) ? dyeOf(id) : '#b18cff')

/** 元素宽度，随容器变化 */
export function useWidth<T extends Element>() {
  const ref = useRef<T>(null), [w, setW] = useState(0)
  useLayoutEffect(() => {
    const el = ref.current; if (!el) return
    setW(el.clientWidth)
    const ro = new ResizeObserver(() => setW(el.clientWidth)); ro.observe(el)
    return () => ro.disconnect()
  }, [])
  return [ref, w] as const
}
/** 由字符串得到可复现的随机数序列 */
export function seeded(s: string) {
  let h = 2166136261
  for (const c of s) h = Math.imul(h ^ c.charCodeAt(0), 16777619)
  return () => { h = Math.imul(h ^ (h >>> 15), 2246822507); h = Math.imul(h ^ (h >>> 13), 3266489909); h ^= h >>> 16; return (h >>> 0) / 4294967296 }
}
export const calm = () => matchMedia('(prefers-reduced-motion: reduce)').matches

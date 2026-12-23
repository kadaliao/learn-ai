// 实验共用小工具。
import { useEffect, useRef, type ReactNode } from 'react'

export function LabFrame({ title, hint, children }: { title: string; hint: ReactNode; children: ReactNode }) {
  return <section className="lab" aria-label={`互动实验：${title}`}><h3 className="lab-title">{title}</h3><p className="lab-hint">{hint}</p>{children}</section>
}
export function Slider({ label, value, min, max, step = 1, onChange, format }: {
  label: string; value: number; min: number; max: number; step?: number; onChange: (v: number) => void; format?: (v: number) => string
}) {
  return <label className="lab-slider"><span>{label}</span><output>{format ? format(value) : value}</output>
    <input type="range" min={min} max={max} step={step} value={value} onChange={e => onChange(+e.target.value)} /></label>
}
export const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches
/** 可见时才跑的动画循环；run=false 时停。回调参数为帧间隔秒数（≤0.05）。 */
export function useLoop(cb: (dt: number) => void, run = true, target?: React.RefObject<Element | null>) {
  const f = useRef(cb); f.current = cb
  useEffect(() => {
    if (!run) return
    let raf = 0, last = performance.now(), visible = true
    const io = target?.current ? new IntersectionObserver(e => { visible = e[0].isIntersecting }) : null
    if (io) io.observe(target!.current!)
    const tick = (t: number) => { raf = requestAnimationFrame(tick); const dt = Math.min(0.05, (t - last) / 1000); last = t; if (visible) f.current(dt) }
    raf = requestAnimationFrame(tick)
    return () => { cancelAnimationFrame(raf); io?.disconnect() }
  }, [run])
}
/** 高清画布：返回 ref；draw 用 CSS 像素坐标。容器变宽或 deps 变化时重画。 */
export function useCanvas(height: number | ((w: number) => number), draw: (c: CanvasRenderingContext2D, w: number, h: number) => void, deps: unknown[]) {
  const ref = useRef<HTMLCanvasElement>(null), d = useRef(draw); d.current = draw
  const paint = useRef(() => {})
  useEffect(() => {
    const el = ref.current!, parent = el.parentElement!
    paint.current = () => {
      const cs = getComputedStyle(parent), w = Math.max(80, Math.floor(parent.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight)))
      const h = typeof height === 'function' ? height(w) : height, r = Math.min(2, devicePixelRatio || 1)
      if (el.width !== Math.round(w * r) || el.height !== Math.round(h * r)) { el.width = Math.round(w * r); el.height = Math.round(h * r); el.style.width = w + 'px'; el.style.height = h + 'px' }
      const c = el.getContext('2d')!; c.setTransform(r, 0, 0, r, 0, 0); c.clearRect(0, 0, w, h); c.save(); d.current(c, w, h); c.restore()
    }
    const ro = new ResizeObserver(() => paint.current()); ro.observe(parent)
    return () => ro.disconnect()
  }, [])
  useEffect(() => { paint.current() }, deps)
  return { ref, repaint: () => paint.current() }
}
/** 画布里要用的颜色（与 base.css 一致） */
export const C = { field: '#0b0820', panel: '#161031', raised: '#241b49', line: '#3a2f66', glow: '#ece8ff', haze: '#a49bd0', mist: '#6d639c', cyan: '#5cc8ff', green: '#4dffa1', orange: '#ff9d45', pink: '#ff5583', yellow: '#ffe25a', violet: '#b18cff' }
export const rng = (s = 1) => () => { s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
export const gauss = (r: () => number) => Math.sqrt(-2 * Math.log(r() || 1e-9)) * Math.cos(2 * Math.PI * r())

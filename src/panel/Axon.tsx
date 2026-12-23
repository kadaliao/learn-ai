// 正文左侧的轴突：传入的树突汇到胞体，髓鞘随小节分段，读到哪信号就走到哪，末端再分叉。
import { useEffect, useId, useImperativeHandle, useLayoutEffect, useRef, useState, type Ref } from 'react'

export interface AxonHandle { light(y: number): void }
interface Geo { h: number; g: number; soma: number; end: number; heads: number[]; ins: number[]; outs: number[] }
const wave = (y: number, amp: number) => Math.sin(y / 150) * amp + Math.sin(y / 61 + 1) * amp * 0.45

export function Axon({ mastery, ins, outs, handle, watch }: {
  mastery: number; ins: number[]; outs: number[]; handle: Ref<AxonHandle>; watch: unknown
}) {
  const [geo, setGeo] = useState<Geo | null>(null)
  const uid = useId().replace(/[^\w]/g, ''), clip = useRef<SVGRectElement>(null), pulse = useRef<SVGGElement>(null), svg = useRef<SVGSVGElement>(null), y = useRef(0)
  useLayoutEffect(() => {
    const el = svg.current!.parentElement!
    const read = () => {
      const top = el.getBoundingClientRect().top
      const mid = (s: string) => [...el.querySelectorAll(s)].map(n => { const r = n.getBoundingClientRect(); return r.top - top + Math.min(r.height / 2, 30) })
      const at = (s: string) => { const n = el.querySelector(s); return n ? n.getBoundingClientRect().top - top : 0 }
      setGeo({ h: el.offsetHeight, g: parseFloat(getComputedStyle(el).paddingLeft), soma: at('.tp-start') + 16, end: at('.tp-out') + 20, heads: mid('.md h2'), ins: mid('[data-in]'), outs: mid('[data-out]') })
    }
    read(); const ro = new ResizeObserver(read); ro.observe(el)
    return () => ro.disconnect()
  }, [watch])
  const x0 = geo ? geo.g * 0.42 : 0, amp = geo ? Math.min(4.5, geo.g * 0.07) : 0
  const place = () => {
    if (!geo) return
    const v = Math.max(geo.soma, Math.min(geo.end, y.current))
    clip.current?.setAttribute('height', String(y.current >= geo.end ? geo.h : v))
    pulse.current?.setAttribute('transform', `translate(${x0 + wave(v, amp)} ${v})`)
    pulse.current?.setAttribute('opacity', v <= geo.soma + 24 || v >= geo.end ? '0' : '1')
  }
  useImperativeHandle(handle, () => ({ light(v) { y.current = v; place() } }))
  useEffect(place)
  if (!geo) return <svg ref={svg} className="tp-axon" width={0} height={0} aria-hidden="true" />
  const big = geo.g > 44, R = big ? 21 : 11
  const line = (a: number, b: number) => { let d = ''; for (let t = a; ; t = Math.min(b, t + 22)) { d += `${d ? 'L' : 'M'}${(x0 + wave(t, amp)).toFixed(1)} ${t.toFixed(1)}`; if (t >= b) return d } }
  const stops = [geo.soma + R, ...geo.heads.filter(t => t > geo.soma + 60 && t < geo.end), geo.end]
  const sheath = stops.slice(1).map((b, i) => (b - stops[i] > 40 ? line(stops[i] + 15, b - 15) : '')).filter(Boolean)
  const spread = (n: number) => Math.min(big ? 4.2 : 2.2, (geo.g * 0.5) / Math.max(1, n))
  const inPath = (t: number, i: number, n: number) => { const x = x0 + (i - (n - 1) / 2) * spread(n), r = Math.min(16, geo.g - x - 4); return `M${geo.g - 4} ${t}H${x + r}Q${x} ${t} ${x} ${t + r}V${geo.soma - R - 14}Q${x} ${geo.soma - R} ${x0 + wave(geo.soma, amp)} ${geo.soma}` }
  const outPath = (t: number, i: number, n: number) => { const x = x0 + ((n - 1) / 2 - i) * spread(n), r = Math.min(16, geo.g - x - 4); return `M${x0 + wave(geo.end, amp)} ${geo.end}Q${x} ${geo.end + 14} ${x} ${geo.end + 26}V${t - r}Q${x} ${t} ${x + r} ${t}H${geo.g - 6}` }
  const width = (s: number) => 1.3 + s * (big ? 3.4 : 2)
  const trunk = (cls: string) => <g className={cls}>
    {sheath.map((d, i) => <path key={i} className="sheath" d={d} />)}
    <path className="core" d={line(geo.soma, geo.end)} />
    {stops.slice(1, -1).map(t => <circle key={t} className="node" cx={x0 + wave(t, amp)} cy={t} r={big ? 4.5 : 3.2} />)}
  </g>
  const sx = x0 + wave(geo.soma, amp), k = R / 21
  const blob = 'M-4-23C-2-27 4-27 6-22 8-12 13-4 20 5 24 11 21 18 14 17 8 16 5 18 2 22 0 25-3 24-5 20-8 16-12 17-17 17-23 16-24 9-19 3-12-4-6-12-4-23Z'
  return <svg ref={svg} className={'tp-axon' + (big ? ' big' : '')} width={geo.g} height={geo.h} aria-hidden="true">
    <defs><clipPath id={uid + 'c'}><rect ref={clip} x={-20} y={0} width={geo.g + 40} height={geo.soma} /></clipPath>
      <clipPath id={uid + 's'}><rect x={-24} y={24 - 50 * mastery} width={48} height={60} /></clipPath></defs>
    {geo.ins.map((t, i) => <g key={i} className={'in' + (ins[i] >= 0.05 ? ' live' : '')}><path d={inPath(t, i, geo.ins.length)} strokeWidth={width(ins[i] ?? 0)} /></g>)}
    {trunk('off')}
    <g clipPath={`url(#${uid}c)`}>{trunk('lit')}</g>
    {geo.outs.map((t, i) => <g key={i} className={'out' + (outs[i] >= 0.05 ? ' live' : '')}><path d={outPath(t, i, geo.outs.length)} strokeWidth={width(outs[i] ?? 0)} /><circle cx={geo.g - 7} cy={t} r={big ? 4.5 : 3} /></g>)}
    <g className="soma" transform={`translate(${sx} ${geo.soma}) scale(${k})`}><path className="hull" d={blob} /><g clipPath={`url(#${uid}s)`}><path className="dyeing" d={blob} /></g><path className="rim" d={blob} /><circle cx={0} cy={5} r={5} /></g>
    <g className="pulse" ref={pulse}><circle r={big ? 13 : 8} /><circle r={big ? 5 : 3.6} /></g>
  </svg>
}

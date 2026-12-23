// 头部插图：优先用脑区插图；没有时，按知识点 id 长出一枚独一无二的神经元墨线图。
import { useEffect, useMemo, useState } from 'react'
import { seeded } from '../quiz/util'

const missing = new Set<string>()
function grow(id: string) {
  const r = seeded(id), out: { d: string; w: number }[] = []
  const limb = (x: number, y: number, a: number, len: number, w: number, depth: number) => {
    const bend = (r() - 0.5) * 0.7, x1 = x + Math.cos(a) * len, y1 = y + Math.sin(a) * len
    const cx = x + Math.cos(a + bend) * len * 0.55, cy = y + Math.sin(a + bend) * len * 0.55
    out.push({ d: `M${x.toFixed(1)} ${y.toFixed(1)}Q${cx.toFixed(1)} ${cy.toFixed(1)} ${x1.toFixed(1)} ${y1.toFixed(1)}`, w })
    if (depth) for (let k = 0, n = r() < 0.25 ? 3 : 2; k < n; k++) limb(x1, y1, a + (k - (n - 1) / 2) * (0.55 + r() * 0.5) + (r() - 0.5) * 0.3, len * (0.62 + r() * 0.24), w * 0.62, depth - 1)
  }
  const n = 5 + Math.floor(r() * 3), a0 = r() * 6.28
  for (let i = 0; i < n; i++) limb(520 + Math.cos(a0 + (i / n) * 6.28) * 16, 170 + Math.sin(a0 + (i / n) * 6.28) * 14, a0 + (i / n) * 6.28 + (r() - 0.5) * 0.4, 48 + r() * 34, 5, 4)
  return out
}
export function Specimen({ id, region }: { id: string; region: string }) {
  const src = `${import.meta.env.BASE_URL}art/${region}.webp`
  const [art, setArt] = useState<'wait' | 'ok' | 'none'>(missing.has(src) ? 'none' : 'wait')
  useEffect(() => {
    if (missing.has(src)) return setArt('none')
    let live = true; setArt('wait')
    const im = new Image()
    im.onload = () => live && setArt('ok')
    im.onerror = () => { missing.add(src); if (live) setArt('none') }
    im.src = src
    return () => { live = false }
  }, [src])
  const limbs = useMemo(() => (art === 'none' ? grow(id) : []), [art, id])
  if (art === 'ok') return <div className="tp-art" style={{ backgroundImage: `url("${src}")` }} aria-hidden="true" />
  if (art === 'wait') return null
  return <svg className="tp-art drawn" viewBox="0 0 760 340" preserveAspectRatio="xMaxYMid slice" aria-hidden="true">
    {limbs.map((l, i) => <path key={i} d={l.d} strokeWidth={l.w} />)}
    <path className="cell" d="M497 158c6-16 24-20 38-12 14 6 16 22 8 34-10 13-32 14-42 4-7-7-7-17-4-26Z" /><circle cx={519} cy={168} r={6} />
  </svg>
}

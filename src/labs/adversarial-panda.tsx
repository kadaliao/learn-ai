// 欺骗分类器：浏览器里现场训练一个 256→40→12 的小网络，再对它做真实的 FGSM 攻击与对抗训练。
import { useEffect, useMemo, useState } from 'react'
import { C, LabFrame, Slider, gauss, rng, useCanvas } from './kit'
import './adversarial-panda.css'

const DIGITS = ['01110100011001110101110011000101110', '00100011000010000100001000010001110', '01110100010000100010001000100011111', '11111000100010000010000011000101110', '00010001100101010010111110001000010', '11111100001111000001000011000101110', '00110010001000011110100011000101110', '11111000010001000100010000100001000', '01110100011000101110100011000101110', '01110100011000101111000010001001100']
const PANDA = ['099000000990', '999000000999', '999999999999', '099999999990', '099999999990', '990099990099', '900009900009', '900909909009', '990099990099', '999990099999', '009999999900', '000099990000'], GIBBON = ['000044440000', '004499994400', '044999999440', '049944449940', '994499994499', '999099990999', '949999999949', '049990099940', '044999999440', '004900009400', '000499994000', '000044440000']
const NAMES = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '熊猫', '长臂猿'], say1 = (i: number) => i < 10 ? `数字 ${i}` : NAMES[i]
const SHAPE = [...DIGITS.map(g => ({ w: 5, h: 7, d: [...g].map(Number) })), ...[PANDA, GIBBON].map(a => ({ w: 12, h: 12, d: a.flatMap(l => [...l].map(x => +x / 9)) }))]
const S = 16, D = S * S, H = 40, K = 12
type Vec = Float64Array
interface Net { a: Vec; b: Vec; c: Vec; d: Vec }
function sample(c: number, r: () => number, j = 1): Vec { // 随机缩放、旋转、倾斜、位移的字形
  const p = SHAPE[c], o = new Float64Array(D), sc = (c > 9 ? 1.12 : 1.75) * (1 + (r() - .5) * .3 * j), an = (r() - .5) * .45 * j, sx = (r() - .5) * 2.6 * j, sy = (r() - .5) * 2.6 * j, sh = (r() - .5) * .4 * j, ink = 1 - .25 * r() * j
  const q = (m: number, n: number) => m < 0 || n < 0 || m >= p.w || n >= p.h ? 0 : p.d[n * p.w + m]
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const u = x - 7.5 - sx, v = y - 7.5 - sy, a = (Math.cos(an) * u + Math.sin(an) * v) / sc, b = (Math.cos(an) * v - Math.sin(an) * u) / sc, X = a + sh * b + (p.w - 1) / 2, Y = b + (p.h - 1) / 2, i = Math.floor(X), k = Math.floor(Y), fx = X - i, fy = Y - k
    const z = (q(i, k) * (1 - fx) + q(i + 1, k) * fx) * (1 - fy) + (q(i, k + 1) * (1 - fx) + q(i + 1, k + 1) * fx) * fy
    o[y * S + x] = Math.max(0, Math.min(1, z * ink + gauss(r) * .04 * j))
  }
  return o
}
const make = (): Net => { const r = rng(3); return { a: Float64Array.from({ length: H * D }, () => gauss(r) * .08), b: new Float64Array(H), c: Float64Array.from({ length: K * H }, () => gauss(r) * .15), d: new Float64Array(K) } }
function forward(m: Net, x: Vec) {
  const h = new Float64Array(H), p = new Float64Array(K); let mx = -Infinity, s = 0
  for (let i = 0; i < H; i++) { let t = m.b[i]; const o = i * D; for (let j = 0; j < D; j++) t += m.a[o + j] * x[j]; h[i] = t > 0 ? t : 0 }
  for (let k = 0; k < K; k++) { let t = m.d[k]; for (let i = 0; i < H; i++) t += m.c[k * H + i] * h[i]; p[k] = t; if (t > mx) mx = t }
  for (let k = 0; k < K; k++) s += p[k] = Math.exp(p[k] - mx)
  for (let k = 0; k < K; k++) p[k] /= s
  return { h, p }
}
function inputGrad(m: Net, x: Vec, y: number) { const f = forward(m, x), g = new Float64Array(D); for (let i = 0; i < H; i++) if (f.h[i] > 0) { let e = 0; for (let k = 0; k < K; k++) e += (f.p[k] - (k === y ? 1 : 0)) * m.c[k * H + i]; const o = i * D; for (let j = 0; j < D; j++) g[j] += e * m.a[o + j] } return g }
const shift = (x: Vec, dir: Vec, e: number) => x.map((v, i) => Math.max(0, Math.min(1, v + e * dir[i])))
function sgd(m: Net, x: Vec, y: number, lr: number) {
  const f = forward(m, x), e = f.p.slice(); e[y] -= 1
  for (let i = 0; i < H; i++) if (f.h[i] > 0) { let t = 0; for (let k = 0; k < K; k++) t += e[k] * m.c[k * H + i]; const o = i * D; for (let j = 0; j < D; j++) m.a[o + j] -= lr * t * x[j]; m.b[i] -= lr * t; for (let k = 0; k < K; k++) m.c[k * H + i] -= lr * e[k] * f.h[i] }
  for (let k = 0; k < K; k++) m.d[k] -= lr * e[k]
}
const argmax = (p: Vec) => p.reduce((b, v, i) => v > p[b] ? i : b, 0)
const cache: { plain?: Net; robust?: Net } = {}
/** 分段训练，不卡界面 */
function trainAsync(robust: boolean, progress: (f: number) => void, done: (m: Net) => void) {
  const m = make(), r = rng(5), n = robust ? 14000 : 8000; let i = 0, stop = false
  const go = () => { if (stop) return; const t = performance.now(); while (i < n && performance.now() - t < 24) { const y = Math.floor(r() * K); let x = sample(y, r); if (robust && i > 2000 && r() < .8) { const aimed = r() < .6, g = inputGrad(m, x, aimed ? (y + 1 + Math.floor(r() * 11)) % K : y); x = shift(x, g.map(v => aimed ? -Math.sign(v) : Math.sign(v)), .25 * r()) } sgd(m, x, y, .03 * (1 - i / n * .8)); i++ } if (i < n) { progress(i / n); setTimeout(go, 0) } else done(m) }
  setTimeout(go, 0); return () => { stop = true }
}
const TEST = (() => { let t: Vec[] | null = null; return () => t ??= ((r) => Array.from({ length: 240 }, (_, i) => sample(i % K, r)))(rng(99)) })()
/** 对 240 张没见过的图做同样大小的攻击（不指定目标），还能认对多少 */
function testAcc(m: Net, e: number, noise: boolean) { const r = rng(5); let ok = 0; TEST().forEach((x, i) => { const y = i % K; if (argmax(forward(m, e ? shift(x, noise ? x.map(() => r() < .5 ? -1 : 1) : inputGrad(m, x, y).map(Math.sign), e) : x).p) === y) ok++ }); return ok / 240 }

export default function AdversarialPanda() {
  const [net, setNet] = useState<Net | undefined>(cache.plain), [prog, setProg] = useState(0), [mode, setMode] = useState<'plain' | 'robust'>('plain')
  const [cls, setCls] = useState(10), [variant, setVariant] = useState(9), [eps, setEps] = useState(.12), [target, setTarget] = useState(11), [noise, setNoise] = useState(false)
  useEffect(() => { if (cache[mode]) { setNet(cache[mode]); return } setProg(0); return trainAsync(mode === 'robust', setProg, m => { cache[mode] = m; setNet(m); setProg(1) }) }, [mode])
  const ready = !!net && net === cache[mode], x = useMemo(() => sample(cls, rng(variant * 31 + cls), variant === 1 ? .15 : .9), [cls, variant]), aim = target === cls ? -1 : target
  const r = useMemo(() => {
    if (!net) return null
    const g = inputGrad(net, x, aim < 0 ? cls : aim), rr = rng(variant * 7 + cls), dir = noise ? x.map(() => rr() < .5 ? -1 : 1) : g.map(v => aim < 0 ? Math.sign(v) : -Math.sign(v))
    let min = 0; for (let e = .01; e <= .5; e += .01) if (argmax(forward(net, shift(x, dir, e)).p) !== cls) { min = e; break }
    return { dir, min, p0: forward(net, x).p }
  }, [net, x, cls, aim, noise, variant])
  const adv = r ? shift(x, r.dir, eps) : x, p1 = net ? forward(net, adv).p : null, acc = useMemo(() => net ? testAcc(net, 0, false) : 0, [net]), hurt = useMemo(() => net ? testAcc(net, eps, noise) : 0, [net, eps, noise])
  const y0 = r ? argmax(r.p0) : -1, y1 = p1 ? argmax(p1) : -1, flip = y1 !== cls
  const { ref } = useCanvas(w => Math.round((w - 52) / 3), (c, w) => {
    const P = (w - 52) / 3, s = P / S, img = (ox: number, f: (i: number) => string) => { c.save(); c.beginPath(); c.roundRect(ox, 0, P, P, [4, P * .14, 4, P * .14]); c.clip(); for (let i = 0; i < D; i++) { c.fillStyle = f(i); c.fillRect(ox + i % S * s, Math.floor(i / S) * s, s + .6, s + .6) } c.restore() }
    const ink = (v: number) => `rgb(${11 + v * 225 | 0},${8 + v * 224 | 0},${32 + v * 223 | 0})`
    img(0, i => ink(x[i])); img(P + 26, i => { const d = r ? r.dir[i] : 0; return d === 0 || !eps ? '#1c1540' : d > 0 ? C.cyan : C.pink }); img(2 * P + 52, i => ink(adv[i]))
    c.fillStyle = C.haze; c.font = '20px sans-serif'; c.textAlign = 'center'; c.fillText('+', P + 13, P / 2 + 7); c.fillText('=', 2 * P + 39, P / 2 + 7)
  }, [x, r, eps])
  const show = r && p1 ? [...new Set([cls, y1, ...(aim >= 0 ? [aim] : []), ...[...p1.keys()].sort((a, b) => p1[b] - p1[a])])].slice(0, 4) : []
  const say = !ready || !r ? (mode === 'robust' ? `正在打疫苗：一边攻击它，一边教它认对，${Math.round(prog * 100)}%。` : `正在你的浏览器里训练分类器，${Math.round(prog * 100)}%。`)
    : y0 !== cls ? '这张没加扰动它就认错了，换一种写法吧。' : noise ? (flip ? '扰动大到这个份上，随机噪声也能让它看花眼。' : `每个像素照样挪了 ${eps.toFixed(2)}，但方向是随机的，它几乎不为所动。危险的不是噪声的大小，是方向。`)
      : flip ? `每个像素最多只动了 ${Math.round(eps * 100)}%，你看还是${say1(cls)}，它却有 ${Math.round(p1![y1] * 100)}% 的把握说是${say1(y1)}。${cls === 10 && y1 === 11 ? '这正是 2014 年那张著名论文插图的翻版。' : ''}`
        : eps === 0 ? '还没加扰动，它认得很准。慢慢调大 ε。' : `它还没上当，${p1![cls] > .985 ? `仍然一口咬定是${say1(cls)}` : `但对${say1(cls)}的把握从 ${Math.round(r.p0[cls] * 100)}% 变成了 ${Math.round(p1![cls] * 100)}%`}。${r.min ? `这张图加到 ε = ${r.min.toFixed(2)} 就会翻。` : ''}${mode === 'robust' ? '疫苗有用，但只是把门槛抬高，没有把门焊死。' : ''}`
  return <LabFrame title="欺骗分类器" hint="左边是原图，中间是算出来的扰动（只画方向，青色加亮、粉色压暗），右边是相加的结果。分类器很小，但它的权重、梯度和攻击都是真的。">
    <div className="ap-pick" role="group" aria-label="选一张图">{NAMES.map((n, i) => <button key={n} className="lab-btn" aria-pressed={cls === i} onClick={() => { setCls(i); setVariant(i === 10 ? 9 : 2) }}>{n}</button>)}<button className="lab-btn" onClick={() => setVariant(variant + 1)}>换一种写法</button></div>
    <canvas ref={ref} style={{ touchAction: 'pan-y' }} role="img" aria-label="原图、扰动与对抗样本" />
    <div className="ap-names"><span><b>{ready && y0 >= 0 ? NAMES[y0] : '…'}</b>{ready && r ? `把握 ${Math.round(r.p0[y0] * 100)}%` : '训练中'}</span><span><b>ε = {eps.toFixed(2)}</b>{noise ? '随机方向' : '梯度的方向'}</span><span><b className={ready && flip ? 'flip' : ''}>{ready && y1 >= 0 ? NAMES[y1] : '…'}</b>{ready && p1 ? `把握 ${Math.round(p1[y1] * 100)}%` : '训练中'}</span></div>
    <p className="ap-say">{say}</p>
    <div className="lab-controls" style={{ marginTop: 0 }}>
      <Slider label="扰动大小 ε" value={eps} min={0} max={.4} step={.01} onChange={setEps} format={v => v.toFixed(2)} />
      <label className="ap-t">骗它说成 <select value={aim} onChange={e => setTarget(+e.target.value)}><option value={-1}>随便什么，错就行</option>{NAMES.map((n, i) => i !== cls && <option key={n} value={i}>{n}</option>)}</select></label>
      <button className="lab-btn" aria-pressed={noise} onClick={() => setNoise(!noise)}>改用随机噪声</button>
    </div>
    {r && p1 && <><div className="ap-bars">{show.map(k => [<span key={k}>{NAMES[k]}</span>, <div key={k + 'b'}><i style={{ width: `${r.p0[k] * 100}%`, background: C.mist }} /><i style={{ width: `${p1[k] * 100}%`, background: k === cls ? C.green : C.pink }} /></div>, <output key={k + 'o'}>{Math.round(p1[k] * 100)}%</output>])}</div><p className="ap-key">灰条是原图的把握，彩条是加扰动之后的。</p></>}
    <div className="lab-controls"><button className="lab-btn" aria-pressed={mode === 'plain'} onClick={() => setMode('plain')}>普通分类器</button><button className="lab-btn" aria-pressed={mode === 'robust'} onClick={() => setMode('robust')}>打过疫苗的（对抗训练）</button></div>
    <div className="lab-readout"><span>240 张新图，干净时认对<b>{ready ? Math.round(acc * 100) + '%' : '…'}</b></span><span>同样扰动后认对<b>{ready ? Math.round(hurt * 100) + '%' : '…'}</b></span><span>翻转这张图要<b>{ready && r ? (r.min ? `ε = ${r.min.toFixed(2)}` : 'ε > 0.50') : '…'}</b></span></div>
  </LabFrame>
}

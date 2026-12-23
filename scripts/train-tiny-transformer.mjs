// 手写自动求导，训练 1/2/3 层 × 1/2/4 头的小 Transformer（d=12），供 transformer-anatomy 实验使用。
// 用法：node scripts/train-tiny-transformer.mjs src/labs/transformer-anatomy.weights.ts（约 2 分钟）
import fs from 'fs'
let S = 7; const rnd = () => { S = (S + 0x6d2b79f5) | 0; let t = Math.imul(S ^ (S >>> 15), 1 | S); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
const gs = () => Math.sqrt(-2 * Math.log(rnd() || 1e-9)) * Math.cos(6.283185 * rnd())
class T { constructor(r, c, d) { this.r = r; this.c = c; this.d = d || new Float64Array(r * c); this.g = new Float64Array(r * c) } }
let tape = []
const mk = (r, c, back) => { const t = new T(r, c); tape.push(() => back(t)); return t }
function mul(a, b) { const o = mk(a.r, b.c, o => { for (let i = 0; i < a.r; i++) for (let k = 0; k < a.c; k++) { let s = 0; const av = a.d[i * a.c + k]; for (let j = 0; j < b.c; j++) { const g = o.g[i * o.c + j]; s += g * b.d[k * b.c + j]; b.g[k * b.c + j] += g * av } a.g[i * a.c + k] += s } }); for (let i = 0; i < a.r; i++) for (let k = 0; k < a.c; k++) { const av = a.d[i * a.c + k]; for (let j = 0; j < b.c; j++) o.d[i * o.c + j] += av * b.d[k * b.c + j] } return o }
function add(a, b) { const bc = b.r === 1 && a.r > 1; const o = mk(a.r, a.c, o => { for (let i = 0; i < o.d.length; i++) { a.g[i] += o.g[i]; b.g[bc ? i % a.c : i] += o.g[i] } }); for (let i = 0; i < o.d.length; i++) o.d[i] = a.d[i] + b.d[bc ? i % a.c : i]; return o }
function tr(a) { const o = mk(a.c, a.r, o => { for (let i = 0; i < a.r; i++) for (let j = 0; j < a.c; j++) a.g[i * a.c + j] += o.g[j * a.r + i] }); for (let i = 0; i < a.r; i++) for (let j = 0; j < a.c; j++) o.d[j * a.r + i] = a.d[i * a.c + j]; return o }
function pick(a, ids) { const o = mk(ids.length, a.c, o => ids.forEach((id, i) => { for (let j = 0; j < a.c; j++) a.g[id * a.c + j] += o.g[i * a.c + j] })); ids.forEach((id, i) => { for (let j = 0; j < a.c; j++) o.d[i * a.c + j] = a.d[id * a.c + j] }); return o }
function cols(a, s, n) { const o = mk(a.r, n, o => { for (let i = 0; i < a.r; i++) for (let j = 0; j < n; j++) a.g[i * a.c + s + j] += o.g[i * n + j] }); for (let i = 0; i < a.r; i++) for (let j = 0; j < n; j++) o.d[i * n + j] = a.d[i * a.c + s + j]; return o }
function cat(xs) { const c = xs.reduce((s, x) => s + x.c, 0), r = xs[0].r; const o = mk(r, c, o => { let s = 0; for (const x of xs) { for (let i = 0; i < r; i++) for (let j = 0; j < x.c; j++) x.g[i * x.c + j] += o.g[i * c + s + j]; s += x.c } }); let s = 0; for (const x of xs) { for (let i = 0; i < r; i++) for (let j = 0; j < x.c; j++) o.d[i * c + s + j] = x.d[i * x.c + j]; s += x.c } return o }
function relu(a) { const o = mk(a.r, a.c, o => { for (let i = 0; i < o.d.length; i++) if (a.d[i] > 0) a.g[i] += o.g[i] }); for (let i = 0; i < o.d.length; i++) o.d[i] = Math.max(0, a.d[i]); return o }
function rms(a, g) { // RMSNorm * gain
  const n = new Float64Array(a.r); const o = mk(a.r, a.c, o => { for (let i = 0; i < a.r; i++) { let dot = 0; for (let j = 0; j < a.c; j++) { const k = i * a.c + j; g.g[j] += o.g[k] * a.d[k] / n[i]; dot += o.g[k] * g.d[j] * a.d[k] } for (let j = 0; j < a.c; j++) { const k = i * a.c + j; a.g[k] += o.g[k] * g.d[j] / n[i] - dot * a.d[k] / (a.c * n[i] ** 3) } } })
  for (let i = 0; i < a.r; i++) { let s = 0; for (let j = 0; j < a.c; j++) s += a.d[i * a.c + j] ** 2; n[i] = Math.sqrt(s / a.c + 1e-6); for (let j = 0; j < a.c; j++) o.d[i * a.c + j] = a.d[i * a.c + j] / n[i] * g.d[j] } return o
}
function maskSoft(a, k, causal) { const o = mk(a.r, a.c, o => { for (let i = 0; i < a.r; i++) { let s = 0; for (let j = 0; j < a.c; j++) s += o.g[i * a.c + j] * o.d[i * a.c + j]; for (let j = 0; j < a.c; j++) a.g[i * a.c + j] += k * o.d[i * a.c + j] * (o.g[i * a.c + j] - s) } }); for (let i = 0; i < a.r; i++) { const m = causal ? i + 1 : a.c; let mx = -1e9, z = 0; for (let j = 0; j < m; j++) mx = Math.max(mx, a.d[i * a.c + j] * k); for (let j = 0; j < m; j++) z += o.d[i * a.c + j] = Math.exp(a.d[i * a.c + j] * k - mx); for (let j = 0; j < m; j++) o.d[i * a.c + j] /= z } return o }

const V = ['小猫', '小狗', '兔子', '熊猫', '饿', '困', '了', '，', '它', '想', '吃', '睡觉', '鱼', '骨头', '萝卜', '竹子', '。', '爱']
const id = Object.fromEntries(V.map((w, i) => [w, i])), A = V.slice(0, 4), F = V.slice(12, 16)
const enc = s => s.split(' ').map(w => id[w])
const data = []
A.forEach((a, i) => {
  data.push(enc(`${a} 饿 了 ， 它 想 吃 ${F[i]} 。`), enc(`${a} 困 了 ， 它 想 睡觉 。`), enc(`${a} 爱 吃 ${F[i]} 。`), enc(`${a} 饿 了 。`), enc(`${a} 困 了 。`))
  A.forEach((b, j) => { if (i !== j) data.push(enc(`${a} 爱 吃 ${F[i]} ， ${b} 爱 吃 ${F[j]} 。`), enc(`${a} 饿 了 ， ${b} 困 了 。`), enc(`${a} 困 了 ， ${b} 爱 吃 ${F[j]} 。`)) })
})
const D = 12, FF = 48, CTX = 12
function init(L, H) {
  const P = {}, W = (n, r, c, s) => { P[n] = new T(r, c); for (let i = 0; i < r * c; i++) P[n].d[i] = gs() * s }, G = n => { P[n] = new T(1, D); P[n].d.fill(1) }
  W('E', V.length, D, .3); W('P', CTX, D, .3)
  for (let l = 0; l < L; l++) { G('n' + l); W('q' + l, D, D, .3); W('k' + l, D, D, .3); W('v' + l, D, D, .3); W('o' + l, D, D, .15); G('m' + l); W('u' + l, D, FF, .3); P['b' + l] = new T(1, FF); W('d' + l, FF, D, .1) }
  G('N'); return P
}
function fwd(P, L, H, ids) {
  let x = add(pick(P.E, ids), pick(P.P, ids.map((_, i) => i)))
  for (let l = 0; l < L; l++) {
    const h = rms(x, P['n' + l]), q = mul(h, P['q' + l]), k = mul(h, P['k' + l]), v = mul(h, P['v' + l]), dh = D / H, hs = []
    for (let i = 0; i < H; i++) hs.push(mul(maskSoft(mul(cols(q, i * dh, dh), tr(cols(k, i * dh, dh))), 1 / Math.sqrt(dh), true), cols(v, i * dh, dh)))
    x = add(x, mul(cat(hs), P['o' + l]))
    x = add(x, mul(relu(add(mul(rms(x, P['m' + l]), P['u' + l]), P['b' + l])), P['d' + l]))
  }
  return maskSoft(mul(rms(x, P.N), tr(P.E)), 1, false)
}
const out = {}, CH = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!#$%&()*+,-./:;<=>?@[]^_{|}~`'; if (CH.length !== 91) throw 0 // 91 级
for (const L of [1, 2, 3]) for (const H of [1, 2, 4]) {
  const P = init(L, H), ps = Object.values(P), m = ps.map(p => new Float64Array(p.d.length)), v = ps.map(p => new Float64Array(p.d.length)); let ema = 3
  const N = 5000
  for (let t = 1; t <= N; t++) {
    ps.forEach(p => p.g.fill(0)); let loss = 0, cnt = 0
    for (let b = 0; b < 12; b++) { // 长句“饿了想吃”多采一些
      const s = data[rnd() < .3 ? (rnd() * 4 | 0) * (data.length / 4) : rnd() * data.length | 0]; tape = []
      const p = fwd(P, L, H, s.slice(0, -1)); for (let i = 0; i < p.r; i++) { const q = p.d[i * p.c + s[i + 1]]; loss -= Math.log(q); cnt++; p.g[i * p.c + s[i + 1]] = -1 / Math.max(q, 1e-9) / 80 }
      for (let i = tape.length - 1; i >= 0; i--) tape[i]()
    }
    const lr = .006 * Math.min(1, t / 100) * (.5 + .5 * Math.cos(Math.PI * t / N))
    ps.forEach((p, i) => { for (let j = 0; j < p.d.length; j++) { m[i][j] = .9 * m[i][j] + .1 * p.g[j]; v[i][j] = .99 * v[i][j] + .01 * p.g[j] ** 2; p.d[j] -= lr * (m[i][j] / (1 - .9 ** t) / (Math.sqrt(v[i][j] / (1 - .99 ** t)) + 1e-8) + (p.r > 1 ? .02 * p.d[j] : 0)) } })
    ema = .99 * ema + .01 * loss / cnt
  }
  const enc1 = {}; for (const n in P) { const d = P[n].d; let mx = 0; d.forEach(x => mx = Math.max(mx, Math.abs(x))); const sc = mx / 45; enc1[n] = [+sc.toPrecision(5), Array.from(d, x => CH[Math.round(x / sc) + 45]).join('')]; for (let i = 0; i < d.length; i++) d[i] = Math.round(d[i] / sc) * sc }
  out[`${L}x${H}`] = enc1
  const show = s => { tape = []; const e = enc(s), p = fwd(P, L, H, e), r = Array.from(p.d.slice((p.r - 1) * p.c)).map((x, i) => [x, V[i]]).sort((a, b) => b[0] - a[0])[0]; return r[1] + (r[0] * 100 | 0) }
  console.log(L, H, ps.reduce((s, p) => s + p.d.length, 0), ema.toFixed(3), A.map(a => show(`${a} 饿 了 ， 它 想 吃`) + ' ' + show(`${a} 饿 了 ， 它 想`) + ' ' + show(`${a} 困 了 ， 它 想`)).join(' | '))
}
fs.writeFileSync(process.argv[2], `// 由脚本真实训练得到的权重：词表 ${V.length}，d=${D}，FFN ${FF}，上下文 ${CTX}。键是“层数x头数”；每个张量 = [缩放系数, 91 级量化字符串]。\nexport const CHARS = ${JSON.stringify(CH)}\nexport const VOCAB = ${JSON.stringify(V)}\nexport const WEIGHTS: Record<string, Record<string, [number, string]>> = ${JSON.stringify(out)}\n`)

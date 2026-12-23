// 把文字切碎：对用户输入的这段文字现场训练 BPE（数相邻对 → 合并最多的一对）。
import { useEffect, useMemo, useRef, useState } from 'react'
import { C, LabFrame, reducedMotion, Slider, useLoop } from './kit'
import './tokenizer-bpe.css'

const TEXTS = [
  { n: '草莓', t: 'strawberry blueberry raspberry straw berry straws berries strawberry' },
  { n: '绕口令', t: '吃葡萄不吐葡萄皮，不吃葡萄倒吐葡萄皮。吃葡萄不吐葡萄籽，不吃葡萄倒吐葡萄籽。' },
  { n: '英文课', t: 'low lower lowest new newer newest slow slower slowest' },
  { n: '中英混排', t: '今天的 token 比昨天的 token 贵，明天的 token 还会更贵。Token 要省着用。' },
]
const MAX = 60, PAL = [C.violet, C.cyan, C.green, C.orange, C.pink, C.yellow]
type Merge = { a: number; b: number; n: number; id: number }
type State = { words: number[][]; best: { a: number; b: number; n: number } | null }
/** 训练：词边界内合并，和 GPT 的做法一样，空格跟着后面的词走。 */
function train(text: string, bytes: boolean) {
  const parts = text.match(/ ?[\p{L}\p{N}]+| ?[^\s\p{L}\p{N}]+|\s+/gu) ?? [], enc = new TextEncoder()
  const vocab: { s: string; hex: boolean; bytes: Uint8Array }[] = [], ids = new Map<string, number>()
  const base = (k: string, v: { s: string; hex: boolean; bytes: Uint8Array }) => { let i = ids.get(k); if (i === undefined) { i = vocab.length; ids.set(k, i); vocab.push(v) } return i }
  let words = parts.map(p => bytes ? [...enc.encode(p)].map(b => base('b' + b, { s: b < 128 ? String.fromCharCode(b) : b.toString(16).toUpperCase(), hex: b >= 128, bytes: Uint8Array.of(b) })) : [...p].map(ch => base(ch, { s: ch, hex: false, bytes: enc.encode(ch) })))
  const start = vocab.length, merges: Merge[] = [], states: State[] = []
  for (let step = 0; step <= MAX; step++) {
    const cnt = new Map<number, number>(); let best: State['best'] = null
    for (const w of words) for (let i = 0; i + 1 < w.length; i++) { const k = w[i] * 4096 + w[i + 1]; cnt.set(k, (cnt.get(k) ?? 0) + 1) }
    for (const [k, n] of cnt) if (n > 1 && n > (best?.n ?? 0)) best = { a: Math.floor(k / 4096), b: k % 4096, n }
    states.push({ words, best }); if (!best || step === MAX) break
    const { a, b, n } = best, id = vocab.length, by = new Uint8Array([...vocab[a].bytes, ...vocab[b].bytes])
    let s: string, hex = false; try { s = new TextDecoder('utf-8', { fatal: true }).decode(by) } catch { s = [...by].map(v => v < 128 ? String.fromCharCode(v) : v.toString(16).toUpperCase()).join(''); hex = true }
    vocab.push({ s, hex, bytes: by }); merges.push({ a, b, n, id })
    words = words.map(w => { const o: number[] = []; for (let i = 0; i < w.length; i++) if (w[i] === a && w[i + 1] === b) { o.push(id); i++ } else o.push(w[i]); return o })
  }
  return { vocab, start, merges, states }
}
const show = (s: string) => s.replace(/ /g, '␣').replace(/\n/g, '↵')

export default function TokenizerBpe() {
  const [text, setText] = useState(TEXTS[0].t), [bytes, setBytes] = useState(false), [n, setN] = useState(8), [ids, setIds] = useState(false), [play, setPlay] = useState(false)
  const T = useMemo(() => train(text.slice(0, 400), bytes), [text, bytes])
  const last = T.states.length - 1, k = Math.min(n, last), S = T.states[k], toks = S.words.flat(), just = k ? T.merges[k - 1] : null
  const tick = useRef(0), wrap = useRef<HTMLDivElement>(null), list = useRef<HTMLOListElement>(null), slow = useRef(reducedMotion() ? .9 : .5).current
  useLoop(dt => { tick.current += dt; if (tick.current > slow) { tick.current = 0; if (k >= last) setPlay(false); else setN(k + 1) } }, play, wrap)
  useEffect(() => { const l = list.current, c = l?.querySelector<HTMLElement>('[data-now]'); if (l && c) l.scrollTop = c.offsetTop - l.clientHeight / 2 }, [k, T])
  const chars = [...text.slice(0, 400)].length, name = (i: number) => show(T.vocab[i].s)
  const zh = (text.match(/\p{Script=Han}/gu) ?? []).length, straw = text.includes('strawberry')
  const wi = S.words.find(w => w.map(i => T.vocab[i].s).join('').trim() === 'strawberry')
  const rN = 'strawberry'.split('r').length - 1
  const say = !toks.length ? '在上面写点什么，字越重复，合并越有得玩。'
    : ids && straw && wi ? `这就是模型眼里的世界。问它“strawberry 里有几个 r”，它收到的是 ${wi.length === 1 ? '一个编号' : wi.length + ' 个编号'}（${wi.join('、')}），字母早被包进去了。${wi.length < 5 ? `答案是 ${rN} 个，可编号里看不出来。` : ''}`
      : ids ? '模型从头到尾只见到这些编号。字形、笔画、拼写，都要靠训练间接猜回来。'
        : k === 0 ? (bytes ? `还没合并。${zh ? '一个汉字在 UTF-8 里占 3 个字节，所以现在一个字要 3 个 token。' : '英文字母一个字节一个 token。'}按一下“合并一次”。` : '还没合并，一个字符就是一个 token。按一下“合并一次”。')
          : k === last ? `剩下的相邻对都只出现过一次，没什么可合并的了。${toks.length} 个 token 装下了 ${chars} 个字符。常见的片段成了整块，少见的还是碎渣。`
            : `「${name(just!.a)}」和「${name(just!.b)}」挨在一起出现了 ${just!.n} 次，全场最多，于是粘成新 token「${name(just!.id)}」。没人教它词根和构词法，它只会数数。`
  return <LabFrame title="把文字切碎" hint="BPE 的训练只有一条规则：找出挨在一起次数最多的两块，粘成一块，再来一遍。下面这段文字就是它的全部训练语料，随便改。">
    <div className="bpe-pre" role="group" aria-label="换一段文字">{TEXTS.map(t => <button key={t.n} className="lab-btn" aria-pressed={text === t.t} onClick={() => { setText(t.t); setN(t.n === '草莓' ? 8 : 5); setPlay(false) }}>{t.n}</button>)}</div>
    <textarea className="bpe-in" rows={2} maxLength={400} aria-label="训练文字" value={text} onChange={e => setText(e.target.value)} />
    <div className="bpe-toks" ref={wrap} aria-label={`${toks.length} 个 token`}>{S.words.map((w, wn) => <span key={wn}>{w.map((i, j) => { const next = !ids && S.best && ((i === S.best.a && w[j + 1] === S.best.b) || (i === S.best.b && w[j - 1] === S.best.a)); return <i key={j} className={`${i === just?.id ? 'bpe-new' : ''}${next ? ' bpe-next' : ''}${T.vocab[i].hex ? ' bpe-hex' : ''}`} style={{ '--c': i < T.start ? C.mist : PAL[i % PAL.length] } as React.CSSProperties}>{ids ? i : name(i)}</i> })}</span>)}</div>
    <div className="lab-readout"><span>字符<b>{chars}</b></span><span>token<b>{toks.length}</b></span><span>词表<b>{T.start + k}</b></span><span>平均每个 token 装<b>{(chars / Math.max(1, toks.length)).toFixed(2)}</b> 个字符</span></div>
    <p className="bpe-say" aria-live="polite">{say}</p>
    <div className="lab-controls">
      <button className="lab-btn primary" disabled={k >= last} onClick={() => { setPlay(false); setN(k + 1) }}>合并一次</button>
      <button className="lab-btn" onClick={() => { tick.current = 0; if (!play && k >= last) setN(0); setPlay(!play) }}>{play ? '暂停' : '自动合并'}</button>
      <Slider label="已合并" min={0} max={Math.max(1, last)} value={k} onChange={v => { setPlay(false); setN(v) }} format={v => `${v} / ${last} 次`} />
      <button className="lab-btn" aria-pressed={ids} onClick={() => setIds(!ids)}>用模型的眼睛看</button>
      <button className="lab-btn" aria-pressed={bytes} onClick={() => { setBytes(!bytes); setN(0) }}>从字节开始（GPT 的做法）</button>
    </div>
    {T.merges.length > 0 && <div className="bpe-rules"><p>学到的合并规则，按先后排队。{S.best && <>下一条：<b>{name(S.best.a)}</b> + <b>{name(S.best.b)}</b>，{S.best.n} 次</>}</p>
      <ol ref={list} tabIndex={0} aria-label="合并规则">{T.merges.map((m, i) => <li key={i} className={i < k ? '' : 'bpe-off'} data-now={i === k - 1 || undefined}><em>{i + 1}</em><span>{name(m.a)} + {name(m.b)}</span><b style={{ color: PAL[m.id % PAL.length] }}>{name(m.id)}</b><small>{m.n} 次</small></li>)}</ol></div>}
  </LabFrame>
}

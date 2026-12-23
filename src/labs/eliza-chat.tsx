// 与 1966 年聊天：按 Weizenbaum 的 DOCTOR 脚本思路写的中文规则引擎（关键词分值 → 拆解 → 人称对调 → 重组 → 记忆栈）。
import { useEffect, useMemo, useRef, useState } from 'react'
import { LabFrame, reducedMotion } from './kit'
import './eliza-chat.css'

type Rule = { key: string; rank: number; re: RegExp; pat: string; out: string[] }
// $1 是从用户话里抠出来的那段。同一关键词可以有多条拆解模板，按顺序试。
const R = (key: string, rank: number, re: RegExp, pat: string, ...out: string[]): Rule => ({ key, rank, re, pat, out })
const RULES: Rule[] = [
  R('机器', 50, /ChatGPT|Claude|人工智能|大模型|机器人?|电脑|程序|AI/i, '…机器…', '是机器让你不安吗？', '你为什么提到机器？', '你觉得机器和你的问题有什么关系？', '你不觉得机器能帮到人吗？'),
  R('记得', 5, /我(?:还)?记得(.+)/, '我记得 [某事]', '你经常想起$1吗？', '想起$1，还会让你想到什么？', '为什么偏偏现在想起$1？'),
  R('梦', 4, /我?(?:昨晚|昨天|经常|总是)?梦[见到](?:了)?(.+)/, '我梦见 [某事]', '真的，$1？', '你醒着的时候也幻想过$1吗？', '你以前梦见过$1吗？'),
  R('梦', 3, /梦/, '…梦…', '那个梦让你想到什么？', '你经常做梦吗？', '梦里有哪些人？'),
  R('如果', 3, /(?:如果|要是)(.+)/, '如果 [某事]', '$1，你觉得真有可能吗？', '你希望$1吗？', '说实话，$1会怎么样？'),
  R('家人', 3, /(妈妈|爸爸|母亲|父亲|爸妈|父母|奶奶|爷爷|外婆|哥哥|姐姐|弟弟|妹妹|老公|老婆|孩子)/, '…[家人]…', '再跟我说说你的家人。', '说到$1，你还想到什么？', '你和$1的关系怎么样？'),
  R('总是', 2, /总是|老是|一直|从来|每次/, '…总是…', '能举一个具体的例子吗？', '是哪一次？', '真的每次都这样吗？'),
  R('大家', 2, /大家|所有人|每个人|没人|没有人/, '…大家…', '你具体想到的是谁？', '真的是所有人吗？', '比如说谁呢？'),
  R('像', 2, /好像|就像|一样/, '…像…', '你看到了什么相似之处？', '这种相似让你想到什么？', '真的有什么联系吗？'),
  R('我的', 2, /我的(.+)/, '我的 [某物]', '你的$1？', '为什么说你的$1？', '你的$1，对你很重要吗？'),
  R('情绪', 2, /我.*?(难过|伤心|累|焦虑|孤独|害怕|生气|不开心|沮丧|烦|压力大|郁闷)/, '我…[情绪]', '听到你$1，我很遗憾。', '你觉得来这里能让你不那么$1吗？', '是什么让你$1的？'),
  R('情绪', 2, /我.*?(开心|高兴|快乐|幸福|轻松)/, '我…[情绪]', '是什么让你$1的？', '我怎么帮你一直$1下去？', '你能解释一下为什么突然$1吗？'),
  R('想要', 1, /我(?:真的|很|好|也|只)?(?:想要|希望|想)(.+)/, '我想 [某事]', '如果真能$1，对你意味着什么？', '你为什么想$1？', '假如你很快就能$1呢？'),
  R('需要', 1, /我(?:真的|很|只)?需要(.+)/, '我需要 [某物]', '你为什么需要$1？', '有了$1，真的会好起来吗？', '你确定你需要$1？'),
  R('不能', 1, /我(?:不能|没法|没办法|不会|做不到)(.+)/, '我不能 [某事]', '你怎么知道你不能$1？', '你试过吗？', '也许你现在可以$1了？'),
  R('我是', 1, /我是(.+)/, '我是 [某种人]', '你是因为自己是$1才来找我的吗？', '你是$1，这样多久了？', '你觉得是$1这件事正常吗？'),
  R('你是', 1, /你(?:就|真的|到底)?是(.+)/, '你是 [某物]', '你为什么觉得我是$1？', '认为我是$1，让你高兴吗？', '也许你希望我是$1？'),
  R('你…我', 1, /你(.+?)我/, '你 [做某事] 我', '你为什么觉得我$1你？', '你喜欢认为我$1你，是吗？', '就算我$1你，又怎样呢？'),
  R('为什么', 1, /为什么|为啥|怎么|什么|多少|谁|哪里|吗/, '…[疑问词]…', '你为什么这么问？', '你对这个问题感兴趣吗？', '你觉得答案是什么？', '你真正想知道的是什么？'),
  R('因为', 1, /因为(.+)/, '因为 [原因]', '这是真正的原因吗？', '还想到别的原因吗？', '这个原因也能解释别的事吗？'),
  R('你好', 0, /^(?:你好|您好|嗨|哈喽|hello|hi)/i, '你好', '你好。请说说你的问题。', '你好，今天是什么事让你来的？'),
  R('抱歉', 0, /对不起|抱歉|不好意思/, '…抱歉…', '不用道歉。', '道歉的时候，你是什么感觉？'),
  R('是', 0, /^(?:是的?|对|嗯+|好的?|没错)$/, '是的', '你好像很肯定。', '我明白了。', '你确定吗？'),
  R('不', 0, /^不|没有$|^没/, '不…', '你是在否认什么吗？', '你有点消极。', '为什么不呢？'),
  R('你', 0, /你(.*)/, '你 [做某事]', '我们在聊你，不是在聊我。', '哦，我$1？', '你其实是在说你自己吧？'),
  R('我', 0, /我(.+)/, '我 [某事]', '你说你$1？', '能多讲讲吗？你$1。', '你$1，这让你有什么感觉？'),
]
const BLANK = ['请继续说。', '我不太确定我听懂了。', '这让你想到什么？', '你对此有强烈的感受吗？', '嗯，然后呢？']
const flip = (s: string) => s.replace(/我们|你们|咱们|我|你|您/g, m => ({ 我们: '你们', 你们: '我们', 咱们: '你们', 我: '你', 你: '我', 您: '我' })[m]!)
const trim = (s: string) => s.replace(/^[\s了着过]+|[\s。！？!?,，~～…]+$|[吧啊呢呀啦哦嘛吗了]+$/g, '')
type Trace = { input: string; clause: string; hits: { key: string; rank: number }[]; rule: number; raw: string; cap: string; tpl: string; nth: number; reply: string; mem?: string; saved?: string }
type Mind = { turn: Record<number, number>; mem: string[]; blank: number }
/** 纯函数：给一句话和当前状态，返回回答与新状态 */
function eliza(input: string, st: Mind): [Trace, Mind] {
  const m: Mind = { turn: { ...st.turn }, mem: [...st.mem], blank: st.blank }
  const clauses = input.split(/[，。！？,!?；;\n]+/).map(s => s.trim()).filter(Boolean)
  const all = clauses.flatMap(c => RULES.map((r, i) => ({ c, r, i, m: c.match(r.re) })).filter(h => h.m))
  const hits = [...new Map(all.sort((a, b) => b.r.rank - a.r.rank || a.i - b.i).map(h => [h.r.key, { key: h.r.key, rank: h.r.rank }])).values()]
  let saved: string | undefined
  const mine = input.match(/我的([^，。！？,!?]+)/); if (mine) { saved = flip(trim(mine[1])); if (saved) m.mem.push(saved) }
  const h = all.find(x => x.r.out.some(o => !o.includes('$1')) || trim(x.m![1] ?? ''))
  if (!h) {
    const old = !saved && m.mem.shift()
    if (old) return [{ input, clause: '', hits, rule: -1, raw: '', cap: old, tpl: '你前面提到你的$1，再说说？', nth: 0, reply: `你前面提到你的${old}，再说说？`, mem: old }, m]
    const n = m.blank++ % BLANK.length; return [{ input, clause: '', hits, rule: -1, raw: '', cap: '', tpl: BLANK[n], nth: n, reply: BLANK[n] }, m]
  }
  const raw = trim(h.m![1] ?? ''), cap = flip(raw); let n = m.turn[h.i] ?? 0
  while (h.r.out[n % h.r.out.length].includes('$1') && !cap) n++
  m.turn[h.i] = n + 1; const tpl = h.r.out[n % h.r.out.length]
  return [{ input, clause: h.c, hits, rule: h.i, raw, cap, tpl, nth: n % h.r.out.length, reply: tpl.replace(/\$1/g, cap), saved }, m]
}
const SEED = ['我最近总是很累', '我梦见我的老板变成了一只鹅']
const TRY = ['我想辞职去种地', '你是真人吗', '你根本不理解我', '香蕉香蕉香蕉', '我妈妈总说我不结婚', '你和 ChatGPT 谁聪明']
const boot = () => { let st: Mind = { turn: {}, mem: [], blank: 0 }; const log: Trace[] = []; for (const s of SEED) { const [t, n] = eliza(s, st); log.push(t); st = n } return { log, st } }

export default function ElizaChat() {
  const [{ log, st }, set] = useState(boot), [txt, setTxt] = useState(''), [open, setOpen] = useState(false), [pick, setPick] = useState<number | null>(null), [typed, setTyped] = useState(99)
  const box = useRef<HTMLOListElement>(null), still = useRef(reducedMotion()).current
  const cur = Math.min(pick ?? log.length - 1, log.length - 1), t = log[cur] as Trace | undefined, last = log[log.length - 1]
  useEffect(() => { if (!last || typed >= last.reply.length) return; const id = setTimeout(() => setTyped(typed + 1), 38); return () => clearTimeout(id) }, [typed, last])
  useEffect(() => { const b = box.current; if (b) b.scrollTop = b.scrollHeight }, [log, typed])
  const send = (s: string) => { const v = s.trim().slice(0, 80); if (!v) return; const [tr, n] = eliza(v, st); set({ log: [...log, tr], st: n }); setTxt(''); setPick(null); setTyped(still ? 99 : 0) }
  const echo = useMemo(() => { const all = log.reduce((s, x) => s + x.reply.length, 0), own = log.reduce((s, x) => s + (x.tpl.includes('$1') ? x.cap.length : 0), 0); return all ? Math.round(own / all * 100) : 0 }, [log])
  const mark = (x: Trace) => { const r = RULES[x.rule], i = r && x.raw ? x.input.indexOf(x.raw) : -1; return i < 0 ? x.input : <>{x.input.slice(0, i)}<mark>{x.raw}</mark>{x.input.slice(i + x.raw.length)}</> }
  const say = !log.length ? '说句话试试。它只认字面，不认意思。'
    : last.mem ? `这句没有它认识的关键词，于是它翻出了你之前说过的「${last.mem}」。看起来像是记在心上，其实是一个先进先出的队列。`
      : last.rule < 0 ? `「${last.input}」里一个关键词都没有，它只好说「${last.reply}」。听不懂时就请你继续说，心理医生这个人设替它兜了底。`
        : log.length > 4 ? `聊到现在，它说的话里有 ${echo}% 是把你自己的字还给你。魏森鲍姆的秘书明知它是程序，还是请他离开房间，好单独和它聊。`
          : last.tpl.includes('$1') && last.cap ? `它从你的话里抠出「${last.raw}」，${last.raw === last.cap ? '原样' : '把“我”和“你”对调后'}塞回现成的句子。理解发生在你这边。`
            : `它只看见了「${RULES[last.rule].key}」这个关键词，就甩出一句备好的话。其余的字，它没有读。`

  return <LabFrame title="与 1966 年聊天" hint="ELIZA 是最早的聊天机器人之一，扮演一位只会反问的心理医生。下面是照原版思路重写的中文规则，没有任何神经网络。随便聊，再翻开看它在做什么。">
    <div className={`elz-wrap${open ? ' elz-open' : ''}`}>
      <div className="elz-chat">
        <ol ref={box} tabIndex={0} aria-label="对话记录" aria-live="polite">{log.map((x, i) => <li key={i}><p className="elz-me">{open && i === cur ? mark(x) : x.input}</p>
          <button className="elz-it" aria-pressed={open && i === cur} aria-label={`${x.reply}，查看这句是怎么来的`} onClick={() => { setPick(i); setOpen(true) }}>{i === log.length - 1 && typed < x.reply.length ? <>{x.reply.slice(0, typed)}<i /></> : x.reply}</button></li>)}</ol>
        <form onSubmit={e => { e.preventDefault(); send(txt) }}><input type="text" value={txt} maxLength={80} placeholder="跟它说点什么" aria-label="对 ELIZA 说" onChange={e => setTxt(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && e.nativeEvent.isComposing) e.preventDefault() }} /><button className="lab-btn primary" disabled={!txt.trim()}>发送</button></form>
        <div className="elz-try">{TRY.map(s => <button key={s} onClick={() => send(s)}>{s}</button>)}</div>
      </div>
      {open && t && <div className="elz-guts">
        <dl>
          <div><dt>找关键词</dt><dd>{t.hits.length ? t.hits.map((h, i) => <span key={h.key} className={i === 0 && t.rule >= 0 ? 'elz-win' : ''}>{h.key}<sub>{h.rank}</sub></span>) : '一个都没找到'}</dd></div>
          {t.rule >= 0 ? <>
            <div><dt>分值最高的胜出，套模板</dt><dd><code>{RULES[t.rule].pat}</code></dd></div>
            {t.raw && <div><dt>抠出方括号里的字</dt><dd><mark>{t.raw}</mark></dd></div>}
            {t.raw && t.raw !== t.cap && <div><dt>“我”“你”对调</dt><dd><mark>{t.cap}</mark></dd></div>}
          </> : <div><dt>{t.mem ? '取出记忆队列里最早的一条' : '没有规则可用'}</dt><dd>{t.mem ? <mark>{t.mem}</mark> : '从万能句里按顺序拿一句'}</dd></div>}
          <div><dt>填进备选的第 {t.nth + 1} 句</dt><dd><code>{t.tpl.replace('$1', '____')}</code></dd></div>
          {t.saved && <div><dt>顺手记下，冷场时再用</dt><dd><mark>{t.saved}</mark></dd></div>}
        </dl>
        <p>它的全部“大脑”，{RULES.length} 条规则：</p>
        <ul>{[...new Set(RULES.map(r => r.key))].map(k => <li key={k} className={t.rule >= 0 && RULES[t.rule].key === k ? 'elz-win' : ''}>{k}</li>)}</ul>
      </div>}
    </div>
    <p className="elz-say" aria-live="polite">{say}</p>
    <div className="lab-controls"><button className="lab-btn primary" aria-expanded={open} onClick={() => { setOpen(!open); setPick(null) }}>{open ? '合上' : '翻开，看它其实在做什么'}</button>
      <button className="lab-btn" onClick={() => { set({ log: [], st: { turn: {}, mem: [], blank: 0 } }); setPick(null) }}>清空重聊</button></div>
  </LabFrame>
}

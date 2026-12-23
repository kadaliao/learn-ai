// 图书管理员：在小知识库上真实执行 切块 → TF-IDF 向量 + BM25 → 融合 → 重排 → 拼提示词。
import { useMemo, useState } from 'react'
import { C, LabFrame, Slider } from './kit'
import './rag-retrieval.css'

const DOCS = [
  { t: '开放时间', x: '月球图书馆按地球北京时间运行。每天九点开馆，二十一点半闭馆，闭馆前十五分钟停止借书。遇到太阳风暴，广播会提前通知，请所有人到地下书库躲避，等警报解除再离开。' },
  { t: '借阅规则', x: '每位访客一次最多带走三本，借期是一个月昼夜，约二十九天。逾期不罚款，但要给馆里的番茄浇一次水。珍本只能在阅览室里看，不能带进气闸舱。' },
  { t: '低重力须知', x: '这里的重力只有地球的六分之一，翻页请轻一点。如果书本飘起来，不要跳着去抓，用墙边的网兜慢慢罩住它。去年有人跳起来追一本诗集，撞歪了吊灯。' },
  { t: '储物柜', x: '储物柜在大厅左侧，编号从 E-01 到 E-40。E-17 号柜的锁坏了，请改用 E-18。忘记密码可以找前台机器人重置，它会问你最喜欢的一本书。' },
  { t: '关于馆长', x: '馆长林月到任六年，以前是陨石坑测绘员。她每周三下午在天窗下给孩子讲故事。想捐书的话，直接把书交给她就行，附一张纸条说明来历。' },
  { t: '餐饮', x: '阅览室里不许吃东西，碎屑会飘进通风口。二楼休息区有热水和冻干草莓，水杯必须带盖。番茄是公共财产，摘之前请先登记。' },
]
const ASK = [
  { q: '阅览室里能吃番茄吗', gold: '阅览室里不许吃东西' },
  { q: '你们几点关门？', gold: '二十一点半闭馆' }, { q: 'E-17 柜子怎么打不开', gold: 'E-17 号柜的锁坏了，请改用 E-18' },
  { q: '书飞走了怎么办', gold: '用墙边的网兜慢慢罩住它' }, { q: '还书晚了要交钱吗', gold: '逾期不罚款，但要给馆里的番茄浇一次水' }, { q: '馆长喜欢吃什么？', gold: '' },
]
// 小同义词表：代替神经网络嵌入，让“意思相近”的词落到同一维
const SENSE = ['关门 闭馆 打烊 关闭 下班', '几点 时间 点半 点开 什么时候', '柜子 储物柜 号柜 柜', '打不开 锁坏 坏了 故障 锁', '飞 飘 浮', '晚了 逾期 超期 过期', '钱 罚款 收费 付费', '还书 借期 借书 归还 借阅', '吃 餐饮 草莓 番茄 食物 零食', '孩子 小孩 儿童', '捐 赠送 送书', '躲避 避难 危险 警报 风暴', '馆长 林月 负责人'].map(s => s.split(' '))
const STOP = new Set('的了是在要吗呢吧你们我们有这那就都把和怎么什'.split(''))
const norm = (s: string) => s.toLowerCase().replace(/[，。？！、,.?!\s]/g, ' ')
function grams(s: string) { const out: string[] = []; for (const seg of norm(s).split(/\s+/)) { for (const m of seg.matchAll(/[a-z]+-?\d+/g)) out.push(m[0], m[0]); const z = seg.replace(/[a-z0-9-]/g, ' '); for (const p of z.split(' ')) for (let i = 0; i < p.length - 1; i++) if (!STOP.has(p[i]) && !STOP.has(p[i + 1])) out.push(p.slice(i, i + 2)) } return out }
const senses = (s: string) => SENSE.flatMap((w, i) => w.some(x => s.includes(x)) ? ['§' + i] : [])
const count = (a: string[]) => { const m = new Map<string, number>(); a.forEach(x => m.set(x, (m.get(x) ?? 0) + 1)); return m }
interface Chunk { id: number; doc: number; text: string; at: number; vec: number; bm: number; mix: number; re: number }
function chunk(size: number, overlap: number) { const out: { doc: number; text: string; at: number }[] = [], hop = Math.max(8, size - overlap); DOCS.forEach((d, doc) => { for (let i = 0; i < d.x.length; i += hop) { out.push({ doc, text: d.x.slice(i, i + size), at: i }); if (i + size >= d.x.length) break } }); return out }
function search(q: string, size: number, overlap: number, alpha: number): Chunk[] {
  const cs = chunk(size, overlap), G = cs.map(c => grams(c.text)), S = cs.map(c => senses(c.text)), df = count([...G, ...S].flatMap(g => [...new Set(g)])), n = cs.length, idf = (t: string) => Math.log(1 + (n - (df.get(t) ?? 0) + .5) / ((df.get(t) ?? 0) + .5))
  const vec = (g: string[], s: string[]) => { const v = new Map<string, number>(); count(g).forEach((c, t) => v.set(t, (1 + Math.log(c)) * idf(t) * .45)); s.forEach(t => v.set(t, idf(t) * 1.3)); return v }, len = (v: Map<string, number>) => Math.sqrt([...v.values()].reduce((a, b) => a + b * b, 0)) || 1
  const qg = grams(q), qs = senses(q), qv = vec(qg, qs), ql = len(qv), avg = G.reduce((a, g) => a + g.length, 0) / n
  const raw = cs.map((c, i) => {
    const v = vec(G[i], S[i]); let dot = 0; qv.forEach((x, t) => { dot += x * (v.get(t) ?? 0) })
    const tf = count(G[i]); let bm = 0; new Set(qg).forEach(t => { const f = tf.get(t) ?? 0; bm += idf(t) * f * 2.2 / (f + 1.2 * (.25 + .75 * G[i].length / avg)) })
    return { ...c, id: i, vec: dot / ql / len(v), bm, mix: 0, re: 0 }
  }), mb = Math.max(...raw.map(r => r.bm), 1e-9), mv = Math.max(...raw.map(r => r.vec), 1e-9)
  raw.forEach(r => { r.mix = alpha * r.vec / mv + (1 - alpha) * r.bm / mb; if (r.vec < 1e-9 && r.bm < 1e-9) r.mix = 0
    // 重排：逐句细看问题里的词与意思被覆盖了多少（真实系统用交叉编码器）
    const want = [...new Set(qg), ...qs], tot = want.reduce((a, t) => a + idf(t), 0) || 1
    r.re = Math.max(0, ...r.text.split(/[。，]/).map(s => { const has = new Set([...grams(s), ...senses(s)]); return want.reduce((a, t) => a + (has.has(t) ? idf(t) : 0), 0) / tot })) * .7 + .3 * want.reduce((a, t) => a + (G[r.id].includes(t) || S[r.id].includes(t) ? idf(t) : 0), 0) / tot })
  return raw.sort((a, b) => b.mix - a.mix || a.id - b.id)
}
const STEPS = ['切块', '打分', '重排', '拼提示词']

export default function RagRetrieval() {
  const [q, setQ] = useState(ASK[0].q), [stage, setStage] = useState(1), [size, setSize] = useState(48), [overlap, setOverlap] = useState(12), [alpha, setAlpha] = useState(.5), [topk, setTopk] = useState(3)
  const list = useMemo(() => search(q, size, overlap, alpha), [q, size, overlap, alpha])
  const cand = list.slice(0, 6).filter(c => c.mix > 0), ranked = [...cand].sort((a, b) => b.re - a.re), final = ranked.slice(0, topk)
  const known = ASK.find(a => a.q === q), gold = known?.gold ?? '', cut = !!gold && !list.some(c => c.text.includes(gold)), hit = !!gold && final.some(c => c.text.includes(gold)), low = !final.length || final[0].re < .3
  const mark = (s: string) => { const i = gold ? s.indexOf(gold) : -1; return i < 0 ? s : <>{s.slice(0, i)}<span className="rr-gold">{gold}</span>{s.slice(i + gold.length)}</> }
  const gi = (l: Chunk[]) => l.findIndex(c => !!gold && c.text.includes(gold)) + 1, was = gi(cand), nowAt = gi(ranked)
  const only = known === ASK[1] && list.every(c => !c.text.includes('闭馆') || c.bm < .01)
  const say = !q.trim() ? '先问点什么。' : !cand.length ? '一块都没命中。老实的系统这时应该回答“手册里没有写”。'
    : known && !gold ? '手册从没写过馆长爱吃什么，可检索照样交出了几段看着沾边的文字。它只会找“最像的”，不会判断“有没有”。所以提示词里要写明：找不到就说不知道。'
      : cut ? '答案那句话被切断了，没有一块是完整的。把切块加长，或者加一点重叠，让断口两边都留一份。'
        : hit ? (only && alpha > 0 ? '“关门”两个字在手册里一次都没出现，关键词得分是 0；靠“意思相近”才找到了“闭馆”。把混合比例拉到全关键词，看它怎么丢。' : was > nowAt ? `答案（黄字）在粗筛时只排第 ${was}，重排逐句细看之后提到了第 ${nowAt}。${topk < was ? '没有重排，它就进不了提示词。' : '把“取前几块”调成 1，就能看出重排有多要紧。'}` : `答案（黄字）进了提示词。${size > 80 ? '不过每块太长，一起塞进去的无关内容也多。' : '大模型接下来只需要照着念。'}`)
          : gold ? `答案在第 ${ranked.findIndex(c => c.text.includes(gold)) + 1 || '6 名之后'}${ranked.some(c => c.text.includes(gold)) ? ' 名，被挡在了门外。多取几块试试' : '，连候选都没进。调一调混合比例'}。大模型再聪明，没递到手里的资料它也看不见。`
            : low ? '最高分也不高，手册里多半没有答案。' : '这是你自己的问题，看看前几块对不对得上。'
  const Bar = ({ n, v, max, col }: { n: string; v: number; max: number; col: string }) => <><span>{n}</span><i style={{ width: `${v / (max || 1) * 100}%`, background: col }} /><span>{v.toFixed(2)}</span></>
  const mb = Math.max(...list.map(c => c.bm)), mv = Math.max(...list.map(c => c.vec))
  return <LabFrame title="图书管理员" hint="知识库是虚构的《月球图书馆访客手册》，模型不可能背过。这里的“向量”用 TF-IDF 加一张小同义词表来近似，重排也是简化规则；真实系统用神经网络，但流程一样。">
    <div className="rr-q"><input type="text" value={q} onChange={e => setQ(e.target.value)} aria-label="你的问题" placeholder="问一件手册里可能写过的事" /></div>
    <div className="rr-ex">{ASK.map(a => <button key={a.q} aria-pressed={a.q === q} onClick={() => setQ(a.q)}>{a.q}</button>)}</div>
    <div className="rr-steps" role="tablist" aria-label="检索步骤" onKeyDown={e => { const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? 3 : 0; if (d) { const n = (stage + d) % 4; setStage(n); (e.currentTarget.children[n] as HTMLElement).focus() } }}>{STEPS.map((s, i) => <button key={s} role="tab" aria-selected={stage === i} tabIndex={stage === i ? 0 : -1} onClick={() => setStage(i)}>{i + 1} {s}</button>)}</div>
    <div className="rr-stage" role="tabpanel">
      {stage === 0 && DOCS.map((d, i) => { const cs = list.filter(c => c.doc === i).sort((a, b) => a.at - b.at); return <div className="rr-doc" key={i}><h4>{d.t}</h4>{cs.map(c => <span className="rr-chunk" key={c.id}>{mark(c.text)}</span>)}</div> })}
      {stage === 1 && list.slice(0, 6).filter(c => c.mix > 0).map((c, i) => <div key={c.id} className={'rr-item' + (i < topk && c.mix > 0 ? ' in' : '')}><b>{i + 1}</b><div><p>{mark(c.text)}</p><div className="rr-bars"><Bar n="意思" v={c.vec} max={mv} col={C.violet} /><Bar n="关键词" v={c.bm} max={mb} col={C.cyan} /></div></div></div>)}
      {stage === 1 && <p style={{ color: C.haze, marginTop: 10 }}>{cand.length ? `另外 ${list.length - cand.length} 块得分更低或完全不沾边，没有列出。` : '没有一块和这个问题沾边。'}</p>}
      {stage === 2 && (cand.length ? <><svg viewBox={`0 0 340 ${cand.length * 34 + 26}`} width="100%" style={{ maxWidth: 480, marginBottom: 12 }} role="img" aria-label="重排前后的名次变化"><text x="0" y="14" fill={C.haze}>粗筛名次</text><text x="340" y="14" textAnchor="end" fill={C.haze}>细看之后</text>
        {cand.map((c, i) => { const j = ranked.indexOf(c), y0 = 40 + i * 34, y1 = 40 + j * 34, on = j < topk, col = on ? (gold && c.text.includes(gold) ? C.yellow : C.green) : C.mist; return <g key={c.id} fill={col}><text x="0" y={y0 + 4}>{i + 1}　{DOCS[c.doc].t}</text><path d={`M90,${y0} C150,${y0} 150,${y1} 215,${y1}`} fill="none" stroke={col} strokeWidth={on ? 3 : 1.5} /><circle cx="90" cy={y0} r="4" /><circle cx="215" cy={y1} r="4" /><text x="340" y={y1 + 4} textAnchor="end">{DOCS[c.doc].t}　{c.re.toFixed(2)}</text></g> })}</svg>
        <p>粗筛要在成千上万块里抢时间，只比较整体像不像。重排只看这几块，逐句对照问题重新打分，前 {topk} 名进入提示词。</p></> : <p>没有候选可以重排。</p>)}
      {stage === 3 && <div className="rr-prompt">{'只根据下面的资料回答。资料里没有的，就说“手册里没有写”。\n\n'}{final.map((c, i) => <span key={c.id}><em>[{i + 1}] {DOCS[c.doc].t}</em>{'\n'}{mark(c.text)}{'\n\n'}</span>)}<em>问题：</em>{q}</div>}
    </div>
    <p className="rr-say" role="status">{say}</p>
    <div className="lab-controls">
      <Slider label="每块多少字" value={size} min={14} max={100} step={2} onChange={v => { setSize(v); setOverlap(o => Math.min(o, Math.floor(v / 2))) }} />
      <Slider label="相邻块重叠" value={overlap} min={0} max={Math.floor(size / 2)} onChange={setOverlap} format={v => v + ' 字'} />
      <Slider label="混合比例" value={alpha} min={0} max={1} step={.05} onChange={setAlpha} format={v => v === 0 ? '全看关键词' : v === 1 ? '全看意思' : `意思 ${Math.round(v * 100)}%`} />
      <Slider label="取前几块" value={topk} min={1} max={6} onChange={setTopk} />
    </div>
    <div className="lab-readout"><span>共切成<b>{list.length} 块</b></span><span>进入提示词<b>{final.reduce((a, c) => a + c.text.length, 0)} 字</b></span></div>
  </LabFrame>
}

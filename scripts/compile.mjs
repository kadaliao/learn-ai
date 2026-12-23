// content/**.md + *.quiz.yaml → public/data/*.json
// 用法: node scripts/compile.mjs [--check] [--strict] [region|topicId ...]
//   --check  只校验不写文件；--strict 有任何错误或缺篇就以非零退出
import fs from 'node:fs'
import path from 'node:path'
import YAML from 'yaml'
import katex from 'katex'
import { Marked } from 'marked'
import { ROOT, loadGraph } from './graph.mjs'
import { layout } from './layout.mjs'

const args = process.argv.slice(2)
const check = args.includes('--check'), strict = args.includes('--strict')
const only = args.filter(a => !a.startsWith('--'))
const g = loadGraph()
const LABS = new Set(fs.readFileSync(path.join(ROOT, 'data/labs.txt'), 'utf8').split('\n').map(l => l.split(' | ')[0].trim()).filter(l => l && !l.startsWith('#')))
const errors = [], warns = []
const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')

// ---- Markdown + 数学 ----
const KW = /\b(def|class|return|for|while|if|elif|else|in|import|from|as|with|lambda|not|and|or|is|None|True|False|yield|async|await|try|except|raise|break|continue|pass|const|let|function|new)\b/
function highlight(code) {
  const re = /(#[^\n]*|\/\/[^\n]*)|("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|(\b\d[\d_.e-]*\b)|(\b[A-Za-z_]\w*\b)/g
  let out = '', last = 0
  for (const m of code.matchAll(re)) {
    out += esc(code.slice(last, m.index)); last = m.index + m[0].length
    const t = esc(m[0])
    out += m[1] ? `<i class="c">${t}</i>` : m[2] ? `<i class="s">${t}</i>` : m[3] ? `<i class="n">${t}</i>` : KW.test(m[4]) && KW.exec(m[4])[0] === m[4] ? `<i class="k">${t}</i>` : t
  }
  return out + esc(code.slice(last))
}
function flow(src) {
  return `<div class="flow">${src.trim().split('\n').filter(Boolean).map(line =>
    `<div class="flow-row">${line.split(/\s*->\s*/).map(c => {
      const [a, b] = c.split(' | ')
      return `<span class="flow-node"><b>${inline(a.trim())}</b>${b ? `<small>${inline(b.trim())}</small>` : ''}</span>`
    }).join('<i class="flow-arrow" aria-hidden="true"></i>')}</div>`).join('')}</div>`
}
let ctx = ''
const tex = (s, displayMode) => {
  try { return katex.renderToString(s, { displayMode, throwOnError: true, strict: false, output: 'htmlAndMathml' }) }
  catch (e) { errors.push(`${ctx}: 公式错误 ${e.message.slice(0, 160)}`); return esc(s) }
}
function mk() {
  const m = new Marked({ gfm: true })
  m.use({
    extensions: [
      { name: 'mathb', level: 'block', start: s => s.match(/\$\$/)?.index, tokenizer(s) { const r = /^\$\$([\s\S]+?)\$\$(?:\n|$)/.exec(s); if (r) return { type: 'mathb', raw: r[0], t: r[1].trim() } }, renderer: t => `<div class="math">${tex(t.t, true)}</div>` },
      { name: 'mathi', level: 'inline', start: s => s.match(/\$/)?.index, tokenizer(s) {
        let r = /^\$\$([^$]+?)\$\$/.exec(s); if (r) return { type: 'mathi', raw: r[0], t: r[1], d: true }
        r = /^\$(?!\s)((?:\\\$|[^$\n])+?)(?<!\s)\$(?!\d)/.exec(s); if (r) return { type: 'mathi', raw: r[0], t: r[1] } }, renderer: t => tex(t.t, !!t.d) },
      { name: 'topic', level: 'inline', start: s => s.match(/\[\[/)?.index, tokenizer(s) { const r = /^\[\[([a-z0-9-]+)(?:\|([^\]]+))?\]\]/.exec(s); if (r) return { type: 'topic', raw: r[0], id: r[1], label: r[2] } }, renderer(t) {
        const n = g.by.get(t.id); if (!n) { errors.push(`${ctx}: [[${t.id}]] 不存在`); return esc(t.label || t.id) }
        return `<a class="topic-link" data-topic="${t.id}" href="#/t/${t.id}">${esc(t.label || n.title.split('：')[0])}</a>` } },
    ],
    renderer: {
      code({ text, lang }) { return lang === 'flow' ? flow(text) : `<pre class="code" data-lang="${esc(lang || '')}"><code>${highlight(text)}</code></pre>` },
      link({ href, tokens }) { return `<a href="${esc(href)}" target="_blank" rel="noreferrer">${this.parser.parseInline(tokens)}</a>` },
      table(t) { const row = (cells, tag) => `<tr>${cells.map(c => `<${tag}>${this.parser.parseInline(c.tokens)}</${tag}>`).join('')}</tr>`
        return `<div class="table-wrap"><table><thead>${row(t.header, 'th')}</thead><tbody>${t.rows.map(r => row(r, 'td')).join('')}</tbody></table></div>` },
      html({ text }) { errors.push(`${ctx}: 不要写原始 HTML：${text.slice(0, 40)}`); return esc(text) },
    },
  })
  return m
}
const md = mk()
const inline = s => stray(md.parseInline(String(s)))
// 表格行里，站内链接 [[id|文字]] 和公式中的竖线会被当成分栏符，先转义
const pipes = s => s.replace(/^\s*\|.*$/gm, row => row.replace(/\[\[[^\]]*\]\]/g, m => m.replace(/(?<!\\)\|/g, '\\|')).replace(/\$[^$]+\$/g, m => m.replace(/(?<!\\)\|/g, '\\vert ')))
const stray = h => { const m = /.{0,20}(\*\*|\[\[).{0,20}/.exec(h.replace(/<annotation[\s\S]*?<\/annotation>|<pre[\s\S]*?<\/pre>|<code[\s\S]*?<\/code>/g, '').replace(/<[^>]+>/g, '')); if (m) errors.push(`${ctx}: 标记没有渲染：${m[0]}`); return h }
const block = s => stray(md.parse(pipes(String(s))))
const CALL = { intuition: '直觉', pitfall: '常见误解', history: '往事', frontier: '前沿动态', deep: '深入推导', example: '例子' }

function compileBody(src) {
  const blocks = [], toc = []; let buf = []
  let html = ''
  const flushMd = () => { if (buf.join('').trim()) html += block(buf.join('\n')); buf = [] }
  const lines = src.split('\n'); let fence = false
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i]
    if (/^```/.test(l)) fence = !fence
    let m
    if (!fence && (m = /^:::lab\s+([\w-]+)/.exec(l))) {
      flushMd(); if (html) blocks.push({ type: 'html', html }); html = ''
      if (!LABS.has(m[1])) errors.push(`${ctx}: 实验 ${m[1]} 不在 data/labs.txt`)
      blocks.push({ type: 'lab', id: m[1] })
      if (lines[i + 1]?.trim() === ':::') i++
    } else if (!fence && (m = /^:::(\w+)\s*(.*)$/.exec(l))) {
      const [, kind, title] = m
      if (!CALL[kind]) { errors.push(`${ctx}: 未知提示框 ${kind}`); continue }
      flushMd(); const inner = []; i++
      while (i < lines.length && lines[i].trim() !== ':::') inner.push(lines[i++])
      if (i >= lines.length) errors.push(`${ctx}: :::${kind} 没有闭合`)
      const body = block(inner.join('\n')), head = `<span class="call-kind">${CALL[kind]}</span>${title ? inline(title) : ''}`
      html += kind === 'deep' ? `<details class="call deep"><summary>${head}</summary>${body}</details>` : `<aside class="call ${kind}"><p class="call-head">${head}</p>${body}</aside>`
    } else if (!fence && (m = /^## (.+)$/.exec(l))) {
      flushMd(); const id = 's' + toc.length; toc.push({ id, text: m[1].replace(/[$*`]/g, '') }); html += `<h2 id="${id}">${inline(m[1])}</h2>`
    } else buf.push(l)
  }
  flushMd(); if (html) blocks.push({ type: 'html', html })
  return { blocks, toc }
}
// ---- 题目 ----
function question(raw, id, topic, edge) {
  const where = `${ctx} 题 ${id}`, bad = m => errors.push(`${where}: ${m}`)
  if (!raw || typeof raw !== 'object') { bad('格式不对'); return null }
  const { type = 'single', q, explain, level = 1 } = raw
  if (!q) bad('缺 q'); if (!explain || String(explain).length < 15) bad('explain 缺失或太短')
  if (![1, 2, 3].includes(level)) bad('level 只能 1/2/3')
  const base = { id, topic, type, level, q: inline(q ?? ''), explain: inline(explain ?? ''), ...(edge && { edge }) }
  const refer = /选项\s*[A-DＡ-Ｄ]\b|[^A-Za-z][A-D]\s*(选项|项)(?![A-Za-z])/
  if (refer.test(`${q} ${explain}`)) bad('不要用 A/B/C/D 指代选项（界面会打乱顺序）')
  if (type === 'single' || type === 'multi') {
    const o = raw.options
    if (!Array.isArray(o) || o.length < 3 || o.length > 6) { bad('options 要 3~6 个'); return null }
    if (new Set(o.map(String)).size !== o.length) bad('选项重复')
    if (type === 'single') { if (!Number.isInteger(raw.answer) || raw.answer < 0 || raw.answer >= o.length) bad('answer 是从 0 开始的下标')
      const L = o.map(x => String(x).length), a = L[raw.answer], rest = L.filter((_, i) => i !== raw.answer)
      if (a > 14 && a > Math.max(...rest) * 1.6) warns.push(`${where}: 正确选项明显比别的长，容易被猜到`) }
    else if (!Array.isArray(raw.answer) || raw.answer.length < 1 || new Set(raw.answer).size !== raw.answer.length || raw.answer.some(i => !Number.isInteger(i) || i < 0 || i >= o.length)) bad('multi 的 answer 是下标数组')
    return { ...base, options: o.map(inline), answer: raw.answer }
  }
  if (type === 'judge') { if (typeof raw.answer !== 'boolean') bad('judge 的 answer 是 true/false'); return { ...base, answer: raw.answer } }
  if (type === 'order') { if (!Array.isArray(raw.items) || raw.items.length < 3 || raw.items.length > 7) { bad('items 要 3~7 个，按正确顺序写'); return null } return { ...base, items: raw.items.map(inline) } }
  if (type === 'match') { if (!Array.isArray(raw.pairs) || raw.pairs.length < 3 || raw.pairs.length > 6 || raw.pairs.some(p => !Array.isArray(p) || p.length !== 2)) { bad('pairs 要 3~6 对 [左, 右]'); return null }
    if (new Set(raw.pairs.map(p => String(p[1]))).size !== raw.pairs.length) bad('match 右列不能重复'); return { ...base, pairs: raw.pairs.map(p => p.map(inline)) } }
  if (type === 'numeric') { if (typeof raw.answer !== 'number') bad('numeric 的 answer 是数字'); return { ...base, answer: raw.answer, tolerance: raw.tolerance ?? 0, ...(raw.unit && { unit: raw.unit }) } }
  bad('未知题型 ' + type); return null
}
const MIN = { 1: { ch: 950, quiz: 5 }, 2: { ch: 1250, quiz: 6 }, 3: { ch: 1500, quiz: 8 } }
const out = path.join(ROOT, 'public/data')
if (!check) fs.mkdirSync(path.join(out, 'topics'), { recursive: true })
const metas = []; let nq = 0, ns = 0, missing = []
const pos = layout(g)
for (const n of g.nodes) {
  const meta = { id: n.id, title: n.title, en: n.en, year: n.year, weight: n.weight, region: n.region, lobe: n.lobe, prereqs: n.prereqs, depth: n.depth, tagline: '', minutes: 0, quizCount: 0, ready: false, why: {}, ...pos.get(n.id) }
  metas.push(meta)
  if (only.length && !only.includes(n.region) && !only.includes(n.id)) continue
  ctx = `${n.region}/${n.id}`
  const f = path.join(ROOT, 'content', n.region, n.id + '.md'), qf = path.join(ROOT, 'content', n.region, n.id + '.quiz.yaml')
  if (!fs.existsSync(f) || !fs.existsSync(qf)) { missing.push(ctx); continue }
  try {
    const src = fs.readFileSync(f, 'utf8'), fm = /^---\n([\s\S]*?)\n---\n([\s\S]*)$/.exec(src)
    if (!fm) { errors.push(`${ctx}: 缺 frontmatter`); continue }
    const front = YAML.parse(fm[1]), quiz = YAML.parse(fs.readFileSync(qf, 'utf8')), min = MIN[n.weight]
    const { blocks, toc } = compileBody(fm[2])
    const chars = (fm[2].match(/[\u4e00-\u9fff]/g) || []).length
    if (!front.tagline || front.tagline.length > 45) errors.push(`${ctx}: tagline 必填且 ≤45 字`)
    if (!Array.isArray(front.takeaways) || front.takeaways.length < 3) errors.push(`${ctx}: takeaways 至少 3 条`)
    if (!Array.isArray(front.papers) || !front.papers.length) errors.push(`${ctx}: papers 至少 1 篇`)
    if (toc.length < 4) errors.push(`${ctx}: 至少 4 个 ## 小节`)
    if (chars < min.ch) errors.push(`${ctx}: 正文 ${chars} 个汉字，至少要 ${min.ch}`)
    const qs = (quiz.quiz || []).map((q, i) => question(q, `${n.id}#${i}`, n.id)).filter(Boolean)
    if (qs.length < min.quiz) errors.push(`${ctx}: ${qs.length} 道题，至少 ${min.quiz}`)
    if (new Set(qs.map(q => q.type)).size < 3) errors.push(`${ctx}: 题型至少 3 种`)
    const syn = []
    for (const p of n.prereqs) {
      const s = quiz.synapses?.[p]
      if (!s) { errors.push(`${ctx}: 缺突触 ${p}`); continue }
      if (!s.why) errors.push(`${ctx}: 突触 ${p} 缺 why`); else meta.why[p] = inline(s.why)
      const q = question(s, `${p}>${n.id}`, n.id, [p, n.id]); if (q) syn.push(q)
    }
    for (const k of Object.keys(quiz.synapses || {})) if (!n.prereqs.includes(k)) errors.push(`${ctx}: 突触 ${k} 不是它的前置`)
    Object.assign(meta, { tagline: front.tagline, minutes: Math.max(4, Math.round(chars / 300)), quizCount: qs.length, ready: true })
    nq += qs.length; ns += syn.length
    if (!check) fs.writeFileSync(path.join(out, 'topics', n.id + '.json'), JSON.stringify({ id: n.id, blocks, toc, takeaways: (front.takeaways || []).map(inline), papers: front.papers || [], quiz: qs, synapses: syn }))
  } catch (e) { errors.push(`${ctx}: ${e.message}`) }
}
if (!check) fs.writeFileSync(path.join(out, 'graph.json'), JSON.stringify({ lobes: g.lobes, regions: g.regions, nodes: metas }))
if (missing.length) console.log(`还没写的 ${missing.length} 篇:`, missing.join(' '))
warns.forEach(w => console.log('提醒', w)); errors.forEach(e => console.log('错误', e))
console.log(`${metas.filter(m => m.ready).length}/${only.length ? metas.filter(m => only.includes(m.region) || only.includes(m.id)).length : metas.length} 篇，${nq} 道题，${ns} 道突触题，${errors.length} 个错误，${warns.length} 个提醒`)
if ((check || strict) && errors.length || strict && missing.length) process.exit(1)

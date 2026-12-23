// 内容审计：node scripts/audit.mjs [--links]。找 AI 腔、答案长度偏置、被禁来源、孤立知识点；--links 额外检查论文链接。
import fs from 'node:fs'
import path from 'node:path'
import YAML from 'yaml'
import { ROOT, loadGraph } from './graph.mjs'
const g = loadGraph(), links = new Map(), hits = []
const BAD = [/值得注意的是/, /总而言之/, /综上所述/, /在当今/, /不仅仅?是/, /赋能/, /颠覆/, /里程碑式/, /让我们一起/, /众所周知/, /至关重要/, /不可或缺/, /深远(的)?影响/, /开启了.{0,8}(新时代|新篇章)/, /baidu\.com|百家号/]
let longest = 0, singles = 0, judgeTrue = 0, judges = 0; const types = {}, inbound = new Map(g.nodes.map(n => [n.id, 0])), region = {}
for (const n of g.nodes) {
  const f = path.join(ROOT, 'content', n.region, n.id); if (!fs.existsSync(f + '.md') || !fs.existsSync(f + '.quiz.yaml')) continue
  const src = fs.readFileSync(f + '.md', 'utf8'), qs = fs.readFileSync(f + '.quiz.yaml', 'utf8')
  for (const re of BAD) { const m = (src + qs).match(new RegExp(re, 'g')); if (m) hits.push(`${n.region}/${n.id}: ${m[0]} ×${m.length}`) }
  for (const m of src.matchAll(/\[\[([a-z0-9-]+)/g)) inbound.set(m[1], (inbound.get(m[1]) ?? 0) + 1)
  let front, y; try { front = YAML.parse(/^---\n([\s\S]*?)\n---/.exec(src)[1]); y = YAML.parse(qs) } catch (e) { hits.push(`${n.id}: YAML ${e.message.slice(0, 80)}`); continue }
  for (const p of front.papers ?? []) if (p.url) links.set(p.url, [...(links.get(p.url) ?? []), `${n.id}｜${p.title}`])
  for (const m of src.matchAll(/\]\((https?:[^)\s]+)\)/g)) links.set(m[1], [...(links.get(m[1]) ?? []), n.id])
  let L = 0, S = 0
  for (const q of [...(y.quiz ?? []), ...Object.values(y.synapses ?? {})]) {
    types[q.type] = (types[q.type] ?? 0) + 1
    if (q.type === 'judge') { judges++; if (q.answer) judgeTrue++ }
    if (q.type === 'single' && q.options) { const l = q.options.map(o => String(o).length); S++; if (l[q.answer] === Math.max(...l) && l.filter(x => x === l[q.answer]).length === 1) L++ }
  }
  longest += L; singles += S; const R = (region[n.region] ??= [0, 0, 0, 0]); R[0] += L; R[1] += S; for (const q of [...(y.quiz ?? []), ...Object.values(y.synapses ?? {})]) if (q.type === 'judge') { R[3]++; if (q.answer) R[2]++ }
}
console.log('套话/禁用来源:', hits.length ? '\n  ' + hits.join('\n  ') : '无')
console.log('题型:', types, `判断题为真 ${judgeTrue}/${judges}`)
console.log(`单选题正确项独自最长: ${longest}/${singles} = ${(longest / singles * 100).toFixed(0)}%（随机约 25%）`, Object.fromEntries(Object.entries(region).map(([k, v]) => [k, Math.round(v[0] / v[1] * 100) + `% 判断真${v[2]}/${v[3]}`])))
console.log('没被任何正文链接到:', [...inbound].filter(x => !x[1]).map(x => x[0]).join(' ') || '无')
if (process.argv.includes('--links')) {
  const q = [...links.keys()], bad = []; const t0 = Date.now()
  const norm = s => s.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim()
  await Promise.all(Array.from({ length: 12 }, async () => { while (q.length && Date.now() - t0 < 100000) { const u = q.shift(); try {
    const r = await fetch(u, { redirect: 'follow', headers: { 'user-agent': 'Mozilla/5.0 link-check' }, signal: AbortSignal.timeout(12000) })
    if (r.status === 404 || r.status === 410) bad.push(`${r.status} ${u} ${links.get(u)}`)
    else if (/arxiv\.org\/abs/.test(u) && r.ok) { const t = /<meta name="citation_title" content="([^"]+)"/.exec(await r.text())?.[1]?.replace(/&#(\d+);/g, (_, n) => String.fromCharCode(n)).replace(/&quot;/g, '"').replace(/&amp;/g, '&'); const want = links.get(u).map(x => x.split('｜')[1]).filter(Boolean); if (t && want.length && !want.some(w => norm(t).includes(norm(w).slice(0, 24)) || norm(w).includes(norm(t).slice(0, 24)))) bad.push(`标题不符 ${u} 实为《${t}》 写作 ${want.join(' / ')}`) }
    else if (!r.ok) bad.push(`? ${r.status} ${u}`)
  } catch (e) { bad.push(`? ${e.name} ${u}`) } } }))
  console.log(`链接 ${links.size} 个，剩余未查 ${q.length}，可疑 ${bad.length}\n` + bad.sort().join('\n'))
}

// 解析 data/graph.txt + data/regions.yaml，返回校验过的图。
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import YAML from 'yaml'
export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
export function loadGraph() {
  const { lobes, regions } = YAML.parse(fs.readFileSync(path.join(ROOT, 'data/regions.yaml'), 'utf8'))
  const nodes = []; let region = null
  for (const line of fs.readFileSync(path.join(ROOT, 'data/graph.txt'), 'utf8').split('\n')) {
    if (!line.trim() || line.startsWith('#')) continue
    if (line.startsWith('@')) { region = line.slice(1).trim(); if (!regions[region]) throw Error('未知脑区 ' + region); continue }
    const [id, title, en, year, weight, pre, scope] = line.split('|').map(s => s.trim())
    if (scope === undefined) throw Error('列数不对: ' + line)
    nodes.push({ id, title, en, year: +year, weight: +weight, region, lobe: regions[region].lobe, prereqs: pre ? pre.split(',').map(s => s.trim()) : [], scope })
  }
  const by = new Map(nodes.map(n => [n.id, n]))
  if (by.size !== nodes.length) throw Error('id 重复')
  for (const n of nodes) for (const p of n.prereqs) if (!by.has(p)) throw Error(`${n.id} 的前置 ${p} 不存在`)
  const depth = new Map(), stack = new Set()
  const visit = id => {
    if (depth.has(id)) return depth.get(id)
    if (stack.has(id)) throw Error('依赖成环: ' + [...stack, id].join(' -> '))
    stack.add(id)
    const d = Math.max(-1, ...by.get(id).prereqs.map(visit)) + 1
    stack.delete(id); depth.set(id, d); return d
  }
  nodes.forEach(n => (n.depth = visit(n.id)))
  return { lobes, regions, nodes, by }
}
if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const g = loadGraph(), c = {}
  g.nodes.forEach(n => (c[n.region] = (c[n.region] || 0) + 1))
  console.log(g.nodes.length, '节点', g.nodes.reduce((a, n) => a + n.prereqs.length, 0), '条依赖', '最大深度', Math.max(...g.nodes.map(n => n.depth)), c)
}

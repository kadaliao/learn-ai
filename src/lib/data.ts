import type { Graph, Question, Topic, TopicMeta } from './types'

const BASE = import.meta.env.BASE_URL
let graph: Graph
const byId = new Map<string, TopicMeta>()
const children = new Map<string, string[]>()
const topics = new Map<string, Promise<Topic>>()

export async function loadGraph(): Promise<Graph> {
  if (graph) return graph
  const r = await fetch(`${BASE}data/graph.json`)
  if (!r.ok) throw new Error('知识图谱没有加载成功')
  graph = await r.json()
  for (const n of graph.nodes) { byId.set(n.id, n); children.set(n.id, []) }
  for (const n of graph.nodes) for (const p of n.prereqs) children.get(p)!.push(n.id)
  return graph
}
/** 必须在 loadGraph 完成之后调用（App 已保证） */
export const getGraph = () => graph
export const getMeta = (id: string) => byId.get(id)!
export const hasTopic = (id: string) => byId.has(id)
/** 直接以它为前置的知识点 */
export const getChildren = (id: string) => children.get(id) ?? []
export const dyeOf = (id: string) => graph.lobes[byId.get(id)!.lobe].dye

export function loadTopic(id: string): Promise<Topic> {
  let p = topics.get(id)
  if (!p) {
    p = fetch(`${BASE}data/topics/${id}.json`).then(r => {
      if (!r.ok) throw new Error('这篇讲解没有加载成功')
      return r.json()
    })
    p.catch(() => topics.delete(id))
    topics.set(id, p)
  }
  return p
}
/** 载入若干知识点的全部题目（含突触题） */
export async function loadQuestions(ids: string[]): Promise<Question[]> {
  const list = await Promise.all(ids.map(id => loadTopic(id).catch(() => null)))
  return list.flatMap(t => (t ? [...t.quiz, ...t.synapses] : []))
}
/** 某知识点的全部祖先（学它之前要会的），按依赖深度排序 */
export function ancestors(id: string): string[] {
  const seen = new Set<string>()
  const go = (x: string) => getMeta(x).prereqs.forEach(p => { if (!seen.has(p)) { seen.add(p); go(p) } })
  go(id)
  return [...seen].sort((a, b) => getMeta(a).depth - getMeta(b).depth || getMeta(a).year - getMeta(b).year)
}

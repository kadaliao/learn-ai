// 全站共享类型。改这里之前先想清楚谁在用。
export type LobeId = 'roots' | 'learning' | 'senses' | 'language' | 'mind' | 'horizon'
export interface Lobe { name: string; dye: string; note: string }
export interface Region { lobe: LobeId; name: string; en: string; intro?: string }
export interface TopicMeta {
  id: string; title: string; en: string; year: number; weight: 1 | 2 | 3
  region: string; lobe: LobeId; prereqs: string[]; depth: number
  tagline: string; minutes: number; quizCount: number
  /** 是否已有讲解内容 */
  ready: boolean
  /** 每条前置边的一句话说明，键是前置 id */
  why: Record<string, string>
  /** 两种布局下的位置；parent/load 是知识树里的主枝父节点与子树规模（决定枝干粗细） */
  brain: [number, number, number]; tree: [number, number, number]
  parent: string | null; load: number
}
export interface Graph {
  lobes: Record<LobeId, Lobe>; regions: Record<string, Region>; nodes: TopicMeta[]
}
export type Block =
  | { type: 'html'; html: string }
  | { type: 'lab'; id: string }
export interface Paper { title: string; authors: string; year: number; url?: string; note?: string }

interface QBase {
  /** 全局唯一：`topic#3` 或突触题 `from>to` */
  id: string; topic: string; level: 1 | 2 | 3
  /** 题干与解析都是已经编译好的 HTML（含 KaTeX） */
  q: string; explain: string
  /** 突触题才有：连接的是哪条依赖边 */
  edge?: [string, string]
}
export type Question =
  | (QBase & { type: 'single'; options: string[]; answer: number })
  | (QBase & { type: 'multi'; options: string[]; answer: number[] })
  | (QBase & { type: 'judge'; answer: boolean })
  | (QBase & { type: 'order'; items: string[] })            // items 按正确顺序给出，界面负责打乱
  | (QBase & { type: 'match'; pairs: [string, string][] })  // 左右一一对应，界面负责打乱右列
  | (QBase & { type: 'numeric'; answer: number; tolerance: number; unit?: string })

export interface Topic {
  id: string; blocks: Block[]; toc: { id: string; text: string }[]
  takeaways: string[]; papers: Paper[]
  quiz: Question[]; synapses: Question[]
}

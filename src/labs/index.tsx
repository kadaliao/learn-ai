// 实验注册表：每个实验一个文件 src/labs/<id>.tsx，默认导出组件。按需加载。
import { Component, lazy, Suspense, type ComponentType, type ReactNode } from 'react'
const files = import.meta.glob<{ default: ComponentType }>(['./*.tsx', '!./index.tsx', '!./kit.tsx'])
const cache = new Map<string, ComponentType>()
class Guard extends Component<{ children: ReactNode }, { bad: boolean }> {
  state = { bad: false }
  static getDerivedStateFromError() { return { bad: true } }
  render() { return this.state.bad ? <div className="lab"><p className="lab-hint">这个实验出错了，刷新页面可以重试。讲解和题目不受影响。</p></div> : this.props.children }
}
export function Lab({ id }: { id: string }) {
  const load = files[`./${id}.tsx`]
  if (!load) return null
  if (!cache.has(id)) cache.set(id, lazy(load))
  const L = cache.get(id)!
  return <Guard><Suspense fallback={<div className="lab" style={{ minHeight: 320 }}><p className="lab-hint">正在布置实验台…</p></div>}><L /></Suspense></Guard>
}
export const hasLab = (id: string) => `./${id}.tsx` in files

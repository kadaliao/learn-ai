// 大脑引擎与界面之间的信号总线。
export type Signal =
  | { type: 'fire'; id: string; strength: number }                 // 某个神经元放电
  | { type: 'transmit'; from: string; to: string; strength: number } // 信号沿一条边传过去，形成/加固突触
  | { type: 'miss'; id: string }                                   // 答错：短暂的抑制性闪烁
  | { type: 'focus'; id: string | null }                           // 镜头飞过去
const subs = new Set<(s: Signal) => void>()
export const bus = {
  emit: (s: Signal) => subs.forEach(f => f(s)),
  on(f: (s: Signal) => void) { subs.add(f); return () => { subs.delete(f) } },
}

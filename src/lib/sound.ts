// 放电的声音：五声音阶拨弦 + 简易混响。只在用户动作引发信号时响。
import type { LobeId } from './types'
let ctx: AudioContext | null = null, bus: GainNode, wet: ConvolverNode
const SCALE = [0, 3, 5, 7, 10], ROOT: Record<LobeId, number> = { roots: 146.8, learning: 174.6, senses: 196, language: 220, mind: 261.6, horizon: 293.7 }
function init() {
  if (ctx) { if (ctx.state === 'suspended') void ctx.resume(); return ctx }
  ctx = new AudioContext(); bus = ctx.createGain(); bus.gain.value = 0.16; bus.connect(ctx.destination)
  const n = ctx.sampleRate * 2.2, buf = ctx.createBuffer(2, n, ctx.sampleRate)
  for (let c = 0; c < 2; c++) { const d = buf.getChannelData(c); for (let i = 0; i < n; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / n, 3.2) }
  wet = ctx.createConvolver(); wet.buffer = buf; const g = ctx.createGain(); g.gain.value = 0.5; wet.connect(g).connect(bus); return ctx
}
function pluck(f: number, at = 0, vol = 1, len = 1.1, type: OscillatorType = 'triangle') {
  const c = init(), t = c.currentTime + at, o = c.createOscillator(), g = c.createGain(), lp = c.createBiquadFilter()
  o.type = type; o.frequency.value = f; lp.type = 'lowpass'; lp.frequency.setValueAtTime(f * 6, t); lp.frequency.exponentialRampToValueAtTime(f * 1.4, t + len * 0.6)
  g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(vol, t + 0.008); g.gain.exponentialRampToValueAtTime(0.0008, t + len)
  o.connect(lp).connect(g); g.connect(bus); g.connect(wet); o.start(t); o.stop(t + len + 0.05)
}
const note = (l: LobeId, k: number) => ROOT[l] * Math.pow(2, (SCALE[k % 5] + 12 * Math.floor(k / 5)) / 12)
export const sound = {
  fire(l: LobeId) { const k = Math.floor(Math.random() * 5); pluck(note(l, k), 0, 0.8); pluck(note(l, k + 5), 0.05, 0.25, 0.8, 'sine') },
  transmit(a: LobeId, b: LobeId) { [0, 2, 4, 6].forEach((k, i) => pluck(note(i < 2 ? a : b, k), i * 0.11, 0.6, 1.3)); pluck(note(b, 9), 0.62, 0.45, 2.2, 'sine') },
  miss() { pluck(98, 0, 0.7, 0.5, 'sine'); pluck(92, 0.03, 0.4, 0.5, 'sine') },
}

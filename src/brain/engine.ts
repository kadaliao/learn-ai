import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js'
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js'
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js'
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js'
import { bakeShell } from './shell'
import type { Graph, TopicMeta } from '../lib/types'
import * as S from './shaders'

export type Layout = 'brain' | 'tree'
interface Edge { from: number; to: number; primary: boolean }
interface Pulse { edge: number; at: number; strength: number; hop: number; grow: boolean }
export interface EngineEvents { onHover(id: string | null): void; onSelect(id: string | null): void }

const rng = (s: number) => () => { s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
const ease = (x: number) => x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2
const SPARKS = 720
THREE.ColorManagement.enabled = false // 全程在显示空间里调色，荧光叠加更通透

export class BrainEngine {
  readonly nodes: TopicMeta[]; readonly edges: Edge[] = []
  private index = new Map<string, number>(); private out: number[][] = []; private edgeAt = new Map<string, number>()
  private renderer: THREE.WebGLRenderer; private scene = new THREE.Scene(); private camera: THREE.PerspectiveCamera
  private controls: OrbitControls; private composer: EffectComposer; private bloom: UnrealBloomPass; private finish!: ShaderPass; private litAvg = 0
  private tex: THREE.DataTexture; private D: Float32Array
  private uni: Record<string, THREE.IUniform>; private shellU = { uShell: { value: 1 }, uLit: { value: 0 } }
  private pos: Float32Array                      // 当前位置（含呼吸漂移）
  private lit: Float32Array; private litGoal: Float32Array; private hl: Float32Array; private hlGoal: Float32Array
  private growGoal: Float32Array; private grow: Float32Array
  private syn: Float32Array; private synGoal: Float32Array
  private eState!: THREE.InstancedBufferAttribute; private eHl!: THREE.InstancedBufferAttribute
  private sparks!: THREE.BufferGeometry; private sparkAt = 0
  private pulses: Pulse[] = []; private refr: Float32Array
  private labels: HTMLElement[] = []; private regionLabels: { el: HTMLElement; ids: number[]; color: string }[] = []
  private mix = 0; private mixFrom = 0; private mixTo = 0; private mixT = 1
  private fly: { t: number; d: number; p0: THREE.Vector3; p1: THREE.Vector3; q0: THREE.Vector3; q1: THREE.Vector3 } | null = null
  private inset = { r: 0, b: 0, cr: 0, cb: 0 }
  private pair: number[] = []; private pairUntil = 0; private hover = -1; private sel = -1; private path: Set<number> | null = null; private lobeFocus: string | null = null
  private time = 10; private last = 0; private raf = 0; private frame = 0; private slow = 0; private ratio: number
  private idleAt = 0; private nextIdle = 12; private touchAt = 0; private pathWave = 0; private pathOrder: number[] = []
  private calm = matchMedia('(prefers-reduced-motion: reduce)').matches
  private proj: Float32Array; private ro: ResizeObserver; private w = 1; private h = 1
  /** 给脑电图用的瞬时活动量 */
  activity = 0
  quiet = false

  constructor(private host: HTMLElement, private labelHost: HTMLElement, private graph: Graph, private ev: EngineEvents) {
    this.nodes = graph.nodes; const N = this.nodes.length
    this.nodes.forEach((n, i) => this.index.set(n.id, i))
    this.out = this.nodes.map(() => [])
    this.nodes.forEach((n, i) => n.prereqs.forEach(p => { const k = this.edges.length, a = this.index.get(p)!; this.edges.push({ from: a, to: i, primary: n.parent === p }); this.out[a].push(k); this.edgeAt.set(p + '>' + n.id, k) }))
    const f = () => new Float32Array(N)
    this.lit = f(); this.litGoal = f(); this.hl = f().fill(1); this.hlGoal = f().fill(1); this.grow = f(); this.growGoal = f(); this.refr = f(); this.pos = new Float32Array(N * 3); this.proj = new Float32Array(N * 3)
    this.syn = new Float32Array(this.edges.length); this.synGoal = new Float32Array(this.edges.length)
    this.D = new Float32Array(N * 2 * 4)
    this.tex = new THREE.DataTexture(this.D, N, 2, THREE.RGBAFormat, THREE.FloatType); this.tex.minFilter = this.tex.magFilter = THREE.NearestFilter
    this.uni = { uN: { value: this.tex }, uTime: { value: 0 }, uTree: { value: 0 }, uFocus: { value: 150 }, uPx: { value: 0.001 } }

    this.ratio = Math.min(1.75, devicePixelRatio || 1)
    this.renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' })
    this.renderer.setPixelRatio(this.ratio); this.renderer.setClearColor(0x0b0820); this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace
    host.appendChild(this.renderer.domElement)
    this.camera = new THREE.PerspectiveCamera(42, 1, 1, 1200); this.camera.position.set(-60, 26, 205)
    this.controls = new OrbitControls(this.camera, this.renderer.domElement)
    Object.assign(this.controls, { enableDamping: true, dampingFactor: 0.06, minDistance: 22, maxDistance: 420, rotateSpeed: 0.55, zoomSpeed: 0.7, autoRotate: !this.calm, autoRotateSpeed: 0.28 })
    this.controls.addEventListener('start', () => { this.fly = null; this.touchAt = performance.now() })
    this.build()
    this.composer = new EffectComposer(this.renderer, new THREE.WebGLRenderTarget(2, 2, { type: THREE.HalfFloatType, samples: 2 }))
    this.composer.addPass(new RenderPass(this.scene, this.camera))
    this.bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.42, 0.5, 0.34); this.composer.addPass(this.bloom)
    this.composer.addPass((this.finish = new ShaderPass({ uniforms: { tDiffuse: { value: null }, uExp: { value: 1.25 } }, vertexShader: 'varying vec2 vUv; void main(){ vUv=uv; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }', fragmentShader: S.finishFrag })))
    this.makeLabels(); this.bind()
    this.ro = new ResizeObserver(() => this.resize()); this.ro.observe(host); this.resize()
    this.last = performance.now(); this.tick(this.last)
  }

  // ---------- 几何 ----------
  private mat(vs: string, fs: string, extra = {}) {
    return new THREE.ShaderMaterial({ vertexShader: vs, fragmentShader: fs, uniforms: { ...this.uni, ...extra }, transparent: true, depthTest: false, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide, toneMapped: false })
  }
  private strip(segs: number) { // x: 0..1 沿线, y: ±1 横向
    const g = new THREE.InstancedBufferGeometry(), v: number[] = [], ix: number[] = []
    for (let i = 0; i <= segs; i++) v.push(i / segs, -1, 0, i / segs, 1, 0)
    for (let i = 0; i < segs; i++) { const a = i * 2; ix.push(a, a + 1, a + 2, a + 1, a + 3, a + 2) }
    g.setAttribute('position', new THREE.Float32BufferAttribute(v, 3)); g.setIndex(ix); return g
  }
  private add(o: THREE.Object3D, order: number) { o.frustumCulled = false; o.renderOrder = order; this.scene.add(o); return o }
  private build() {
    const N = this.nodes.length, dye = this.nodes.map(n => { const c = new THREE.Color(this.graph.lobes[n.lobe].dye); const regs = Object.keys(this.graph.regions).filter(r => this.graph.regions[r].lobe === n.lobe); const h = { h: 0, s: 0, l: 0 }; c.getHSL(h); return c.setHSL((h.h + (regs.indexOf(n.region) - 1) * 0.028 + 1) % 1, h.s, h.l) })
    // 树突
    const P: number[] = [], Q: number[] = [], R: number[] = [], C: number[] = [], I: number[] = []
    const v = new THREE.Vector3(), axis = new THREE.Vector3()
    this.nodes.forEach((n, i) => {
      const r = rng(i * 7919 + 17), reach = 5.2 + n.weight * 1.9, count = 4 + n.weight + Math.floor(r() * 2)
      const branch = (p: THREE.Vector3, d: THREE.Vector3, len: number, rad: number, dist: number, level: number) => {
        const segs = 4; let a = p.clone(); const dir = d.clone()
        for (let k = 0; k < segs; k++) {
          dir.add(v.set(r() - 0.5, r() - 0.5, r() - 0.5).multiplyScalar(0.62)).normalize()
          const b = a.clone().addScaledVector(dir, len / segs), r1 = rad * (1 - ((k + 1) / segs) * 0.35), d1 = dist + len / segs / (reach * 1.25)
          P.push(a.x, a.y, a.z); Q.push(b.x, b.y, b.z); R.push(rad * (1 - (k / segs) * 0.35), r1, dist, d1); C.push(dye[i].r, dye[i].g, dye[i].b); I.push(i); a = b; dist = d1
        }
        if (level < 2 + (n.weight > 1 ? 1 : 0)) for (let c = 0, kids = r() < 0.25 ? 3 : 2; c < kids; c++) {
          axis.set(r() - 0.5, r() - 0.5, r() - 0.5).normalize()
          branch(a, dir.clone().applyAxisAngle(axis, 0.45 + r() * 0.5), len * (0.6 + r() * 0.2), rad * 0.6, dist, level + 1)
        }
      }
      for (let k = 0; k < count; k++) { // 斐波那契球面均匀出芽
        const y = 1 - ((k + 0.5) / count) * 2, th = k * 2.39996 + r() * 0.8, q = Math.sqrt(1 - y * y)
        const d = new THREE.Vector3(Math.cos(th) * q, y, Math.sin(th) * q)
        branch(d.clone().multiplyScalar(0.7 + n.weight * 0.22), d, reach * (0.36 + r() * 0.16), 0.17 + n.weight * 0.045, 0, 0)
      }
    })
    const dg = this.strip(1), ia = (a: number[] | Float32Array, k: number) => new THREE.InstancedBufferAttribute(a instanceof Float32Array ? a : new Float32Array(a), k)
    dg.setAttribute('iP', ia(P, 3)); dg.setAttribute('iQ', ia(Q, 3)); dg.setAttribute('iR', ia(R, 4)); dg.setAttribute('iC', ia(C, 3)); dg.setAttribute('iN', ia(I, 1)); dg.instanceCount = I.length
    this.add(new THREE.Mesh(dg, this.mat(S.dendriteVert, S.dendriteFrag)), 3)
    // 轴突
    const E = this.edges.length, e1: number[] = [], ca: number[] = [], cb: number[] = [], w: number[] = [], r = rng(99)
    for (const e of this.edges) {
      e1.push(e.from, e.to, r()); ca.push(...dye[e.from].toArray()); cb.push(...dye[e.to].toArray())
      w.push(0.13, e.primary ? 0.16 + Math.sqrt(this.nodes[e.to].load) * 0.17 : 0.07)
    }
    const ag = this.strip(56), E1 = ia(e1, 3), Ca = ia(ca, 3)
    this.eState = ia(new Float32Array(E * 4).map((_, i) => i % 4 === 1 ? -99 : i % 4 === 3 ? 1 : 0), 4); this.eState.setUsage(THREE.DynamicDrawUsage)
    this.eHl = ia(new Float32Array(E * 2).fill(1), 2); this.eHl.setUsage(THREE.DynamicDrawUsage)
    ag.setAttribute('iE', E1); ag.setAttribute('iS', this.eState); ag.setAttribute('iHl', this.eHl); ag.setAttribute('iCa', Ca); ag.setAttribute('iCb', ia(cb, 3)); ag.setAttribute('iW', ia(w, 2)); ag.instanceCount = E
    this.add(new THREE.Mesh(ag, this.mat(S.axonVert, S.axonFrag)), 2)
    // 突触小结：每条边末端 5 粒。divisor=5 让它们共用同一份边状态
    const quad = () => { const g = new THREE.InstancedBufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute([-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0], 3)); g.setIndex([0, 1, 2, 0, 2, 3]); return g }
    for (let k = 0; k < 5; k++) {
      const bg = quad(), o: number[] = []
      for (let i = 0; i < E; i++) o.push(r() * 2 - 1, r() * 2 - 1, r() * 2 - 1, 0.42 + r() * 0.42)
      bg.setAttribute('iE', E1); bg.setAttribute('iS', this.eState); bg.setAttribute('iHl', this.eHl); bg.setAttribute('iCa', Ca); bg.setAttribute('iO', ia(o, 4)); bg.instanceCount = E
      this.add(new THREE.Mesh(bg, this.mat(S.boutonVert, S.boutonFrag)), 5)
    }
    // 胞体
    const sg = quad(), z: number[] = []
    this.nodes.forEach(n => z.push(1.15 + n.weight * 0.42, r()))
    sg.setAttribute('iN', ia(this.nodes.map((_, i) => i), 1)); sg.setAttribute('iC', ia(dye.flatMap(c => c.toArray()), 3)); sg.setAttribute('iZ', ia(z, 2)); sg.instanceCount = N
    this.add(new THREE.Mesh(sg, this.mat(S.somaVert, S.somaFrag)), 4)
    // 神经递质
    const pg = (this.sparks = new THREE.BufferGeometry())
    for (const [name, k] of [['position', 3], ['iV', 3], ['iT', 4], ['iC', 3]] as const) { const a = new THREE.BufferAttribute(new Float32Array(SPARKS * k), k); a.setUsage(THREE.DynamicDrawUsage); if (name === 'iT') a.array.fill(-99); pg.setAttribute(name, a) }
    this.add(new THREE.Points(pg, this.mat(S.sparkVert, S.sparkFrag)), 6)
    // 浮尘
    const dp: number[] = [], dd: number[] = []
    for (let i = 0; i < 1100; i++) { const R = 60 + 240 * Math.cbrt(r()), y = r() * 2 - 1, a = r() * 6.283, q = Math.sqrt(1 - y * y); dp.push(Math.cos(a) * q * R, y * R * 0.7, Math.sin(a) * q * R); dd.push(r() * 2 - 1, r() * 2 - 1, r() * 2 - 1, r()) }
    const du = new THREE.BufferGeometry(); du.setAttribute('position', new THREE.Float32BufferAttribute(dp, 3)); du.setAttribute('iD', new THREE.Float32BufferAttribute(dd, 4))
    this.add(new THREE.Points(du, this.mat(S.dustVert, S.dustFrag)), 0)
    // 脑壳
    const shell = new THREE.Mesh(bakeShell(), this.mat(S.shellVert, S.shellFrag, this.shellU))
    ;(shell.material as THREE.ShaderMaterial).side = THREE.FrontSide
    this.add(shell, 1)
  }

  // ---------- 标签与拾取 ----------
  private makeLabels() {
    this.nodes.forEach(n => {
      const el = document.createElement('button'); el.className = 'nl'; el.tabIndex = -1; el.textContent = n.title.split('：')[0]; el.style.setProperty('--dye', this.graph.lobes[n.lobe].dye); el.dataset.id = n.id
      el.addEventListener('click', () => this.ev.onSelect(n.id)); this.labelHost.appendChild(el); this.labels.push(el)
    })
    for (const [id, r] of Object.entries(this.graph.regions)) {
      const el = document.createElement('div'); el.className = 'rl'; el.textContent = r.name; el.style.setProperty('--dye', this.graph.lobes[r.lobe].dye); this.labelHost.appendChild(el)
      this.regionLabels.push({ el, ids: this.nodes.flatMap((n, i) => n.region === id ? [i] : []), color: r.lobe })
    }
  }
  private bind() {
    const el = this.renderer.domElement; let down: [number, number] | null = null
    const at = (e: PointerEvent) => { const b = el.getBoundingClientRect(); return this.pick(e.clientX - b.left, e.clientY - b.top, e.pointerType === 'touch' ? 30 : 20) }
    el.addEventListener('pointermove', e => { if (e.buttons || e.pointerType === 'touch') return; const i = at(e); if (i !== this.hover) { this.hover = i; el.style.cursor = i < 0 ? 'grab' : 'pointer'; this.ev.onHover(i < 0 ? null : this.nodes[i].id) } })
    el.addEventListener('pointerleave', () => { if (this.hover >= 0) { this.hover = -1; this.ev.onHover(null) } })
    el.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY] })
    el.addEventListener('pointerup', e => { if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 6) { const i = at(e); this.ev.onSelect(i < 0 ? null : this.nodes[i].id) } down = null })
  }
  private pick(x: number, y: number, R: number) {
    let best = -1, bd = R
    for (let i = 0; i < this.nodes.length; i++) { if (this.grow[i] < 0.6 || this.proj[i * 3 + 2] > 1) continue; const d = Math.hypot(this.proj[i * 3] - x, this.proj[i * 3 + 1] - y) - (this.hl[i] > 0.5 ? 0 : -8); if (d < bd) { bd = d; best = i } }
    return best
  }
  private updateLabels() {
    const N = this.nodes.length, v = new THREE.Vector3(), dist = this.camera.position.distanceTo(this.controls.target)
    for (let i = 0; i < N; i++) { v.set(this.pos[i * 3], this.pos[i * 3 + 1], this.pos[i * 3 + 2]); const vz = v.distanceTo(this.camera.position); v.project(this.camera); this.proj[i * 3] = (v.x * 0.5 + 0.5) * this.w; this.proj[i * 3 + 1] = (-v.y * 0.5 + 0.5) * this.h; this.proj[i * 3 + 2] = v.z > 1 ? 9 : vz / 1000 }
    const near = dist < 118
    if (this.frame % 5 === 0) {
      // 贪心避让：重要的、近的、高亮的先占位
      const boxes: [number, number, number, number][] = [], order = this.nodes.map((_, i) => i).filter(i => this.grow[i] > 0.8 && this.proj[i * 3 + 2] < 9)
      const special = (i: number) => i === this.sel || (this.time < this.pairUntil && this.pair.includes(i)) || i === this.hover || (this.path?.has(i) ?? false) || this.hl[i] > 1.08
      const score = (i: number) => (special(i) ? 100 : 0) + this.nodes[i].weight * 3 + this.lit[i] * 2 - this.proj[i * 3 + 2] * 60
      order.sort((a, b) => score(b) - score(a)); const show = new Set<number>()
      const RL = this.regionLabels; const regionOn = !near && !this.path && this.sel < 0
      RL.forEach(l => {
        const live = l.ids.filter(i => this.grow[i] > 0.8); let on = regionOn && live.length > 1 && (!this.lobeFocus || this.lobeFocus === l.color)
        if (on) { let x = 0, y = 0; live.forEach(i => { x += this.proj[i * 3]; y += this.proj[i * 3 + 1] }); x /= live.length; y /= live.length; l.el.dataset.x = String(x); l.el.dataset.y = String(y); const b: [number, number, number, number] = [x - 52, y - 15, x + 52, y + 15]; if (boxes.some(o => o[0] < b[2] && o[2] > b[0] && o[1] < b[3] && o[3] > b[1])) on = false; else boxes.push(b) }
        l.el.classList.toggle('on', on)
      })
      for (const i of order) {
        const sp = special(i); if (!sp && (this.hl[i] < 0.6 || (!near && !this.lobeFocus))) continue
        if (!sp && this.proj[i * 3 + 2] * 1000 > dist * 1.25) continue
        const len = this.labels[i].textContent!.length * (this.nodes[i].weight > 2 ? 14 : 13) + 8, x = this.proj[i * 3], y = this.proj[i * 3 + 1] + 14
        const b: [number, number, number, number] = [x - len / 2, y, x + len / 2, y + 20]
        if (i !== this.sel && i !== this.hover && boxes.some(o => o[0] < b[2] && o[2] > b[0] && o[1] < b[3] && o[3] > b[1])) continue
        boxes.push(b); show.add(i)
      }
      this.labels.forEach((el, i) => { el.classList.toggle('on', show.has(i)); el.classList.toggle('sel', i === this.sel || i === this.hover); el.classList.toggle('lit', this.lit[i] > 0.5) })
    }
    this.labels.forEach((el, i) => { if (el.classList.contains('on')) el.style.transform = `translate(${this.proj[i * 3].toFixed(1)}px,${(this.proj[i * 3 + 1] + 14).toFixed(1)}px) translateX(-50%)` })
    this.regionLabels.forEach(l => { if (l.el.classList.contains('on')) l.el.style.transform = `translate(${(+l.el.dataset.x!).toFixed(1)}px,${(+l.el.dataset.y!).toFixed(1)}px) translate(-50%,-50%)` })
  }

  // ---------- 对外接口 ----------
  /** 点亮程度与突触强度（0..1），键分别为节点 id 与 `from>to` */
  setState(lit: (n: TopicMeta) => number, syn: (from: string, to: string) => number) {
    this.nodes.forEach((n, i) => { this.litGoal[i] = lit(n) })
    this.edges.forEach((e, k) => { this.synGoal[k] = syn(this.nodes[e.from].id, this.nodes[e.to].id) })
    this.shellU.uLit.value = this.litGoal.reduce((a, b) => a + b, 0) / this.litGoal.length
  }
  setLayout(l: Layout) {
    const to = l === 'tree' ? 1 : 0; if (to === this.mixTo) return
    this.mixFrom = this.mix; this.mixTo = to; this.mixT = 0
    if (this.sel < 0) this.home(l)
  }
  /** 哪些知识点已经“出生” */
  setGrown(fn: (n: TopicMeta) => boolean, instant = false) { this.nodes.forEach((n, i) => { this.growGoal[i] = fn(n) ? 1 : 0; if (instant) this.grow[i] = this.growGoal[i] }) }
  setLobe(lobe: string | null) { this.lobeFocus = lobe; this.refreshHl(); if (lobe) this.frameNodes(this.nodes.flatMap((n, i) => n.lobe === lobe ? [i] : []), 1.45) }
  setPath(ids: string[] | null) { this.path = ids ? new Set(ids.map(i => this.index.get(i)!)) : null; this.pathOrder = ids ? ids.map(i => this.index.get(i)!) : []; this.pathWave = 0; this.refreshHl(); if (ids) this.frameNodes([...this.path!], 1.25) }
  select(id: string | null, move = true) {
    this.sel = id ? this.index.get(id)! : -1; this.refreshHl()
    if (id && move) { const i = this.sel; this.flyTo(this.home3(i), 74 + this.nodes[i].weight * 6) }
  }
  setInset(right: number, bottom: number) { this.inset.r = right; this.inset.b = bottom }
  home(l: Layout = this.mixTo ? 'tree' : 'brain', d = 1.6) {
    const narrow = this.w / this.h < 0.8 ? (l === 'tree' ? 2.15 : 1.85) : 1
    const p = l === 'brain' ? new THREE.Vector3(-66, 34, 172) : new THREE.Vector3(40, 22, 208)
    this.go(p.multiplyScalar(narrow), new THREE.Vector3(0, l === 'brain' ? -4 : -3, 0), d)
  }
  zoom(f: number) { const o = this.camera.position.clone().sub(this.controls.target).multiplyScalar(f); o.clampLength(26, 400); this.go(this.controls.target.clone().add(o), this.controls.target.clone(), 0.5) }
  fire(id: string, strength = 0.8) { this.fireAt(this.index.get(id)!, strength, 0) }
  miss(id: string) { this.fireAt(this.index.get(id)!, -0.7, 9) }
  transmit(from: string, to: string, strength = 1) {
    const k = this.edgeAt.get(from + '>' + to); if (k === undefined) return
    const e = this.edges[k]; this.fireAt(e.from, 0.7, 9); this.launch(k, strength, 1, this.sel >= 0 ? 0.75 : 0.22, true)
    this.pair = [e.from, e.to]; this.pairUntil = this.time + 6; this.touchAt = performance.now() + 4000
    if (this.sel >= 0) { // 转到能同时看清两端的侧面，再让信号出发
      const a = this.home3(e.from), b = this.home3(e.to), ax = b.clone().sub(a), L = ax.length(), c = a.add(b).multiplyScalar(0.5); ax.normalize()
      const o = this.camera.position.clone().sub(c); o.addScaledVector(ax, -o.dot(ax)); if (o.length() < 1) o.set(0, 0.2, 1); o.normalize(); o.y = THREE.MathUtils.clamp(o.y, -0.6, 0.6)
      this.go(c.clone().addScaledVector(o.normalize(), Math.max(62, L * 2.1)), c, 1)
    }
  }
  screenOf(id: string) { const i = this.index.get(id)! * 3; return { x: this.proj[i], y: this.proj[i + 1] } }
  dye(id: string) { return this.graph.lobes[this.nodes[this.index.get(id)!].lobe].dye }
  /** 学习路线演示：从根到目标依次放电 */
  playPath() { this.pathWave = 0.0001 }
  dispose() { cancelAnimationFrame(this.raf); this.ro.disconnect(); this.controls.dispose(); this.scene.traverse(o => { const m = o as THREE.Mesh; m.geometry?.dispose(); (m.material as THREE.Material)?.dispose?.() }); this.bloom.dispose(); this.composer.dispose(); this.tex.dispose(); this.renderer.dispose(); this.renderer.domElement.remove(); this.labelHost.replaceChildren() }

  // ---------- 内部 ----------
  private home3(i: number) { const n = this.nodes[i], m = this.mixTo; return new THREE.Vector3(...n.brain).lerp(new THREE.Vector3(...n.tree), m) }
  private go(p: THREE.Vector3, q: THREE.Vector3, d: number) { this.fly = { t: 0, d: this.calm ? 0.01 : d, p0: this.camera.position.clone(), p1: p, q0: this.controls.target.clone(), q1: q } }
  private flyTo(c: THREE.Vector3, dist: number, d = 1.35) {
    // 从外侧看向目标，避免穿过整个脑子
    const o = this.camera.position.clone().sub(this.controls.target).normalize(), outw = c.clone().setY(c.y * 0.4); if (outw.length() > 8) o.addScaledVector(outw.normalize(), 0.75); o.y = THREE.MathUtils.clamp(o.y, -0.25, 0.5); o.normalize()
    this.go(c.clone().addScaledVector(o, dist * (this.w / this.h < 0.8 ? 1.25 : 1)), c, d)
  }
  private frameNodes(ix: number[], pad: number, min = 70) {
    const b = new THREE.Box3(); ix.forEach(i => b.expandByPoint(this.home3(i))); const c = b.getCenter(new THREE.Vector3()), r = b.getSize(new THREE.Vector3()).length() / 2
    const fit = r * pad / Math.tan((this.camera.fov * Math.PI) / 360) / Math.min(1, ((this.w - Math.abs(this.inset.r)) / this.h) * 1.05)
    this.flyTo(c, Math.max(min, fit))
  }
  private refreshHl() {
    const s = this.sel, near = new Set<number>(); if (s >= 0 && !this.path) { near.add(s); this.edges.forEach(e => { if (e.from === s) near.add(e.to); if (e.to === s) near.add(e.from) }) }
    this.nodes.forEach((n, i) => { this.hlGoal[i] = i === s ? 2 : this.path ? (this.path.has(i) ? 1.35 : 0) : s >= 0 ? (near.has(i) ? 1.1 : 0.32) : this.lobeFocus ? (n.lobe === this.lobeFocus ? 1.15 : 0.08) : 1 })
  }
  private fireAt(i: number, s: number, hop: number) {
    if (this.grow[i] < 0.7 || (hop > 0 && hop < 9 && this.time - this.refr[i] < 1.1)) return
    this.refr[i] = this.time; this.D[(this.nodes.length + i) * 4 + 2] = this.time; this.D[(this.nodes.length + i) * 4 + 3] = s
    this.activity = Math.min(1.6, this.activity + Math.abs(s) * 0.55)
    if (s <= 0 || hop >= 5) return
    // 激活沿已形成的突触扩散，强度按突触权重衰减
    this.out[i].map(k => [k, this.syn[k]] as const).filter(x => x[1] > 0.14).sort((a, b) => b[1] - a[1]).slice(0, 5).forEach(([k, w], j) => { const t = s * (0.35 + 0.55 * w); if (t > 0.16) this.launch(k, t, hop + 1, 0.18 + j * 0.05) })
  }
  private launch(k: number, strength: number, hop: number, delay = 0, grow = false) {
    const e = this.edges[k], a = e.from * 3, b = e.to * 3, L = Math.hypot(this.pos[a] - this.pos[b], this.pos[a + 1] - this.pos[b + 1], this.pos[a + 2] - this.pos[b + 2])
    const dur = THREE.MathUtils.clamp(L / 46, 0.45, 1.7) * (grow ? 1.9 : 1), arr = this.eState.array as Float32Array
    arr[k * 4 + 1] = this.time + delay; arr[k * 4 + 2] = strength; arr[k * 4 + 3] = dur; this.pulses.push({ edge: k, at: this.time + delay + dur, strength, hop, grow })
  }
  private burst(k: number, n: number) {
    const e = this.edges[k], g = this.sparks, P = g.getAttribute('position'), V = g.getAttribute('iV'), T = g.getAttribute('iT'), C = g.getAttribute('iC'), c = new THREE.Color(this.graph.lobes[this.nodes[e.from].lobe].dye)
    const a = new THREE.Vector3().fromArray(this.pos, e.from * 3), b = new THREE.Vector3().fromArray(this.pos, e.to * 3), d = a.sub(b).normalize(), p = b.clone().addScaledVector(d, 3), v = new THREE.Vector3()
    for (let j = 0; j < n; j++) { const i = this.sparkAt++ % SPARKS; P.setXYZ(i, p.x, p.y, p.z); v.randomDirection().multiplyScalar(1.5 + Math.random() * 6.5).addScaledVector(d, -2.5); V.setXYZ(i, v.x, v.y, v.z); T.setXYZW(i, this.time + Math.random() * 0.15, 0.7 + Math.random() * 1.3, 0.8 + Math.random() * 1.9, Math.random() * 0.6); C.setXYZ(i, c.r, c.g, c.b) }
    for (const x of [P, V, T, C]) x.needsUpdate = true
  }
  private resize() {
    this.w = this.host.clientWidth || 1; this.h = this.host.clientHeight || 1; this.renderer.setPixelRatio(this.ratio); this.renderer.setSize(this.w, this.h); this.composer.setPixelRatio(this.ratio); this.composer.setSize(this.w, this.h); this.bloom.setSize(this.w * this.ratio * 0.5, this.h * this.ratio * 0.5)
    this.camera.aspect = this.w / this.h; this.camera.updateProjectionMatrix(); this.uni.uPx.value = (2 * Math.tan((this.camera.fov * Math.PI) / 360)) / this.h
  }
  private tick = (now: number) => {
    this.raf = requestAnimationFrame(this.tick)
    const raw = (now - this.last) / 1000, dt = Math.min(0.05, raw); this.last = now; if (document.hidden) return
    this.time += dt; this.frame++; const N = this.nodes.length, t = this.time
    // 掉帧就降一点分辨率，保住流畅
    this.slow = this.slow * 0.97 + (raw > 0.024 && raw < 0.2 ? 0.03 : 0); if (this.slow > 0.75 && this.ratio > 1 && this.frame > 120) { this.ratio = Math.max(1, this.ratio - 0.35); this.slow = 0; this.resize() }
    if (this.mixT < 1) { this.mixT = Math.min(1, this.mixT + dt / (this.calm ? 0.01 : 2.1)); this.mix = this.mixFrom + (this.mixTo - this.mixFrom) * ease(this.mixT) }
    const k = 1 - Math.exp(-dt * 3.2), kf = 1 - Math.exp(-dt * 6)
    for (let i = 0; i < N; i++) {
      const n = this.nodes[i], o = i * 4, q = (N + i) * 4, m = this.mix, sw = this.calm ? 0 : 0.45
      const lag = m > 0 && m < 1 ? THREE.MathUtils.clamp(m * 1.5 - (n.depth / 18) * 0.5, 0, 1) : m   // 变形时从根部开始
      for (let a = 0; a < 3; a++) { const v = n.brain[a] + (n.tree[a] - n.brain[a]) * lag + Math.sin(t * (0.32 + a * 0.07) + i * 1.7 + a * 2.1) * sw; this.pos[i * 3 + a] = v; this.D[o + a] = v }
      const gg = this.growGoal[i]; this.grow[i] += Math.sign(gg - this.grow[i]) * Math.min(Math.abs(gg - this.grow[i]), dt * (gg ? 0.75 : 1.8)); this.D[o + 3] = this.grow[i]
      this.lit[i] += (this.litGoal[i] - this.lit[i]) * k; this.hl[i] += ((i === this.hover ? Math.max(1.5, this.hlGoal[i]) : this.hlGoal[i]) - this.hl[i]) * kf
      this.D[q] = this.lit[i]; this.D[q + 1] = this.hl[i]
    }
    this.tex.needsUpdate = true
    const S4 = this.eState.array as Float32Array, H = this.eHl.array as Float32Array
    this.edges.forEach((e, j) => {
      this.syn[j] += (this.synGoal[j] - this.syn[j]) * k * 0.6; S4[j * 4] = this.syn[j]
      const inPath = this.path && this.path.has(e.from) && this.path.has(e.to), touch = e.from === this.sel || e.to === this.sel || e.from === this.hover || e.to === this.hover
      H[j * 2] = this.path ? (inPath ? 1.7 : 0) : touch ? 2 : Math.min(this.hl[e.from], this.hl[e.to], 1)
    })
    this.eHl.needsUpdate = true
    for (let j = this.pulses.length - 1; j >= 0; j--) { const p = this.pulses[j]; if (t < p.at) continue; this.pulses.splice(j, 1); this.burst(p.edge, p.grow ? 90 : Math.round(6 + p.strength * 16)); this.fireAt(this.edges[p.edge].to, p.grow ? 1.1 : p.strength, p.hop) }
    this.eState.needsUpdate = true
    // 自发放电
    if (t > this.nextIdle && !this.quiet) {
      this.nextIdle = t + 0.7 + Math.random() * 1.7; const j = Math.floor(Math.random() * N)
      if (this.lit[j] > 0.25) this.fireAt(j, 0.3 + this.lit[j] * 0.45, 2); else if (this.edges.length) { const e = Math.floor(Math.random() * this.edges.length); if (this.grow[this.edges[e].to] > 0.9 && H[e * 2] > 0.2) this.launch(e, 0.22, 9) }
    }
    if (this.pathWave > 0) { const step = Math.floor(this.pathWave / 0.13), nx = Math.floor((this.pathWave + dt) / 0.13); if (nx !== step && this.pathOrder[step] !== undefined) { const i = this.pathOrder[step]; this.fireAt(i, 0.9, 9); this.nodes[i].prereqs.forEach(p => { const e = this.edgeAt.get(p + '>' + this.nodes[i].id)!; if (this.path?.has(this.index.get(p)!)) { S4[e * 4 + 1] = t - 0.1; S4[e * 4 + 2] = 0.8; S4[e * 4 + 3] = 0.6 } }) } this.pathWave += dt; if (step > this.pathOrder.length) this.pathWave = 0 }
    this.activity *= Math.exp(-dt * 2.4)
    // 镜头
    if (this.fly) { const f = this.fly; f.t = Math.min(1, f.t + dt / f.d); const x = ease(f.t); this.camera.position.lerpVectors(f.p0, f.p1, x); this.controls.target.lerpVectors(f.q0, f.q1, x); if (f.t >= 1) { this.fly = null; this.touchAt = now } }
    this.controls.autoRotate = !this.calm && !this.fly && now - this.touchAt > 5000 && this.hover < 0
    this.controls.autoRotateSpeed = this.sel >= 0 ? 0.35 : 0.42
    this.controls.update(dt)
    const I = this.inset; I.cr += (I.r - I.cr) * kf; I.cb += (I.b - I.cb) * kf
    if (Math.abs(I.cr) > 1 || I.cb > 1) this.camera.setViewOffset(this.w, this.h, I.cr / 2, I.cb / 2, this.w, this.h); else this.camera.clearViewOffset()
    const u = this.uni; u.uTime.value = t; u.uTree.value = this.mix; u.uFocus.value = this.camera.position.distanceTo(this.controls.target)
    const zoomIn = THREE.MathUtils.smoothstep(u.uFocus.value, 55, 150)
    let g = 0; for (let i = 0; i < N; i++) g += this.grow[i]; this.shellU.uShell.value = (1 - this.mix) * (0.25 + 0.75 * zoomIn) * THREE.MathUtils.smoothstep(g / N, 0.15, 0.95) * (this.path || this.lobeFocus ? 0.5 : 1)
    // 点亮得越多，远看越要收光，否则整个脑子会糊成一片白
    let lit = 0; for (let i = 0; i < N; i++) lit += this.lit[i]; this.litAvg += (lit / N - this.litAvg) * 0.08
    const dim = this.litAvg * (0.35 + 0.65 * zoomIn); this.bloom.strength = 0.42 * (1 - 0.62 * dim); this.finish.uniforms.uExp.value = 1.25 * (1 - 0.32 * dim)
    this.composer.render(dt)
    this.updateLabels()
  }
}

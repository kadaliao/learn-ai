// 生成各脑区插图：node scripts/art.mjs [region...]。统一画风：卡哈尔神经元墨线图 + 尼氏染色紫。
import { spawn } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
const STYLE = `Style: an original scientific plate in the spirit of late-19th-century neuroanatomy ink drawings by Santiago Ramón y Cajal: hand-inked fine branching dendrites and axons, stippling, confident dry-pen linework, cresyl-violet and deep indigo ink on pure flat very pale lilac paper (#eeecf6), with ONE sparse accent of luminous fluorescent stain. Asymmetric composition with generous empty paper on the left third. Wry, poetic, precise. One single continuous image, no panels, no frame or border, no text, no letters, no numbers, no labels, no watermark, no signature. No glowing sci-fi cliché, no circuit boards, no robots with blue eyes.`
const P = {
  history: ['cyan-blue', 'A magnificent old tree seen in cross-section with roots; its growth rings are made of neuron fibres; small period objects nest in the branches: a mechanical chess automaton cabinet, punched cards, a teletype, a Go board with black and white stones. Two rings are pinched thin and dark, as if by harsh winters.'],
  math: ['cyan-blue', 'A single large neuron whose dendrites turn into geometric constructions: compass arcs, a warped grid being sheared, a bell curve formed by stippled dots, a gradient-descent contour valley with a tiny ball rolling along a dendrite.'],
  symbolic: ['cyan-blue', 'A branching game tree growing out of a neuron, its leaves are chess pieces; one path from soma to a leaf is highlighted; other branches are neatly snipped by tiny scissors held by a small ant.'],
  classic: ['spring green', 'A botanist specimen sheet: a small forest of decision trees, each forking cleanly, beside scattered seed-like dots separated by one taut elegant thread; clusters of seeds gather around three pebbles.'],
  neural: ['spring green', 'Layered cortical column drawn as three rows of neurons richly interconnected, signal descending through layers and a faint counter-current flowing back upward as delicate dashed arrows-like fibres; one synapse magnified under a brass magnifying lens.'],
  rl: ['spring green', 'A mouse in a maze whose walls are made of axons, sniffing toward a small glowing seed; the path it already took is thickened with ink as if worn by repetition; a few dead ends fade.'],
  vision: ['warm orange', 'A large human eye in cross-section, whose optic nerve unravels into a bouquet of neurons; on the retina a bird is progressively decomposed into edges, then textures, then parts.'],
  generative: ['warm orange', 'A flock of ink specks, random noise at left, gradually condensing to the right into a perfectly drawn leaping fox made of fine fibres, the tail still dissolving into dots.'],
  multimodal: ['warm orange', 'One neuron with five very different dendrites: one ends in an ear, one in an eye, one in a hand, one in a feather quill, one in a vibrating string; all meet in one soma.'],
  sequence: ['crimson pink', 'A string of beads threaded on a long axon, seen in perspective; from one bead, fine luminous arcs of differing thickness leap over to several other beads, like attention.'],
  pretrain: ['crimson pink', 'A whale-like creature built from neurons swimming through a sea of tiny book pages and paper scraps, filtering them like plankton through baleen made of dendrites.'],
  llm: ['crimson pink', 'A cathedral-like towering coral reef built from stacked neuron layers, with only a few chambers lit; tiny divers with lanterns inspect it for scale.'],
  alignment: ['golden yellow', 'A wild vine of neurons being gently trained along a trellis by two careful human hands tying soft thread; one tendril slyly loops around to imitate a flower.'],
  reasoning: ['golden yellow', 'A long staircase made of axon segments climbs through mist, a small figure with a lantern pauses at a fork and looks back to check earlier steps; several alternate stairways end abruptly.'],
  agents: ['golden yellow', 'An octopus whose body is a neuron, each arm calmly handling a different tool: a wrench, a key, a map, a pen, a telescope, a small bell; one arm writes notes in a notebook.'],
  systems: ['violet', 'An old stone watermill landscape: a wide row of many identical small wooden waterwheels turning side by side, each hub a tiny neuron, all fed by channels made of nerve fibres; upstream, the whole river must squeeze through one narrow sluice gate.'],
  safety: ['violet', 'A glass bell jar on a stand containing an intricate glowing neuron; a naturalist hand holds a fine scalpel and a lens, tracing one circuit; a tiny crack in the glass is stitched with thread.'],
  frontier: ['violet', 'A seedling neuron sprouting at the edge of a cliff toward a night sky; its new branches reach a robotic hand, a folded protein ribbon, a small spinning planet with weather swirls; several branches are only dotted outlines, not yet grown.'],
}
const run = id => new Promise(res => {
  const [dye, subject] = P[id], f = `art/prompts/${id}.txt`
  fs.writeFileSync(f, `${subject}\n\nThe single accent stain colour is ${dye}.\n${STYLE}`)
  const p = spawn('python3', [os.homedir() + '/.claude/skills/image-gen/scripts/gen_image.py', '--prompt-file', f, '--out', `art/raw/${id}.png`, '--model', 'gpt-image-2.6-sunburst', '--size', '1536x1024', '--quality', 'high'], { stdio: ['ignore', 'pipe', 'pipe'] })
  let o = ''; p.stdout.on('data', d => (o += d)); p.stderr.on('data', d => (o += d))
  p.on('close', c => { console.log(id, c === 0 ? 'ok' : 'FAILED ' + o.slice(-300)); res() })
})
const ids = process.argv.slice(2).length ? process.argv.slice(2) : Object.keys(P).filter(k => !fs.existsSync(`art/raw/${k}.png`))
const q = [...ids]
await Promise.all([0, 1, 2, 3].map(async () => { while (q.length) await run(q.shift()) }))

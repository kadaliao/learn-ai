// KV 缓存：两种生成方式的计算格子赛跑 + 显存估算。
import { useRef, useState } from 'react'
import { C, LabFrame, Slider, reducedMotion, useCanvas, useLoop } from './kit'
import './kv-cache-meter.css'

const TOK = ['猫', '坐在', '键盘', '上', '，', '假装', '自己', '会', '写', '代码', '，', '还', '挺像']
const P = 3, N = TOK.length, RATE = 42
const tri = (n: number) => n * (n + 1) / 2
/** 已完成 done 个格子时，这条赛道处在哪一步。每步产出一个新词。 */
function lane(done: number, cache: boolean) {
  let left = done, len = P, kv = 0
  while (len < N) { const first = len === P, cost = cache && !first ? len : tri(len); if (left < cost) return { len, inStep: left, from: cache && !first ? tri(len - 1) : 0, kv: kv + (cache && !first ? 1 : len), end: false }; left -= cost; kv += cache && !first ? 1 : len; len++ }
  return { len: N, inStep: 0, from: 0, kv, end: true }
}
const total = (cache: boolean) => { let s = 0; for (let l = P; l < N; l++) s += cache && l > P ? l : tri(l); return s }
const FULL = total(false), CACHED = total(true)
const MODELS = [
  { name: 'GPT-2', L: 12, kv: 12, d: 64, par: .124 }, { name: 'Llama 3 8B', L: 32, kv: 8, d: 128, par: 8.03 }, { name: 'Llama 3 70B', L: 80, kv: 8, d: 128, par: 70.6 },
]
const HEADS = [1, 2, 4, 8, 12, 16, 32, 64], CARDS = [24, 80, 640]
const gb = (v: number) => v < .1 ? (v * 1024).toFixed(0) + ' MB' : v < 100 ? v.toFixed(1) + ' GB' : Math.round(v) + ' GB'

export default function KvCacheMeter() {
  const clock = useRef(150), [shown, setShown] = useState(150), [run, setRun] = useState(false)
  const [m, setM] = useState(1), [L, setL] = useState(32), [kvh, setKvh] = useState(3), [ctx, setCtx] = useState(13), [users, setUsers] = useState(4), [int8, setInt8] = useState(false)
  const A = lane(shown, false), B = lane(Math.min(shown, CACHED), true)
  const { ref } = useCanvas(w => Math.round((w - 16) / 2), (c, w) => {
    const S = (w - 16) / 2, s = S / (N - 1);
    [A, B].forEach((st, k) => {
      const ox = k * (S + 16)
      for (let r = 0; r < N - 1; r++) for (let q = 0; q <= r; q++) {
        const id = tri(r) + q, x = ox + q * s, y = r * s, inPlay = r < st.len
        const now = inPlay && !st.end && id >= st.from && id < st.from + st.inStep, kept = k === 1 && (st.end || (st.len > P && r < st.len - 1))
        c.globalAlpha = 1; c.fillStyle = now ? (k ? C.green : C.orange) : kept ? '#245f58' : inPlay ? '#33285f' : C.field
        c.beginPath(); c.roundRect(x + 1, y + 1, s - 2, s - 2, [1, s * .3, 1, s * .3]); c.fill()
      }
    })
  }, [shown])
  const go = (v: number) => { clock.current = v; setShown(Math.floor(v)) }
  useLoop(dt => { const v = clock.current + dt * RATE; if (v >= FULL) { go(FULL); setRun(false) } else go(v) }, run, ref)

  const model = MODELS[m], heads = HEADS[kvh], T = 2 ** ctx, one = 2 * L * heads * model.d * T * (int8 ? 1 : 2) / 2 ** 30, kv = one * users, weight = model.par * 1e9 * 2 / 2 ** 30 * L / model.L
  const need = kv + weight, card = CARDS.find(g => g >= need) ?? CARDS[2], per = 2 * L * heads * model.d * (int8 ? 1 : 2) / 1024
  const fit = Math.floor((card - weight) / one)
  const race = A.end ? `没有缓存的一共算了 ${FULL} 格，有缓存的只算了 ${CACHED} 格，差 ${(FULL / CACHED).toFixed(1)} 倍。这句话才 ${N} 个词；写到一千词，差距会拉到几百倍。`
    : B.end ? `右边已经写完歇着了。左边还在第 ${A.len + 1} 个词上，把前面 ${A.len} 个词的注意力从头再算一遍。`
      : shown === 0 ? '两边从同一句开头出发，每秒能算的格子一样多。'
        : `左边每写一个词，都要把整个三角形重算一遍；右边把旧的 K、V 存着，只补最下面一行。`
  const lanes = [[A, '每次重算', C.orange], [B, '用 KV 缓存', C.green]] as const
  return <LabFrame title="KV 缓存计算器" hint="每个小格是一次“这个词看那个词”的注意力计算。两边算力相同，同时开写。">
    <div className="kv-lanes">{lanes.map(([s, name, col]) => <p key={name} className="kv-lane" style={{ '--kv': col } as React.CSSProperties}><b>{name}</b><i>{TOK.slice(0, P).join('')}</i>{TOK.slice(P, s.len).join('')}{!s.end && <i>▍</i>}</p>)}</div>
    <canvas ref={ref} style={{ touchAction: 'pan-y' }} role="img" aria-label="两种方式的注意力计算格子" />
    <p className="kv-say">{race}</p>
    <div className="lab-controls" style={{ marginTop: 0 }}>
      <button className="lab-btn primary" onClick={() => { if (reducedMotion()) return go(shown >= FULL ? 0 : Math.min(FULL, shown + 40)); if (shown >= FULL) go(0); setRun(!run) }}>{run ? '暂停' : shown >= FULL ? '重跑一遍' : '开跑'}</button>
      <Slider label="拖动时间" value={shown} min={0} max={FULL} onChange={v => { setRun(false); go(v) }} format={v => `${v} 格`} />
    </div>
    <div className="lab-readout"><span>K/V 向量计算<b>{A.kv} 对 {B.kv}</b></span><span>注意力格子<b>{Math.min(shown, FULL)} 对 {Math.min(shown, CACHED)}</b></span></div>

    <h4 className="kv-sub">省下的计算，要用显存来还</h4>
    <div className="lab-controls" style={{ marginTop: 0 }}>{MODELS.map((x, i) => <button key={x.name} className="lab-btn" aria-pressed={m === i} onClick={() => { setM(i); setL(x.L); setKvh(HEADS.indexOf(x.kv)) }}>{x.name}</button>)}
      <button className="lab-btn" aria-pressed={int8} onClick={() => setInt8(!int8)}>缓存压到 INT8</button></div>
    <div className="lab-controls">
      <Slider label="层数" value={L} min={2} max={128} onChange={setL} />
      <Slider label="KV 头数" value={kvh} min={0} max={HEADS.length - 1} onChange={setKvh} format={v => String(HEADS[v])} />
      <Slider label="上下文长度" value={ctx} min={9} max={20} onChange={setCtx} format={v => v < 10 ? '512' : v < 20 ? `${2 ** (v - 10)}K` : '1M'} />
      <Slider label="同时聊天的人" value={users} min={1} max={64} onChange={setUsers} />
    </div>
    <div className="kv-bar" role="img" aria-label={`权重 ${gb(weight)}，KV 缓存 ${gb(kv)}，显存 ${card} GB`}><span style={{ width: `${Math.min(100, weight / card * 100)}%`, background: C.violet }} /><span style={{ width: `${Math.max(.5, Math.min(100, kv / card * 100))}%`, background: need > card ? C.pink : C.green }} /></div>
    <p className="kv-key"><span><i style={{ background: C.violet }} />权重（FP16）{gb(weight)}</span><span><i style={{ background: need > card ? C.pink : C.green }} />KV 缓存 {gb(kv)}</span><span>整条是 {card} GB 显存{card === 640 ? '（8 张 80 GB 卡）' : ''}</span></p>
    <p className="kv-say">{need > card ? `装不下。光缓存就要 ${gb(kv)}，八张卡也只够 ${Math.max(0, fit)} 个人同时聊。减少 KV 头数或缩短上下文试试。`
      : kv > weight ? `缓存比模型本身还大，是权重的 ${(kv / weight).toFixed(1)} 倍。长上下文贵，贵的往往是这一块。`
        : `每个人的每个词要占 ${per < 1024 ? per.toFixed(0) + ' KB' : (per / 1024).toFixed(1) + ' MB'}。这张卡还能再坐 ${Math.max(0, fit - users)} 个人${heads > 8 && m ? '；把 KV 头数降下来（多个查询头共用一组 K、V），能坐得更多' : ''}。`}</p>
    <p className="lab-hint" style={{ margin: 0 }}>缓存大小 = 2（K 和 V）× {L} 层 × {heads} 头 × {model.d} 维 × {T.toLocaleString()} 词 × {users} 人 × {int8 ? 1 : 2} 字节</p>
  </LabFrame>
}

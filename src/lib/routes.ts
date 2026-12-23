// 预设学习路线：终点 + 为什么走这条路。途经由依赖图自动算出。
export const ROUTES = [
  { id: 'mlp', name: '第一次训练神经网络', note: '从向量与导数起步，走到能解开异或的小网络' },
  { id: 'transformer', name: '读懂 Transformer', note: '从循环网络的瓶颈走到注意力' },
  { id: 'chatgpt-moment', name: 'ChatGPT 从哪里来', note: '七十年的故事线，适合先看全貌' },
  { id: 'reasoning-models', name: '会思考的模型', note: 'o1 与 R1 背后的强化学习' },
  { id: 'coding-agents', name: '做出能干活的智能体', note: '提示、工具、循环、上下文' },
  { id: 'text-to-image', name: '从噪声到画面', note: '扩散模型与文生图' },
  { id: 'speculative-decoding', name: '让大模型跑得快', note: 'GPU、KV 缓存与投机解码' },
  { id: 'mechanistic-interpretability', name: '打开黑箱', note: '看模型内部的电路与特征' },
  { id: 'vla', name: '给大模型一双手', note: '从模仿学习到人形机器人' },
  { id: 'protein-folding', name: '折叠蛋白质', note: 'AlphaFold 如何拿下诺贝尔奖' },
]
/** 时间轴字幕：[起始年, 一句话] */
export const ERAS: [number, string][] = [
  [1600, '根，在计算机出现之前很久就扎下了'],
  [1936, '有人开始问：机器能思考吗'],
  [1956, '这个领域有了名字，也有了过分的乐观'],
  [1974, '两次寒冬。枝条枯了，根还在长'],
  [1986, '误差开始倒着流，联结主义回来了'],
  [2012, '数据、算力、网络，在同一年相遇'],
  [2017, '注意力，然后是规模'],
  [2022, '大模型走进每个人的对话框'],
  [2024, '它学会了停下来想，也学会了动手'],
  [2026, '虚线部分还没长出来。也许由你来长'],
]

---
tagline: '不再从左写到右，而是像冲洗照片，让整段文字一起从模糊里浮出来'
takeaways:
  - '掩码扩散语言模型从一串 [MASK] 出发，每轮同时预测所有空位，留下最有把握的，其余继续。'
  - '速度来自“轮数远少于 token 数”，代价是每一轮都要处理整块文字。'
  - '同一轮里填的词互相看不见，容易拼出各自合理、合起来不通的句子，所以需要多轮和改写。'
  - '截至 2026 年 12 月，它在低并发、重速度的场景有优势，综合质量仍普遍低于同级自回归模型。'
papers:
  - title: Structured Denoising Diffusion Models in Discrete State-Spaces
    authors: Jacob Austin et al.
    year: 2021
    url: https://arxiv.org/abs/2107.03006
    note: D3PM，把扩散推广到离散符号
  - title: Large Language Diffusion Models
    authors: Shen Nie et al.
    year: 2025
    url: https://arxiv.org/abs/2502.09992
    note: LLaDA，从零训练的 8B 掩码扩散语言模型
  - title: 'Mercury: Ultra-Fast Language Models Based on Diffusion'
    authors: Inception Labs
    year: 2025
    url: https://arxiv.org/abs/2506.17298
    note: 商用扩散语言模型，在 H100 上每秒上千 token
  - title: 'LLaDA2.1: Speeding Up Text Diffusion via Token Editing'
    authors: Ant Group
    year: 2026
    url: https://arxiv.org/abs/2602.08676
    note: 允许修改已经写下的 token
  - title: How To Build A Modern Diffusion Language Model
    authors: Volodymyr Kuleshov, Marianne Arriola, Yair Schiff, Gilad Turok, Guanghan Wang
    year: 2026
    url: https://arxiv.org/abs/2610.33391
    note: 2026 年的综述式教程，适合系统入门
---
看人写作，很少有人真的从第一个字顺着写到最后一个字。先列几个关键词，补上中间，回头改开头，删掉一句，再挪一段。

GPT 这类模型做不到。它写下第三个词时，不知道第三十个词会是什么；写错了也不能擦，只能接着往下圆。

图像生成早就换了思路。[[diffusion|扩散模型]] 从一团噪声开始，整张图一起变清晰。文字能不能也这样写？

## 给文字加噪声

图像的噪声很好定义，给像素加一点随机数就行。文字是离散的符号，“猫”加 0.3 是什么？

2021 年的 D3PM 给出一种答案：把“加噪”定义为**随机替换 token**。最好用的一种替换是换成特殊符号 `[MASK]`。

- 干净文本：`今天 天气 很 好`
- 噪声水平 $t=0.5$：`今天 [M] 很 [M]`
- 噪声水平 $t=1$：`[M] [M] [M] [M]`

训练就是完形填空：随机选一个遮挡比例 $t$，遮住这么多 token，让模型猜回来。看着眼熟吧，[[bert|BERT]] 就这样训练，只是它固定遮 15%。把比例从 0 到 1 全都练一遍，填空机就变成了生成器。损失函数是：

$$
\mathcal{L} = -\,\mathbb{E}_{t\sim U(0,1)}\left[\frac{1}{t}\sum_{i\in \text{被遮住}} \log p_\theta(x_i \mid x_t)\right]
$$

$x_t$ 是遮挡后的文本，$x_i$ 是第 $i$ 个位置的原词。前面的 $1/t$ 抵消“遮得多，累加的项就多”的影响。可以证明，它给出了负对数似然的一个上界，所以这是正经的概率模型。

## 生成：每轮只留下有把握的

```flow
全是 [MASK] | 先定好长度 -> 预测 | 所有空位同时猜 -> 挑选 | 留下把握最大的一批 -> 重复 | 剩下的空位再猜 -> 成文 | 没有空位为止
```

模型用的是没有因果遮挡的 [[transformer|Transformer]]，每个位置能同时看到左边和右边。它先写最确定的部分，比如固定搭配和标点，再借这些已经落定的词去猜难的。

```python
def generate(model, length, steps, MASK="[M]"):
    x = [MASK] * length
    for s in range(steps):
        blanks = [i for i, t in enumerate(x) if t == MASK]
        if not blanks:
            break
        guess = model(x)                     # 每个位置给出 (token, 置信度)
        blanks.sort(key=lambda i: -guess[i][1])
        n = -(-len(blanks) // (steps - s))   # 向上取整，均匀分到剩余轮次
        for i in blanks[:n]:
            x[i] = guess[i][0]
    return x
```

:::example 快在哪里
要写 256 个 token。
- 自回归：每个 token 一次前向，假设 10 毫秒，共 $256\times10=2560$ 毫秒。
- 扩散：一次前向要处理整块，慢一些，假设 30 毫秒，但只需 16 轮，共 $16\times30=480$ 毫秒。

快了约 5.3 倍。加速比等于 $\dfrac{256\times10}{16\times30}$，关键在轮数能压到多低。
:::

为什么自回归会慢？它每次只算一个 token，GPU 的算力大半闲着，时间都花在从显存里读权重上，见 [[kv-cache]]。扩散一次算几百个，正好把闲着的算力用起来。

## 同时落笔的麻烦

既然能同时猜，一轮全猜完不是更快？问题在于，同一轮里的空位互相看不见。

假设有两个空位，正确的说法有两种，概率各半：“机器 学习”或“深度 网络”。模型对第一个空位说“机器”“深度”各 50%，对第二个空位说“学习”“网络”各 50%，都没错。可是各抽各的，就有一半机会抽出“机器 网络”或“深度 学习”。

:::intuition 两个人合写一副对联
上联和下联分给两个人，彼此不许商量。每个人写得都不错，拼在一起却对不上。商量的次数越多，对联越工整，也越慢。扩散语言模型的轮数，就是允许商量的次数。
:::

2017 年前后的**非自回归翻译**（NAT）就栽在这里，译文常常重复或缺词。今天的模型用几招缓解：多走几轮；每轮只落定有把握的；允许反悔。蚂蚁集团 2026 年 2 月的 LLaDA2.1 让模型不仅能填空，还能改掉已经写下的 token，100B 版本在 HumanEval+ 上报告了每秒 892 个 token。

## 从研究到产品

- **LLaDA**（2025 年 2 月）：人民大学与蚂蚁集团从零训练的 8B 模型，成绩和同尺寸的 Llama 3 相近，说明这条路能规模化。
- **Mercury**（2025 年）：Inception Labs 的代码模型，第三方 Artificial Analysis 在 H100 上测得每秒 1109 个 token。
- **Gemini Diffusion**（2025 年 5 月）：谷歌的实验演示，让更多人第一次看到整段代码“啪”地一下出现。
- **DiffusionGemma**（2026 年 6 月）：谷歌开放权重的 26B MoE，每次并行处理 256 个 token 的画布，官方称单张 H100 每秒超过 1000 token。
- **Mercury 3**（2026 年 10 月）：上下文做到一百万，自报每秒 1068 个 token。

:::frontier 截至 2026 年 12 月，胜负如何
速度优势是真的，质量差距也是真的。谷歌在 DiffusionGemma 的模型卡里直接列了对比：MMLU-Pro 为 77.6%，同底座的自回归 Gemma 4 是 82.6%；AIME 2026（不用工具）是 69.1% 对 88.3%。官方建议追求最高质量时仍用标准版。

谷歌还提醒了一件容易忽略的事：这种提速主要出现在本地或低并发场景。云端把几百个用户拼成一批时，自回归模型本来就能吃满算力，扩散的并行优势缩小，成本甚至更高。
:::

## 长文怎么办：分块

纯扩散要事先定好长度，也没法直接用 KV 缓存，因为每一轮前面的内容都可能变。折中的方案是**块扩散**（block diffusion）：块与块之间从左到右，块内部用扩散一起写。写完的块不再改，可以缓存。

块长为 1，就是普通的自回归；块长等于全文，就是纯扩散。DiffusionGemma 的 256 token 画布就落在中间。

| | 自回归 | 扩散 |
|---|---|---|
| 单个用户的速度 | 受内存带宽限制 | 快 |
| 大批量服务 | 成熟高效 | 优势缩小 |
| 中间填空、局部改写 | 需要特别训练 | 天然支持 |
| 边写边看（流式） | 逐字出现 | 一块一块出现 |
| 推理链与强化学习 | 工具齐全 | 正在补课 |

:::pitfall “扩散模型能回头改，所以推理一定更强”
结构上允许修改，不代表它学会了发现错误。很多掩码扩散模型的 token 一旦落定就不再动。自回归模型在 [[chain-of-thought|思维链]] 里写一句“等等，刚才算错了”，也是一种修改。目前的公开成绩里，数学推理恰好是扩散模型落后较多的地方。
:::

它最先站稳的位置，很可能是那些等不起的地方：代码补全、语音对话、智能体里的大量小步骤。另一条路是给自回归装上“并行猜测”，猜错再退回，那就是 [[speculative-decoding]]。2026 年的一些草稿模型已经用扩散式的并行来起草，两条路正在靠近。

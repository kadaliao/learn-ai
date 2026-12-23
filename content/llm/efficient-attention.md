---
tagline: '把“每个词都看所有词”改成聪明地偷懒，百万字的上下文才装得下'
takeaways:
  - '标准注意力有两笔账：计算随长度平方增长，KV 缓存随长度线性增长。长上下文推理里，后一笔常常先撑爆。'
  - 'MQA/GQA 让多个查询头共用键和值；MLA 把键和值压成一个小的潜向量再缓存。'
  - '滑动窗口只看附近，稀疏注意力先用便宜的索引器挑重点，线性注意力把历史压进固定大小的状态。'
  - '截至 2026 年 12 月，主流做法是混合：少数层看全局，多数层看局部或用线性注意力。'
papers:
  - title: 'GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints'
    authors: Joshua Ainslie et al.
    year: 2023
    url: https://arxiv.org/abs/2305.13245
    note: 分组共享键值，Llama 等模型的标配
  - title: 'DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model'
    authors: DeepSeek-AI
    year: 2024
    url: https://arxiv.org/abs/2405.04434
    note: 提出多头潜注意力 MLA
  - title: 'Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention'
    authors: Jingyang Yuan et al.
    year: 2025
    url: https://arxiv.org/abs/2502.11089
    note: 从预训练就开始用的稀疏注意力
  - title: 'Kimi Linear: An Expressive, Efficient Attention Architecture'
    authors: Kimi Team
    year: 2025
    url: https://arxiv.org/abs/2510.26692
    note: Kimi Delta Attention 与全注意力三比一混合
  - title: 'DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence'
    authors: DeepSeek-AI
    year: 2026
    url: https://arxiv.org/abs/2606.19348
    note: CSA 与 HCA 混合注意力，百万上下文只需前代约十分之一的 KV 缓存
---
做一道乘法。Llama 3.1 70B 每读一个 token，要在显存里记下 320 KiB 的笔记。读完一百万个 token，笔记有 320 GiB，四张 80 GB 的 H100 加起来都装不下，而这只是一个用户的一次对话。

2026 年 9 月发布的 DeepSeek-V4.1-Flash，每个 token 的全局笔记约 890 字节。同样一百万个 token，不到 1 GiB。

中间差了三百多倍。这一篇讲的就是，这三百多倍是怎么一点一点省出来的。

## 两笔不同的账

[[transformer|标准自注意力]]让每个 token 和前面所有 token 比一遍。长度为 $n$ 时：

- **计算账**：要算约 $n^2/2$ 对分数。长度翻倍，计算变四倍。
- **存储账**：为了不重复计算，每个旧 token 的键和值都要留在 [[kv-cache|KV 缓存]]里。大小是

$$
M = 2 \cdot L \cdot h_{kv} \cdot d_h \cdot n \cdot b
$$

$L$ 是层数，$h_{kv}$ 是键值头的数量，$d_h$ 是每个头的维度，$b$ 是每个数的字节数，开头的 2 表示键和值各一份。

生成每个新 token 时，整份缓存都要从显存读一遍。所以缓存大，既装不下又读不动。下面的办法，几乎每一种都在减小公式里的某一项。

## 第一招：少记几份笔记

原始的多头注意力里，每个查询头都配一套自己的键和值。真的需要这么多套吗？

2019 年 Noam Shazeer 提出**多查询注意力**（Multi-Query Attention, MQA）：查询头照旧很多，键和值全体共用一套。缓存骤降，质量略有损失。2023 年的**分组查询注意力**（Grouped-Query Attention, GQA）取了中间值，几个查询头一组，每组共用一套。

:::example 省多少，自己算
Llama 3.1 70B 有 80 层、64 个查询头、8 个键值头，每头 128 维，用 BF16 存（2 字节）。
每个 token：$2\times80\times8\times128\times2=327{,}680$ 字节，正好 320 KiB。
假如它用原始的多头注意力，键值头就是 64 个，每个 token 要 2.5 MiB，是现在的 8 倍。
:::

DeepSeek-V2 换了个方向，叫**多头潜注意力**（Multi-head Latent Attention, MLA）。它不减少头数，而是把键和值一起压成一个 512 维的潜向量来存，要用时再展开。加上 64 维的位置信息，DeepSeek-V3 每层每 token 只存 576 个数。同样的模型用原始多头注意力要存 32768 个，差约 57 倍。

:::intuition 笔记、课本和压缩包
多头注意力让每个同学各抄一份笔记。GQA 让一个小组合用一份。MLA 还是人手一份，只是存成压缩包，看的时候再解压。解压要花点计算，换来的是抽屉空了。
:::

## 第二招：只看附近

**滑动窗口注意力**（sliding window attention）规定每个 token 只看最近的 $w$ 个。计算从 $n^2$ 变成 $nw$，缓存也封顶在 $w$。

看得远要靠叠层。第一层看到前面 $w$ 个，第二层透过它们又能看到再往前的 $w$ 个，信息像接力一样传过来。但接力会丢东西。一个只出现过一次的门牌号，隔了十万个 token 之后很难原样传到。所以窗口层通常只当配角，和能看全局的层交替使用。

## 第三招：先翻目录，再读正文

人查资料时不会把整本书重读一遍，会先扫目录，挑几页细看。**稀疏注意力**（sparse attention）做的就是这件事。

DeepSeek 在 2025 年初的 NSA 里证明，稀疏可以从预训练第一天就用上，而且要按块来选，因为 GPU 喜欢连续的内存。同年的 DeepSeek-V3.2 用上了 DSA（DeepSeek Sparse Attention）：先用一个很轻的索引器给所有旧 token 打分，再选出分数最高的一小批，只对它们做完整的注意力。

```flow
查询 token | 我要找什么 -> 轻量索引器 | 低维、低精度快速打分 -> Top-k | 只留最相关的一批 -> 完整注意力 | 在这一批里细看 -> 输出 | 与局部窗口合并
```

DSA 的索引器仍然要扫过所有历史，计算量还是平方级，只是每次比较便宜很多。它也没有减小缓存，因为谁都可能被选中。

:::frontier DeepSeek-V4：先压缩，再挑选
2026 年 4 月的 DeepSeek-V4 把两件事叠在一起。据其技术报告：
- **CSA**（压缩稀疏注意力）把每 4 个 token 的键值压成 1 条，再从中挑 1024 条来看（V4-Pro 的设置）。
- **HCA**（重度压缩注意力）把每 128 个 token 压成 1 条，不再挑选，全部看一遍。
- 两种层交替出现，每层还带一个 128 token 的滑动窗口，负责看清眼前。

一百万 token 时，V4-Pro 的 KV 缓存约为 V3.2 的 10%，单 token 计算量约为 27%。9 月的 V4.1-Flash 又让多个层共用同一份全局缓存，并用 4 比特存储，得到了开头那个 890 字节。
:::

## 第四招：把历史揉成一团

如果把 softmax 去掉，注意力的计算顺序就能换。原来要先算 $QK^\top$，是个 $n\times n$ 的大表；现在可以先算 $K^\top V$，只有 $d\times d$：

$$
(QK^\top)V = Q(K^\top V)
$$

这就是**线性注意力**（linear attention）的起点。历史不再是越来越长的清单，它被揉进一个固定大小的矩阵。每来一个 token，更新一次矩阵。这么一看，它其实是个循环网络，和 [[state-space-models|Mamba]] 是近亲。

好处很诱人：计算随长度线性增长，状态大小不变。缺点同样来自“揉成一团”：东西塞多了会互相覆盖，要精确找回一段原文就吃力。

改进的办法是学会擦写。Gated DeltaNet 和 Kimi Delta Attention（KDA）会先读出旧内容，再写入差值，还带一个遗忘门，控制旧内容消退的快慢。

## 2026 年的答案：混着用

纯粹的路线都有短处，于是大家开始拼盘。比较几个公开了结构的模型（据各自模型卡）：

| 模型 | 多数层 | 少数层 |
|---|---|---|
| Kimi K3 | 69 层 KDA（线性） | 24 层带门控的 MLA |
| Kimi K3.1 Pro | 69 层 KDA（线性） | 24 层带门控的 DSA |
| Qwen3.8-Max | 四分之三是 Gated DeltaNet | 四分之一是门控注意力 |
| Qwen4-35B-A3B | 四分之三是 Gated DeltaNet | 四分之一是稀疏注意力 |

三比一的比例反复出现。线性层像速写，便宜地记下大意；全局层像照相机，隔几层来一次，保证精确的细节找得回来。

:::pitfall “上下文支持一百万，所以能用好一百万”
高效注意力解决的是装得下、算得起。模型能不能从一百万 token 里找对并用对信息，是另一回事，要看训练和评测，见 [[long-context]]。省缓存的结构如果训练不当，恰好会在最需要精确回忆的地方丢分。
:::

## 怎么判断一个方案好不好

看到新的注意力变体，可以问四个问题。

1. 它减少的是计算，还是缓存？两者的瓶颈不同。
2. 它在训练时就用，还是训练完再裁剪？后者常常掉分更多。
3. 它对硬件友好吗？理论上少算 90%，内存访问东一块西一块，实际可能更慢。[[flash-attention|FlashAttention]] 没有少算一次乘法，照样快了好几倍。
4. 它在“找一根针”和“综合全文”两类测试里分别表现怎样？

缓存每省一半，同一张卡就能多服务一倍的长对话。智能体动辄几十万 token 的历史，这笔账直接写在价格单上，见 [[economics-energy]]。

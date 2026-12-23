---
tagline: '每写一个字，都要回头看前面所有的字。聪明的做法是把看过的记下来'
takeaways:
  - 'KV 缓存保存旧 token 的键和值，让每步只算新 token，代价是占用显存。'
  - '缓存大小为 $2\cdot L\cdot h_{kv}\cdot d_h\cdot n\cdot b$，随上下文长度线性增长。'
  - '推理分两段：prefill 并行处理提示词，吃算力；decode 逐个生成，吃内存带宽。'
  - '连续批处理让请求随到随走，PagedAttention 像操作系统分页那样管理缓存，减少浪费。'
  - '相同前缀的缓存可以复用，把不变的内容放在提示词最前面，既快又便宜。'
papers:
  - title: 'Fast Transformer Decoding: One Write-Head is All You Need'
    authors: Noam Shazeer
    year: 2019
    url: https://arxiv.org/abs/1911.02150
    note: 分析增量解码的内存瓶颈，提出多查询注意力
  - title: Efficient Memory Management for Large Language Model Serving with PagedAttention
    authors: Woosuk Kwon et al.
    year: 2023
    url: https://arxiv.org/abs/2309.06180
    note: vLLM 的论文
  - title: 'DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving'
    authors: Yinmin Zhong et al.
    year: 2024
    url: https://arxiv.org/abs/2401.09670
    note: 把推理两阶段分到不同的机器
  - title: 'Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving'
    authors: Ruoyu Qin et al.
    year: 2024
    url: https://arxiv.org/abs/2407.00079
    note: Kimi 背后以缓存为中心的服务架构
---
你给聊天机器人贴了一篇长文，它停顿一两秒，然后文字开始流出来，速度很稳定。

停顿和流出，背后是两种完全不同的工作状态。停顿的那一刻，显卡里多出了一大块数据，可能比你贴的文章大几万倍。

这块数据叫 **KV 缓存**。推理的速度、价格、能同时服务多少人，很大程度上由它决定。

## 不缓存会怎样

[[transformer|Transformer]] 生成第 1001 个 token 时，它的查询要和前面 1000 个 token 的键做比较，再按权重取它们的值。生成第 1002 个时，又要用到那 1000 个，外加刚写的一个。

因果遮挡保证旧 token 只看它左边的内容，所以它们的键和值算过一次就**永远不变**。那为什么要重算？存起来就好。

- 不缓存：第 $t$ 步要重新处理 $t$ 个 token，写 $n$ 个字总共处理约 $n^2/2$ 个。
- 有缓存：每步只处理 1 个新 token，总共 $n$ 个。

写 1000 个 token，前者要处理约 50 万个，后者 1000 个，差 500 倍。

:::intuition 开会的记录员
没有记录的会议，每次有人发言，全体都要把之前的话重说一遍。有了记录员，新发言的人翻一下记录就行。KV 缓存就是这本记录，会开得越久，本子越厚。
:::

## 本子有多厚

$$
M = 2 \cdot L \cdot h_{kv} \cdot d_h \cdot n \cdot b
$$

- $2$：键和值各一份。
- $L$：层数，每层都有自己的一份。
- $h_{kv}$、$d_h$：键值头的数量，和每个头的维度。
- $n$：token 数，$b$：每个数的字节数。

:::example 手算 Llama 3.1 8B
32 层，8 个键值头，每头 128 维，BF16（2 字节）。
- 每个 token：$2\times32\times8\times128\times2=131072$ 字节 $=128$ KiB。
- 8192 个 token：$8192\times128$ KiB $=1$ GiB。
- 131072 个 token（上下文上限）：16 GiB，和模型权重本身差不多大。

一个汉字存成文本只要 3 字节，在这里却要背着一百来 KiB 的行李。
:::

下面先看格子动画：关掉缓存，数一数每生成一个字要重算多少格；打开缓存再看一次。然后选几种层数、键值头数和上下文长度，找出哪一项最让显存爆掉。

:::lab kv-cache-meter

减小缓存有很多办法：减少键值头、压缩成潜向量、只留窗口、降低精度，见 [[efficient-attention]] 和 [[quantization]]。

## 两个阶段，两种瓶颈

```flow
提示词 | 几千 token 一起到 -> prefill | 并行计算，写满缓存 -> 第一个 token | 首字延迟 TTFT -> decode | 一次一个，反复读缓存 -> 结束 | 逐字间隔 TPOT
```

**prefill（预填充）**：提示词所有 token 都已知，可以一起算。[[gpu-accelerators|GPU]] 的计算单元被喂得很饱，瓶颈是算力。它决定**首字延迟**（TTFT）。

**decode（解码）**：下一个字取决于上一个字，只能一步一步来。每步要把全部权重和缓存从显存读一遍，却只算一点点东西，瓶颈是带宽。它决定**逐字间隔**（TPOT）。

很多厂商的输出 token 定价是输入的 5 倍左右，主要道理就在这里：同样一秒，prefill 能处理的 token 多得多。

## 让请求随到随走

decode 时算力闲着，自然想到多服务几个人：同一份权重读一次，给 64 个用户各算一步。这就是批处理。

早期的做法是凑齐一批，一起开始，一起结束。有人只要 10 个字，有人要 2000 个字，短的写完了也得占着位子等。2022 年的 Orca 系统改成**连续批处理**（continuous batching）：每生成一步就检查一次，写完的立刻离开，排队的马上补进来。

下一个浪费在显存。没人知道一个回答会写多长，早期系统只好按最长的可能预留。vLLM 的作者测了当时的系统，真正用来存 KV 的显存只有两成到不足四成。

他们借用了操作系统的老办法，叫 **PagedAttention**：把缓存切成固定大小的小块，用到再分配，物理上可以不连续，靠一张表记录每段在哪。浪费降到了百分之几，同样的延迟下吞吐提高到 2 到 4 倍。vLLM 后来成了最常用的开源推理引擎之一。

## 一样的开头，只算一次

很多请求的开头是一样的：同一份系统提示，同一本手册，同一段对话历史。既然键和值只取决于左边的内容，前缀相同，缓存就相同，可以直接复用。

这叫**前缀缓存**（prefix caching）。商业 API 通常给命中的部分很大的折扣，一折或更低并不少见。它对智能体尤其重要，因为[[agent-loop|智能体]]每一步都带着全部历史重新提问。

:::pitfall 一个时间戳毁掉整个缓存
有人在系统提示的第一行写“现在是 14:03:27”。每次请求这一行都不同，后面几万 token 虽然一字没改，左边的内容却变了，键值全部作废。
把不变的放前面，会变的放最后。只要前缀有一个 token 不同，从那里往后就都要重算。
:::

## prefill 和 decode 分家

两个阶段混在一张卡上会互相打扰。一个用户贴来 10 万字，prefill 占住 GPU 一秒多，其他正在流式输出的人就会看到文字突然卡住。

解决办法有两种。一种是把长提示切成小段，插在 decode 的间隙里慢慢算。另一种更彻底，叫 **PD 分离**：一组机器专做 prefill，算完把 KV 缓存通过高速网络送给另一组机器做 decode。两组可以各自扩容，甚至用不同的芯片。Kimi 的 Mooncake 就是这个思路，还把闲置的内存和硬盘组成一个巨大的缓存池。

代价是要搬缓存。8B 模型的 8K 上下文是 1 GiB，走 50 GB/s 的网络要约 21 毫秒。所以缓存越小，这种架构越划算。

:::frontier 截至 2026 年 12 月：缓存成了设计中心
DeepSeek-V4.1-Flash 的报告把矛盾讲得很直白：正在进行的对话受 HBM 容量限制，等待复用的前缀受硬盘和内存容量限制，搬来搬去又受带宽限制。它把每个 token 的全局缓存做到约 890 字节，约为上一代 V4-Flash 的四分之一；持久保存的部分约为八分之一。模型结构在设计之初，就在为缓存的大小服务。
:::

## 估一台服务器能接多少人

:::example 一张 80 GB 的卡
跑 Llama 3.1 8B，权重 16 GB，留 8 GB 给中间计算，剩下约 56 GB 放缓存。
平均每个对话 4096 个 token，每个对话占 $4096\times128$ KiB $=0.5$ GiB $\approx0.537$ GB。
$56/0.537\approx104$，大约能同时装下 104 个对话。

如果平均长度变成 32K，就只剩 13 个。硬件没变，每个对话的成本涨到 8 倍。
:::

所以长上下文贵，不只因为要多算，还因为它霸占座位。这笔账怎样变成价格表，见 [[economics-energy]]。

decode 既然总在等内存，有没有办法让每次读权重多产出几个字？有，见 [[speculative-decoding]]。

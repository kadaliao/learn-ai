---
tagline: '一个两万亿参数的大脑，每次开口只叫醒其中百分之几'
takeaways:
  - 'MoE 把一个大前馈层拆成许多专家，每个 token 只走路由器挑出的 $k$ 个，总参数和单次计算量因此脱钩。'
  - '负载不均会让少数专家被累死、其余专家学不到东西，要靠均衡损失或给路由分数加偏置来调节。'
  - 'DeepSeekMoE 的思路是把专家切得更细，再加一个人人都走的共享专家。'
  - '省下的是计算，没省显存：所有专家都得随时待命，通信也更复杂。'
  - '专家很少按“数学”“历史”这样的人类学科分工，更多按 token 的局部特征分流。'
papers:
  - title: Adaptive Mixtures of Local Experts
    authors: Robert A. Jacobs, Michael I. Jordan, Steven J. Nowlan, Geoffrey E. Hinton
    year: 1991
    note: 专家混合的源头，发表于 Neural Computation
  - title: 'Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer'
    authors: Noam Shazeer et al.
    year: 2017
    url: https://arxiv.org/abs/1701.06538
    note: 把稀疏门控做到 1370 亿参数，奠定现代 MoE 的样子
  - title: 'Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity'
    authors: William Fedus, Barret Zoph, Noam Shazeer
    year: 2021
    url: https://arxiv.org/abs/2101.03961
    note: 每个 token 只选一个专家，把路由简化到极致
  - title: 'DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models'
    authors: Damai Dai et al.
    year: 2024
    url: https://arxiv.org/abs/2401.06066
    note: 细粒度专家加共享专家，影响了后来的大多数开放模型
  - title: 'DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence'
    authors: DeepSeek-AI
    year: 2026
    url: https://arxiv.org/abs/2606.19348
    note: 1.6T 参数、49B 激活的开放权重模型，讨论了 MoE 训练的不稳定
---
Kimi K3 有 2.8 万亿个参数。如果每生成一个 token 都要把它们全部算一遍，大概没有人用得起。实际上它每次只动用 1040 亿个，不到 4%。其余参数安静地躺在显存里，等着轮到自己。

这就是**混合专家模型**（Mixture of Experts, MoE）。截至 2026 年 12 月，DeepSeek、Kimi、Qwen、GLM 的旗舰开放模型几乎都是这个结构。

## 知识要多，计算要省

[[scaling-laws|缩放定律]]告诉我们，参数更多的模型往往更强。但在普通的 [[transformer|Transformer]] 里，参数量和计算量绑在一起：参数翻倍，每个 token 的计算也翻倍。

这有点浪费。回答“法国首都是哪”时，有必要动用那些记着 Rust 语法的参数吗？

MoE 改造的是 Transformer 里的前馈层（FFN），它通常占了大部分参数。做法是把一个大 FFN 换成 $N$ 个小 FFN，叫**专家**，再配一个**路由器**（router）。每个 token 到来时，路由器挑出 $k$ 个专家，只算这几个。

:::intuition 一家大医院
医院有几百名医生，你挂一次号只见两三位。医院的总知识量由全体医生决定，你这次看病的花费只取决于见了几位。分诊台就是路由器。它分得不好，要么有人门口排长队，要么有人整天闲着。
:::

## 路由器怎么挑人

路由器是一个小小的线性层。token 的向量 $h$ 乘上矩阵 $W_r$，得到对每个专家的打分，再取前 $k$ 名：

$$
g = \operatorname{softmax}(W_r h), \qquad
y = \sum_{i \in \operatorname{Top}_k(g)} g_i\, E_i(h)
$$

- $g_i$ 是第 $i$ 个专家的门控分数。
- $E_i$ 是第 $i$ 个专家，一个普通的小前馈网络。
- 输出是被选中专家的加权和。有的实现会把选中的 $g_i$ 再归一化。

挑选这个动作不可导，但乘在前面的 $g_i$ 可导。专家有用，它的分数就会被推高，路由器就这样跟着一起训练。

:::example 算一笔账
一层有 8 个专家，每个 token 走 2 个。前馈部分的参数是单个专家的 8 倍，计算只有 2 倍。
Mixtral 8x7B 就是这个配置：总参数约 467 亿，每个 token 用到约 129 亿。它的名字容易误导，$8\times7=56$，实际没有那么多，因为注意力层是大家共用的。
:::

## 赢家通吃的麻烦

路由器有个坏习惯。训练初期某个专家碰巧好一点，分到更多 token，于是学得更快，于是更受欢迎。几轮下来，少数专家撑死，多数专家饿死，模型退化成一个小模型。

不均衡在硬件上更要命。专家分散在不同 GPU 上，一批数据要等最忙的那张卡算完才能往下走，其他卡都在干等。

传统办法是加一项**均衡损失**。Switch Transformer 的写法是：

$$
L_{\text{aux}} = \alpha \cdot N \sum_{i=1}^{N} f_i\, P_i
$$

$f_i$ 是实际分到专家 $i$ 的 token 比例，$P_i$ 是路由器给它的平均概率，$\alpha$ 是权重。完全均匀时求和项等于 $1/N$，再乘 $N$ 正好是 1。4 个专家、比例为 $(0.5,0.3,0.1,0.1)$ 且 $P=f$ 时，它是 $4\times0.36=1.44$，会被罚。

代价是它与主任务抢方向盘。$\alpha$ 太大，路由器为了公平胡乱派活。DeepSeek-V3 换了思路：给每个专家的打分加一个偏置，太忙就调低，太闲就调高。偏置只影响“选谁”，不影响加权用的 $g_i$，对主任务的干扰小得多。

下面这个调度台让你亲手感受。先关掉均衡开关，让 token 流一会儿，看哪几个专家亮得发烫；再打开开关，观察负载条怎样拉平。同时留意“激活参数占比”随 $k$ 和专家数怎么变。

:::lab moe-router

## 从 8 个大专家到 896 个小专家

早期 MoE 的专家又大又少。2024 年初的 DeepSeekMoE 提了两个改动，后来几乎成了标配：

1. **切细**。把每个专家切成几份，再多选几个。原来 16 选 2 有 120 种组合，切成 64 选 8 就有四十多亿种，搭配灵活得多，计算量却一样。
2. **共享专家**。留一两个所有 token 都走的专家，专门装通用知识，免得每个专家都重复学一遍语法。

看看这条线走到了哪里（数字来自各家技术报告或模型卡）：

| 模型 | 总参数 | 每 token 激活 | 占比 | 路由专家 |
|---|---|---|---|---|
| Mixtral 8x7B（2023） | 47B | 13B | 28% | 8 选 2 |
| DeepSeek-V3（2024） | 671B | 37B | 5.5% | 256 选 8 |
| DeepSeek-V4-Pro（2026） | 1.6T | 49B | 3.1% | 384 选 6 |
| Qwen3.8-Max（2026） | 2.4T | 95B | 4.0% | 512 选 10 |
| Kimi K3（2026） | 2.8T | 104B | 3.7% | 896 选 16 |

:::history 三十五年的等待
专家混合出自 1991 年 Jacobs、Jordan、Nowlan 和 Hinton 的论文。当时的例子是元音识别，几个小网络各管一块输入空间，门控网络负责分派。2017 年 Shazeer 等人把它做成“稀疏”的，只算选中的那几个，参数一口气推到 1370 亿。那篇论文的标题叫《大得离谱的神经网络》。放到今天，那个规模已经算小号了。
:::

## 省了什么，没省什么

MoE 省的是计算，别的账要另算。

- **显存没省**。下一个 token 会叫到谁，事先不知道，所有专家都得在显存里候着。1.6T 参数哪怕按 4 比特存，也要大约 800 GB，见 [[quantization]]。
- **通信变多**。专家摊在很多张卡上，token 要寄过去、算完再寄回来，这是全员对全员的通信，见 [[distributed-training]]。所以 MoE 特别看重机柜内的高速互联。
- **小批量不划算**。同时只有几个请求时，每个专家只分到零星几个 token，GPU 吃不饱。用户越多，MoE 越便宜。
- **训练更容易抽风**。DeepSeek-V4 的报告说，loss 突然飙升总是和 MoE 层里的异常值有关，路由还会放大它们。他们的一个补救办法是用稍早的参数提前算好路由，让“派活”和“干活”不再同步更新。报告也坦率承认，还说不清它为什么有效。

:::pitfall “每个专家精通一门学科”
名字容易让人想象有个数学专家、有个法律专家。Mixtral 的论文专门检查过，按主题看不出明显的分工，更清楚的是句法层面的规律，比如代码里的缩进常去同一个专家。路由看的是当前 token 的向量，并不知道整篇文章在讲什么。
:::

## 稀疏的下一站

激活比例已经压到 3% 左右，接下来往哪走？截至 2026 年 12 月能看到两个方向。

一个是让不同阶段用不同的量。DeepSeek-V4.1-Flash 读提示词时每个 token 激活 8B，生成时激活 16B。智能体读得多写得少，这样分很划算。

另一个是把“记忆”单独拿出来。查一个固定搭配不需要走专家网络，查表就够了。DeepSeek 的 Engram 模块就是这张表，它和 MoE 组成两种互补的稀疏，见 [[memory-architectures]]。

想知道这些模型各自是谁家的、许可证怎么写，去看 [[model-landscape]]。

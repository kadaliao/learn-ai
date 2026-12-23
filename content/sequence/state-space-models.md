---
tagline: '循环网络的复仇：便签还是那张便签，但这次它能并行训练，还会挑着记'
takeaways:
  - '状态空间模型用线性递推更新状态：$h_t=\bar A h_{t-1}+\bar B x_t$，读一个词的开销与历史长度无关。'
  - '递推是线性的，就能用卷积或并行扫描来训练，绕开了 RNN 排队的老毛病。'
  - 'Mamba 让步长和读写矩阵随输入变化，学会对重要的词重写状态，对废话视而不见。'
  - '固定大小的状态是有损压缩，逐字查找远处细节是弱项。'
  - '2025 年以来的主流用法是混合：大部分层用线性结构，隔几层放一层完整注意力。'
papers:
  - title: 'Efficiently Modeling Long Sequences with Structured State Spaces'
    authors: Albert Gu, Karan Goel, Christopher Ré
    year: 2021
    url: 'https://arxiv.org/abs/2111.00396'
    note: S4，让状态空间模型在超长序列上可用
  - title: 'Mamba: Linear-Time Sequence Modeling with Selective State Spaces'
    authors: Albert Gu, Tri Dao
    year: 2023
    url: 'https://arxiv.org/abs/2312.00752'
    note: 选择性状态空间与配套的硬件算法
  - title: 'Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality'
    authors: Tri Dao, Albert Gu
    year: 2024
    url: 'https://arxiv.org/abs/2405.21060'
    note: Mamba-2，证明一类 SSM 与线性注意力是同一件事的两种算法
  - title: 'Mamba-3: Improved Sequence Modeling using State Space Principles'
    authors: Aakash Lahoti et al.
    year: 2026
    url: 'https://arxiv.org/abs/2603.15569'
    note: 以推理效率为先的新一代设计，ICLR 2026 口头报告
---
让 [[transformer]] 读一本三十万字的小说，再写一句读后感。它生成每一个字，都要把整本书重新看一眼，还得把每个字的 K 和 V 都摆在显存里。

让 [[rnn]] 来做，它只带一张便签。读到第三十万个字和读到第三个字，花的力气一样。可惜它训练太慢，记性又差。

有没有办法把两边的好处拼起来？2021 年起，一批来自控制论的公式给了一个像样的答案。

## 从弹簧和电路借来的公式

工程师描述一个会随时间变化的系统，比如弹簧、电路、飞机，常用**状态空间模型**（State Space Model，SSM）：

$$
h'(t)=A\,h(t)+B\,x(t),\qquad y(t)=C\,h(t)
$$

$h$ 是系统的内部状态，$x$ 是外来输入，$y$ 是能观测到的输出。$A$ 描述状态自己怎样演变，$B$ 描述输入怎样推动它。

文字是一格一格来的，所以把时间切成步长 $\Delta$，变成递推：

$$
h_t=\bar A\,h_{t-1}+\bar B\,x_t,\qquad \bar A=e^{\Delta A}
$$

看着眼熟？这就是 RNN，只是**去掉了 $\tanh$**。这一去掉，事情全变了。

## 没有 tanh，便能抄近路

把递推展开几步（取 $h_0=0$）：

$$
h_3=\bar A^2\bar Bx_1+\bar A\bar Bx_2+\bar Bx_3
$$

每个输入的贡献就是它自己乘上若干次 $\bar A$，互不纠缠。于是训练时根本不必排队：整个输出就是输入与一个固定卷积核的 [[convolution|卷积]]，核里的数是 $C\bar B,\ C\bar A\bar B,\ C\bar A^2\bar B,\dots$，可以一次算完。生成时再切回递推，一步一步走，每步开销固定。

同一个模型，训练时像 CNN，生成时像 RNN。

剩下的问题是记性。$\bar A$ 连乘几千次，还是会消失或爆炸。Albert Gu 等人的办法是精心挑选 $A$ 的初值，让状态相当于用一组多项式去逼近整段历史，这套理论叫 HiPPO。2021 年的 S4 在此基础上配了快速算法，第一次攻克了长度 16384 的 Path-X 任务，此前的模型在上面都和瞎猜差不多。

## Mamba：学会对废话视而不见

S4 在语言上却不太行。原因是 $\bar A$、$\bar B$ 对每个词都一样：“嗯”和“密码是 7391”被同等对待，以相同的速度写入，以相同的速度褪色。

2023 年底，Gu 和 Tri Dao 的 Mamba 让 $\Delta$、$B$、$C$ 都由当前输入算出来。这叫**选择性**（selectivity）。

:::example 步长 Δ 是一个旋钮
取一维状态，$A=-1$，$B=1$，于是 $\bar A=e^{-\Delta}$，$\bar B=1-e^{-\Delta}$。设旧状态 $h=1$，新输入 $x=5$。

- 遇到“嗯”，模型给出 $\Delta=0.1$：$h=0.905\times1+0.095\times5=1.38$，旧记忆基本保留。
- 遇到“密码”，模型给出 $\Delta=2$：$h=0.135\times1+0.865\times5=4.46$，旧内容让位，新内容写入。

小步长等于“时间几乎没走”，大步长等于“过了很久，重新开始记”。
:::

这和 [[lstm|LSTM]] 的遗忘门、输入门像极了，差别是门只看当前输入，不看上一步的隐状态，所以递推对状态仍是线性的。

参数随输入变化，固定卷积核就用不了了。Mamba 改用**并行扫描**（parallel scan）：线性递推满足结合律，可以像锦标赛那样两两合并，$n$ 步的依赖只需约 $\log_2 n$ 轮。加上照顾显存读写的实现，长序列训练终于跑得起来。

## 另一头挖过来的隧道：线性注意力

注意力那边也有人在挖。标准注意力要先算 $n\times n$ 的 $QK^\top$，再乘 $V$。2020 年的线性注意力去掉 softmax，换成一个逐元素的非负映射 $\phi$，乘法就可以换个次序：

$$
\big(\phi(Q)\phi(K)^\top\big)V=\phi(Q)\big(\phi(K)^\top V\big)
$$

右边括号里是一个 $d\times d$ 的矩阵，大小与 $n$ 无关，而且可以边读边累加：$S_t=S_{t-1}+\phi(k_t)v_t^\top$。论文标题直接叫《Transformers are RNNs》。

隧道从两头挖通了。2024 年的 Mamba-2 证明，一大类 SSM 和带衰减的线性注意力在数学上是同一个东西。RWKV、RetNet、Gated DeltaNet 也都是这条路上的邻居，差别主要在“状态怎样衰减，怎样改写”。以 DeltaNet 为例，它写入新内容前先查出同一个键的旧值并减掉，像更新字典，不像往墙上一层层刷漆。

```python
import numpy as np
rng = np.random.default_rng(0)
n, d = 6, 4
Q, K, V = (np.abs(rng.normal(size=(n, d))) for _ in range(3))  # 非负，充当 phi 之后的结果

A = np.tril(Q @ K.T)                       # 注意力写法：n×n，带因果掩码
slow = A @ V

S, fast = np.zeros((d, d)), []
for t in range(n):                         # 循环写法：只带一个 d×d 的状态
    S += np.outer(K[t], V[t])
    fast.append(Q[t] @ S)
print(np.allclose(slow, fast))             # True（此处省略了归一化分母）
```

## 便签的代价

状态大小固定，意味着必须丢东西。

:::pitfall “线性复杂度就是免费的长上下文”
每步开销不变，不代表信息没有损失。给模型一本电话簿，再问某个人的号码，完整注意力可以翻回那一行原样抄出，纯 SSM 则要赌那一行当初有没有被写进状态。条目一多，它就开始记混。能读一百万词，和能从一百万词里准确取出一条，是两种能力。
:::

这类逐字抄取的能力，正是 [[in-context-learning|上下文学习]] 的基础。所以 2024 年以来大家普遍的做法是**混合**：让便宜的线性层处理大部分混合工作，隔几层插一层完整注意力，专门负责“翻回去看原文”。

| 模型 | 线性层类型 | 线性层 : 完整注意力层 |
|---|---|---|
| Kimi Linear 48B | Kimi Delta Attention | 20 : 7 |
| Qwen3-Next 80B | Gated DeltaNet | 36 : 12 |
| Nemotron 3 Nano 30B | Mamba-2 | 23 : 6 |
| Nemotron 3 Super 120B | Mamba-2 | 40 : 8 |

:::frontier 2026 年的战况：并没有一边倒
2026 年的 Qwen3.5 主线模型沿用了 3 比 1 的 Gated DeltaNet 混合。同年 3 月发表的 Mamba-3 把目标对准推理，带来三处改进：更精确的离散化、复数状态（能追踪“开关被按了奇数次还是偶数次”这类状态）、多输入多输出的更新。论文报告状态减半即可追平 Mamba-2 的困惑度。

反方的证据也很实在。MiniMax 的上一代 M1 用过线性注意力混合，2025 年的 M2 却退回完整注意力。团队解释说，混合模型在常规榜单上看不出差距，放大规模后却在复杂的多步推理上露怯，而且线性注意力的训练和推理设施还不成熟。
:::

## 该用谁

- 流式语音、传感器、基因组这类又长又连续的信号，SSM 很合适：处理一步的延迟恒定，内存不涨。
- 需要逐字引用、查表、在长文档里跳着找的任务，完整注意力仍然最可靠。
- 长上下文的大模型服务，混合架构能省下可观的显存，是眼下最热闹的试验田。

:::intuition 带便签还是带整本书
聪明的考生两样都带：平时看便签，关键时刻翻一下书。混合架构调的，就是“隔多久翻一次书”。
:::

循环网络三十年间被嫌弃过两次，又两次改头换面回来。下一代架构也许既不像 2017 年的 Transformer，也不像今天的 Mamba。要继续追踪省钱的注意力，可以看 [[efficient-attention]]；想看模型怎样把记忆写进自己的参数，见 [[memory-architectures]]。

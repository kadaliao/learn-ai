---
tagline: '给信号修一条直达车道，网络从二十层一口气长到上千层'
takeaways:
  - '残差块学的是改动量：$x_{l+1}=x_l+F(x_l)$，什么都不用改时把 $F$ 压到 0 就行。'
  - '梯度多了一条恒等通路：$\partial x_{l+1}/\partial x_l=I+\partial F/\partial x_l$，不再是纯粹的连乘。'
  - '退化问题指更深的网络连**训练误差**都更高，它不是过拟合。'
  - 'Pre-norm 把归一化放进支路，主干保持畅通，是深层 Transformer 的常见做法。'
  - '残差为何有效有多种解释：恒等映射易学、梯度通畅、隐式集成、地形平滑。'
papers:
  - title: 'Deep Residual Learning for Image Recognition'
    authors: Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
    year: 2015
    url: 'https://arxiv.org/abs/1512.03385'
    note: ResNet，152 层赢下 ImageNet 2015
  - title: 'Highway Networks'
    authors: Rupesh Kumar Srivastava, Klaus Greff, Jürgen Schmidhuber
    year: 2015
    url: 'https://arxiv.org/abs/1505.00387'
    note: 早半年的带门控跳连
  - title: 'Identity Mappings in Deep Residual Networks'
    authors: Kaiming He 等
    year: 2016
    url: 'https://arxiv.org/abs/1603.05027'
    note: 让主干保持恒等，提出预激活结构
  - title: 'Residual Networks Behave Like Ensembles of Relatively Shallow Networks'
    authors: Andreas Veit, Michael Wilber, Serge Belongie
    year: 2016
    url: 'https://arxiv.org/abs/1605.06431'
    note: 集成视角与删层实验
  - title: 'mHC: Manifold-Constrained Hyper-Connections'
    authors: Zhenda Xie 等（DeepSeek-AI）
    year: 2025
    url: 'https://arxiv.org/abs/2512.24880'
    note: 把单条残差流扩成多条，并约束混合方式
---
2015 年，微软亚洲研究院的何恺明团队做了个对比：同一种卷积网络，一个 20 层，一个 56 层，都在 CIFAR-10 上训练。56 层的输了。

输在测试集上不奇怪，可以怪过拟合。奇怪的是，它在**训练集**上也输了。更大的模型，更多的参数，连背答案都背不过小模型。

## 一件逻辑上说不通的事

拿那个训练好的 20 层网络，在后面接 36 层，每层什么都不做，原样输出。这个 56 层网络的训练误差与 20 层完全相同。所以好的 56 层解**一定存在**，梯度下降却没有找到。

作者称之为**退化问题**（degradation）。当时已经有 [[initialization-normalization|BatchNorm 和 He 初始化]]，信号没有简单地消失，论文也明确检查过这一点。症结是：让一堆带非线性的层凑出“原样输出”，居然很难。

:::pitfall 退化不是过拟合
过拟合时训练误差低、测试误差高。退化时训练误差本身就高。前者要加正则化，后者加了只会更糟。分辨的办法是先看训练曲线。
:::

## 那就把“什么都不做”设成默认值

原来的层要学完整的目标映射 $H(x)$。改成只学**改动量** $F(x)=H(x)-x$，再把输入加回来：

$$
x_{l+1}=x_l+F(x_l)
$$

- $x_l$ 是第 $l$ 个残差块的输入。
- $F$ 是块里的几层，比如“卷积、归一化、激活、卷积、归一化”。
- 加号那条直通线叫跳跃连接（skip connection），没有参数，几乎不花算力。

想要原样输出？把 $F$ 的权重推到 0 就行，这比凑出一个恒等矩阵容易得多。

:::intuition 改稿子
没有残差时，每位编辑拿到稿子都要整篇重抄一遍，传过五十个人，原文早就面目全非。有了残差，每人只在页边写批注，原稿一直都在。没什么可改的，就把页边空着。
:::

## 梯度的直达车道

对上面的式子求导：

$$
\frac{\partial x_{l+1}}{\partial x_l}=I+\frac{\partial F}{\partial x_l}
$$

多出来的 $I$ 是关键。把 $L$ 层展开，连乘变成了 $\prod(I+J_l)$，其中始终含有一个单位矩阵。[[backprop|反向传播]] 时，损失的梯度有一条不经任何衰减的路直通底层。

:::example 用一个标量看清差别
设每层的局部导数都是 0.1，共 10 层。

- 普通网络：$0.1^{10}=10^{-10}$，底层几乎收不到信号。
- 残差网络：$(1+0.1)^{10}\approx2.59$，信号完好。

如果局部导数是 $-0.1$ 呢？$(0.9)^{10}\approx0.35$，依然能用。支路只要保持“小改动”，乘积就待在 1 附近。

反过来也要小心：局部导数都是 1 时，$2^{10}=1024$，照样爆炸。跳连没有取消对尺度的要求，它把安全区从“恰好等于 1”换成了“支路足够小”。
:::

```python
import numpy as np
rng = np.random.default_rng(0)
n, L = 64, 50
for name, skip in [("plain", 0.0), ("residual", 1.0)]:
    g = rng.normal(size=n); g /= np.linalg.norm(g)
    for _ in range(L):                       # 反向穿过 50 层
        J = rng.normal(0, 0.1 / np.sqrt(n), (n, n))
        g = skip * g + J.T @ g
    print(name, np.linalg.norm(g))           # 普通网络约 1e-50，残差约 1 上下
```

## 深度的雪崩

ImageNet 上，没有跳连时 34 层输给 18 层；加上跳连，34 层反超。他们一路做到 152 层，层数是 VGG-19 的八倍，计算量反而更低。多个模型集成后的 top-5 错误率为 3.57%，拿下 2015 年的冠军。[[deep-cnn-architectures]] 有这段竞赛史。

他们还在 CIFAR-10 上训练了 1202 层的网络。训练误差低于 0.1%，测试误差却是 7.93%，不如 110 层的 6.43%。能训练之后，过拟合才重新成为问题。

:::history 高速公路与优先权
早几个月，Srivastava、Greff 和 Schmidhuber 发表了 Highway Networks。它用门来控制多少信息直通：$y=T(x)\odot H(x)+(1-T(x))\odot x$。灵感来自 [[lstm|LSTM]]，那里的记忆单元同样靠加法把梯度传过很多步。

ResNet 可以看成门永远敞开的版本，少了参数，效果更好，也更容易做深。施密德胡伯一直强调这层继承关系，ResNet 论文也引用了 Highway 并做了比较。
:::

## 瓶颈块：深了，却没有更贵

50 层以上的 ResNet 换了一种块：先用 1×1 卷积把通道压窄，在窄处做 3×3 卷积，再用 1×1 卷积恢复宽度。

算一算省了多少（不计偏置）。在 256 个通道上直接做两次 3×3 卷积，要 $2\times9\times256\times256\approx118$ 万个参数。瓶颈块先压到 64 通道：$256\times64+9\times64\times64+64\times256=69632$，约 7 万个，省到十七分之一。深度增加的开销就这样被抵消了。

有时输入输出形状不同，例如图片缩小一半、通道翻倍，没法直接相加。这时在跳连上放一个 1×1 卷积来对齐。论文比较过，所有跳连都用投影只好一点点，不值得多花参数，所以只在必要处使用。

## 归一化放哪儿：主干道上别设收费站

2016 年的后续论文追问：主干上能不能放别的东西？他们试了缩放、门控、Dropout，全都变差。结论是主干应保持**纯粹的恒等**，归一化和激活都挪进支路里。

[[transformer|Transformer]] 重演了这段历史。

```flow
Post-norm | 2017 年原版 -> 支路 F(x) -> 加回 x -> 归一化 | 每层都压在主干上
Pre-norm | 多数后来者 -> 归一化 | 只在支路入口 -> 支路 F -> 加回 x | 主干无阻
```

- **Post-norm**：$x_{l+1}=\operatorname{Norm}(x_l+F(x_l))$。深了难训练，往往离不开学习率预热。
- **Pre-norm**：$x_{l+1}=x_l+F(\operatorname{Norm}(x_l))$。训练稳得多，GPT-2 之后成为主流。

Pre-norm 的代价是主干的数值会越积越大。假设起点方差为 1，每次加进来的支路方差也约为 1 且互不相关，加 96 次后标准差约为 $\sqrt{97}\approx9.8$。后面的层想改动它就越来越吃力。GPT-2 的对策是把支路末端的初始权重除以 $\sqrt N$，$N$ 是残差相加的次数。也有人认为 Post-norm 训练得动时最终质量更好，于是出现了在支路两头都做归一化等折中方案。两派至今没有完全分出胜负。

## 残差流：一条共享的传送带

换个视角。把 $x$ 看成贯穿全网的传送带，每个块从上面读一些信息，算完再写回去。这叫**残差流**（residual stream）。最终输出等于输入加上所有块写入内容的总和。

这个视角带来两个推论。第一，删掉一个块，其余部分大体还能工作。Veit 等人 2016 年真的删了：从训练好的 ResNet 里拿走单个块，误差只略微上升；从没有跳连的 VGG 里拿走一层，网络直接报废。他们据此认为，$n$ 个块的网络像 $2^n$ 条长短不一的路径的集成，真正起作用的多是较短的路径。

第二，可以在中途偷看传送带。把中间层的内容直接送进输出头，就能看到模型“此刻想说哪个词”。这是 [[mechanistic-interpretability|机制可解释性]] 的常用工具。

:::deep 它到底为什么有效
几种说法各有依据：

- **恒等先验**：最优映射离恒等不远，学差值更容易。这是原论文的假设。
- **梯度结构**：Balduzzi 等人发现，深的普通网络里，相邻输入的梯度像白噪声一样毫不相关（“破碎的梯度”），跳连能保住相关性。
- **隐式集成**：见上文的删层实验。反对者指出，这些路径共享权重、共同训练，和真正的集成不同。
- **地形平滑**：Li 等人 2018 年把损失曲面画了出来，没有跳连的深网络沟壑纵横，加上跳连后变得平缓。二维切片只能提供直观印象，算不上证明。

ODE 视角也常被提到：$x_{l+1}=x_l+F(x_l)$ 正是微分方程的欧拉离散，层数对应时间。
:::

:::frontier 十年之后，加号也被重新设计
- 2024 年字节跳动提出 Hyper-Connections，把一条残差流扩成多条并学习如何混合。
- 2025 年 12 月 31 日 DeepSeek 发布 mHC，指出自由混合会破坏恒等通路、让大规模训练不稳，于是把混合矩阵约束为双随机矩阵（每行每列之和为 1）。论文报告四条流时训练时间只多 6.7%，DeepSeek-V4 采用了它。
- 2026 年 3 月 Kimi 团队的 Attention Residuals 换了条路：每层用注意力从先前各层的输出里挑选，不再一律等权相加。
- 在强化学习里，2025 年有工作把自监督 RL 的网络加深到 1024 层，残差连接是必要部件之一，部分任务成绩提高了 2 到 50 倍。
:::

一个加号，让深度从障碍变成可以拧的旋钮。[[cnn|卷积网络]]、Transformer、[[diffusion|扩散模型]] 的主干、[[mcts-alphazero|AlphaGo Zero]] 的棋盘网络，都建在这条直达车道上。

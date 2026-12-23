---
tagline: '起跑时信号不能太响也不能太轻，跑起来后每层都要重新调音量'
takeaways:
  - '每过一层，信号方差约乘以 $n\,\sigma_w^2$；这个数偏离 1，深了就爆炸或消失。'
  - 'Xavier 取 $\sigma_w^2=2/(n_{in}+n_{out})$，He 初始化为 ReLU 取 $2/n_{in}$。'
  - 'BatchNorm 沿样本统计，LayerNorm 沿特征统计；后者不依赖批次，所以适合 Transformer。'
  - 'RMSNorm 只除以均方根、不减均值，是大模型的常见选择。'
  - 'BatchNorm 为什么有效仍有争议，“内部协变量偏移”已不再是公认答案。'
papers:
  - title: 'Understanding the difficulty of training deep feedforward neural networks'
    authors: Xavier Glorot, Yoshua Bengio
    year: 2010
    url: 'https://proceedings.mlr.press/v9/glorot10a.html'
    note: Xavier 初始化的出处
  - title: 'Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift'
    authors: Sergey Ioffe, Christian Szegedy
    year: 2015
    url: 'https://arxiv.org/abs/1502.03167'
    note: 批归一化
  - title: 'How Does Batch Normalization Help Optimization?'
    authors: Shibani Santurkar 等
    year: 2018
    url: 'https://arxiv.org/abs/1805.11604'
    note: 用实验反驳内部协变量偏移的解释，提出“地形更平滑”
  - title: 'Root Mean Square Layer Normalization'
    authors: Biao Zhang, Rico Sennrich
    year: 2019
    url: 'https://arxiv.org/abs/1910.07467'
    note: RMSNorm
  - title: 'Transformers without Normalization'
    authors: Jiachen Zhu 等
    year: 2025
    url: 'https://arxiv.org/abs/2503.10622'
    note: 用逐元素的 tanh 替掉归一化层
---
一百个人玩传话游戏。每人把听到的音量放大 10%，传到最后，$1.1^{100}\approx13781$ 倍，震耳欲聋。每人减弱 10%，传到最后只剩 $0.9^{100}\approx0.00003$，鸦雀无声。

深度网络就是这个游戏，而且要玩两遍：前向传数值，反向传梯度。每层只偏一点点，深了就是灾难。解决办法有两个：**开局时让每个人的放大倍数恰好接近 1**，这是初始化；**每传几个人就重新校准音量**，这是归一化。

## 权重能不能全设成零

不能。同一层的神经元如果起点完全一样，收到的梯度也完全一样，更新后还是一样。128 个神经元等于 1 个。随机初始化首先是为了**打破对称**。偏置可以从零开始，因为权重已经把神经元区分开了。

接下来的问题是，随机数该取多大。

## 每层的音量旋钮：$n\sigma_w^2$

看一个神经元 $z=\sum_{i=1}^{n}w_ix_i$。假设权重与输入独立、均值为 0，权重方差是 $\sigma_w^2$。独立项相加，方差也相加：

$$
\operatorname{Var}(z)=n\,\sigma_w^2\,\operatorname{Var}(x)
$$

这里 $n$ 是输入个数，也叫扇入（fan-in）。$n\sigma_w^2$ 就是每层的放大倍数。

:::example 512 宽的网络，随手用标准正态初始化
$n=512$，$\sigma_w=1$，方差每层乘 512，标准差每层乘 $\sqrt{512}\approx22.6$。过 10 层，标准差放大 $22.6^{10}\approx3.5\times10^{13}$ 倍。

改成 $\sigma_w=\sqrt{1/512}\approx0.044$，每层的倍数正好是 1，十层之后音量不变。只改了一个数。
:::

反向传播也有同样的式子，只是 $n$ 换成输出个数。2010 年 Glorot 与 Bengio 取了折中，称为 **Xavier 初始化**：

$$
\sigma_w^2=\frac{2}{n_{in}+n_{out}}
$$

它假设激活函数在 0 附近近似线性，配 tanh 合适。ReLU 会砍掉一半信号，均方值减半，所以 2015 年何恺明等人把倍数补回来，得到 **He 初始化**：$\sigma_w^2=2/n_{in}$。少了这个 2，30 层 ReLU 网络的信号均方值会缩到 $2^{-30}$，约十亿分之一。

## 起跑稳了，跑着跑着又歪了

初始化只管第零步。训练一开始，权重就变了，精心设定的平衡慢慢被破坏。于是有了更直接的想法：既然想要均值 0、方差 1，那就每次前向都强行调整一次。

2015 年的**批归一化**（Batch Normalization，BatchNorm）这样做。对每个特征，统计它在当前小批次里的均值 $\mu$ 和方差 $\sigma^2$：

$$
\hat x=\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}},\qquad y=\gamma\hat x+\beta
$$

$\epsilon$ 防止除零。$\gamma$ 和 $\beta$ 是可学习的缩放和平移，让网络在需要时能恢复原来的尺度。

效果惊人：可以用大得多的学习率，对初始化不再敏感。论文里的分类模型用少 14 倍的训练步数达到了原来的精度。

它也有别扭的地方。一个样本的输出竟然取决于同批的其他样本。批次很小时统计不准。训练时用当前批次的统计量，推理时改用累积的滑动平均，两种模式不一致，是无数 bug 的来源。

:::pitfall 忘了切换 eval 模式
训练时表现很好，上线后逐张推理却很差，先查 BatchNorm 是否还在用当前批次的统计量。只有一张图时，拿它自己来归一化自己，信息会被抹掉一大块。Dropout 也有类似的模式开关。
:::

## 换个方向统计：LayerNorm 与 RMSNorm

把一批数据想成一张表：行是样本，列是特征。BatchNorm 竖着算每一列，**层归一化**（LayerNorm）横着算每一行。横着算只看样本自己，批次大小、句子长短都不影响，训练和推理也完全一致。[[transformer|Transformer]] 因此选了它。

:::example 同一行数字，两种归一化
某个样本的特征是 $(1,1,5,5)$。

- LayerNorm：均值 3，方差 4，标准差 2，结果 $(-1,-1,1,1)$。
- RMSNorm：均方根 $\sqrt{(1+1+25+25)/4}=\sqrt{13}\approx3.61$，结果约 $(0.28,0.28,1.39,1.39)$。

LayerNorm 去掉了整体偏移，RMSNorm 只统一了长度。
:::

RMSNorm 赌的是：减均值这一步可有可无，稳住尺度才要紧。

$$
\operatorname{RMSNorm}(x)_i=\frac{g_i\,x_i}{\sqrt{\frac1d\sum_{j=1}^{d}x_j^2+\epsilon}}
$$

$d$ 是特征数，$g_i$ 是可学习的增益。计算少一点，效果基本相当，Llama 等许多大模型都用它。归一化放在子层之前还是之后，也会影响稳定性，[[residual]] 会讲。

## BatchNorm 为什么有效：一桩没结的案子

原论文的解释叫**内部协变量偏移**（internal covariate shift）：前面的层一更新，后面的层收到的输入分布就变了，得不停追赶移动的靶子；归一化把靶子固定住。这个说法直观，流传极广。

2018 年 Santurkar 等人做了个调皮的实验：在 BatchNorm **之后**故意加入随时间变化的噪声，让分布比不加归一化时更不稳定。结果网络照样训练得很好。固定靶子似乎不是关键。

目前有几种解释，各有证据：

- **地形更平滑**。Santurkar 等人认为，归一化让损失和梯度变化得更平缓，于是大步走也安全。
- **容许更大的学习率**。Bjorck 等人发现，没有它时大学习率会让激活值逐层爆掉；大学习率带来的噪声又有利于泛化。
- **长度与方向脱钩**。归一化之后，把权重整体放大十倍，输出不变，只有方向起作用。权重变长时，有效学习率自动变小，相当于自带一种步长调节。
- **批次噪声充当正则化**。每次同伴不同，统计量略有抖动，类似轻微的 [[regularization-dl|Dropout]]。

它们并不互斥。也有反面证据：Yang 等人 2019 年的理论分析指出，没有残差连接时，很深的 BatchNorm 网络在初始化处反而会梯度爆炸。稳妥的说法是，它靠几种机制共同起作用，占比随架构而变。

:::frontier 能不能干脆不要归一化
2019 年的 Fixup 靠仔细的初始化训练了没有归一化的深残差网络。2025 年 Zhu、何恺明、LeCun、刘壮等人提出 DyT：用逐元素的 $\tanh(\alpha x)$（带可学习的 $\alpha$ 与缩放平移）替换 Transformer 里的归一化层，在多种任务上持平甚至更好。同年底的后续工作 Derf 换用误差函数形状的曲线，报告了进一步提升。

这些结果说明，归一化起的作用可能有一大块是压住极端值。不过截至 2026 年，主流大模型仍然以 RMSNorm 为主。
:::

## 实用清单

- 卷积网络、批次够大：BatchNorm 仍然好用。
- 批次很小（检测、分割）：GroupNorm，把通道分组后在单个样本内统计。
- 序列模型和 Transformer：LayerNorm 或 RMSNorm。
- 激活是 ReLU 一类：He 初始化；tanh 一类：Xavier。
- 损失一开始就变成 NaN：先打印每层激活的标准差，看它从哪层开始发散。

音量稳住之后，几十层的网络终于能训练了。可再加深，一件怪事出现了：更深的网络，连训练集都学得更差。这个谜由 [[residual|残差连接]] 解开。

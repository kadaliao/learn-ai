---
tagline: '一道小小的弯，决定了信号是一路畅通还是半路熄灭'
takeaways:
  - '激活函数提供非线性，它的导数则决定梯度能传多远。'
  - 'sigmoid 的导数最大只有 0.25，层数一多，连乘之后几乎归零。'
  - 'ReLU 在正半轴导数恒为 1，便宜又通畅；代价是负半轴可能永久“死亡”。'
  - '今天的大模型常用 SwiGLU：一路算内容，一路算门，两路相乘。'
papers:
  - title: 'Rectified Linear Units Improve Restricted Boltzmann Machines'
    authors: Vinod Nair, Geoffrey Hinton
    year: 2010
    note: 让 ReLU 进入深度学习主流视野的论文之一
  - title: 'Gaussian Error Linear Units (GELUs)'
    authors: Dan Hendrycks, Kevin Gimpel
    year: 2016
    url: 'https://arxiv.org/abs/1606.08415'
    note: BERT、GPT 系列采用的平滑激活
  - title: 'GLU Variants Improve Transformer'
    authors: Noam Shazeer
    year: 2020
    url: 'https://arxiv.org/abs/2002.05202'
    note: 提出 SwiGLU 等变体，结尾坦言说不清它为什么好
---
2020 年，Noam Shazeer 写了一篇很短的论文，测试几种新的激活方式，效果都不错。解释原因时，他写道（大意）：我们给不出解释，只能把它归功于神的眷顾。

这个玩笑点中了激活函数的处境。它只是一条一维曲线，简单到能画在餐巾纸上，却曾经卡住深度学习二十年；直到今天，选哪条仍然主要靠实验说话。

## 弯曲是必需品

[[mlp]] 已经说过，没有非线性，多少层都会塌成一层。激活函数就是插在线性变换之间的那道弯。它逐个元素作用，自己通常没有参数。

弯是一定要弯的，要琢磨的是怎么弯，才不会把信号弄丢。信号要走两趟：前向走数值，反向走梯度。[[backprop|反向传播]] 每穿过一层，就要乘一次激活函数的导数。**看一个激活函数，先看它的导数。**

## sigmoid：优雅的窒息

早期网络偏爱 sigmoid：

$$
\sigma(z)=\frac{1}{1+e^{-z}},\qquad \sigma'(z)=\sigma(z)\,(1-\sigma(z))
$$

它光滑，输出落在 0 到 1 之间，像神经元的放电频率。但看它的导数：$z=0$ 时达到最大值 $0.5\times0.5=0.25$。$z=5$ 时只剩约 0.0066。输入稍大，曲线就平了，这叫**饱和**（saturation）。

:::example 十层之后还剩多少
假设权重的大小约为 1，每层 sigmoid 都处在最有利的位置 $z=0$。梯度穿过 10 层，激活函数这部分要乘 $0.25^{10}\approx9.5\times10^{-7}$。

输出层收到 1 的责任，第一层只收到不到百万分之一。靠近输入的层几乎不动，而它们恰恰是提取基础特征的层。这就是**梯度消失**（vanishing gradient）。
:::

tanh 好一些：输出以 0 为中心，导数最大为 1。可两端照样饱和，深了还是会熄灭。Hochreiter 在 1991 年的毕业论文里就分析过这件事，后来催生了 [[lstm|LSTM]]。

## ReLU：粗暴的解药

修正线性单元（Rectified Linear Unit，ReLU）只有一句话：负的归零，正的照抄。

$$
\operatorname{ReLU}(z)=\max(0,z)
$$

正半轴导数恒为 1，乘一百次还是 1。计算只要一次比较。它还让大约一半的神经元输出为零，表示变得稀疏。2012 年的 AlexNet 用了 ReLU，论文里报告在 CIFAR-10 上一个四层卷积网络用 ReLU 达到 25% 训练误差的速度比 tanh 快约六倍。

:::history 福岛的先见
福岛邦彦 1969 年就在视觉网络里用过这种整流函数，比它走红早了四十年。2010 年 Nair 与 Hinton、2011 年 Glorot 等人的工作让它流行起来。长期以来人们嫌它在 0 点不可导，实际上恰好等于 0 的情况极少，程序里随便指定 0 或 1 就行。
:::

解药有副作用。如果一次过大的更新把某个神经元的偏置推得很负，它对所有样本的输入都小于 0，输出恒为 0，梯度也恒为 0，再也没有力量把自己拉回来。这叫**死亡 ReLU**（dying ReLU）。

举个例子。输入都在 0 到 1 之间，权重是 $(2,3)$，那么加权和最大是 5。一次大更新把偏置推到 $-6$，得分最高也只有 $-1$。从此无论看见什么，它都输出 0，权重和偏置再也不会动。这个神经元还占着显存和算力，却什么都不贡献。

对策有几条：降低学习率，配合 [[initialization-normalization|归一化]]，或者给负半轴留一条小斜坡。Leaky ReLU 用固定斜率（如 0.01），PReLU 把斜率也变成可学的参数。

:::pitfall 一个样本上输出 0，不等于死亡
ReLU 对某些输入沉默很正常，这正是稀疏性。只有对**整个训练集**都沉默，才算死了。排查时要按神经元统计在大量样本上的激活比例，只看一个样本会冤枉它。
:::

## GELU 与 Swish：把折角磨圆

GELU 的写法是 $\operatorname{GELU}(z)=z\,\Phi(z)$，$\Phi$ 是标准正态分布的累积函数。可以这样读：输入越大，被放行的比例越高。

算两个点：$\Phi(1)\approx0.841$，所以 $\operatorname{GELU}(1)\approx0.841$；$\Phi(-1)\approx0.159$，所以 $\operatorname{GELU}(-1)\approx-0.159$。负数没有被一刀切掉，而是压得很小。再往左走，它又趋近于 0，所以曲线在负半轴有个小坑，并不单调。

Swish（也叫 SiLU）很像：$z\cdot\sigma(z)$。[[bert|BERT]] 和 [[gpt-series|GPT]] 用了 GELU。平滑的好处是 0 附近没有突变，负半轴也还有梯度。实测差距通常不大，很依赖任务。

## SwiGLU：让一路去管另一路

门控线性单元（GLU）换了思路。输入兵分两路，一路算内容，一路算门，逐元素相乘：

$$
\operatorname{FFN}(x)=W_3\big(\operatorname{Swish}(W_1x)\odot W_2x\big)
$$

$\odot$ 是逐元素乘法。普通激活只看自己这个数决定放行多少；门控让另一组权重来决定，等于多了一次输入与输入相乘的机会。

三个矩阵比原来的两个多，为了让参数量持平，隐藏宽度从 $4d$ 缩到 $\tfrac23\times4d=\tfrac83d$。Llama 系列采用了这种配置，许多开放权重的大模型也跟着用。

| 激活 | 正半轴导数 | 主要毛病 | 常见位置 |
|---|---|---|---|
| sigmoid | 最大 0.25 | 两端饱和 | 门控、二分类输出 |
| tanh | 最大 1 | 两端饱和 | RNN、LSTM 内部 |
| ReLU | 1 | 可能死亡 | CNN、普通 MLP |
| GELU、Swish | 接近 1 | 计算稍贵 | Transformer |
| SwiGLU | 随门变化 | 多一个矩阵 | 大模型的 FFN |

## 怎么选

从零搭一个小网络，用 ReLU 开始就好。做 [[transformer|Transformer]]，照抄 GELU 或 SwiGLU。输出层另说：二分类用 sigmoid，多分类用 softmax，回归通常什么都不加。给回归输出套上 ReLU，它就再也预测不了负数了。

:::frontier 激活函数还有新故事吗
2017 年 Google 用自动搜索在大量候选里找到了 Swish。2024 年的 KAN 干脆把可学习的一维曲线放到连接边上，引起不少讨论，但后续对照实验显示，参数量对齐后它在多数常规任务上未必胜过 MLP，优势更多在拟合符号公式。另一个方向在推理端：ReLU 带来的大量零值可以跳过计算，所以想省算力的人又开始怀念它。
:::

导数为 1 只解决了一半问题。权重本身的大小同样参与连乘，太大爆炸，太小消失。起跑时权重该取多大，跑起来之后又怎么保持？请看 [[initialization-normalization]]。

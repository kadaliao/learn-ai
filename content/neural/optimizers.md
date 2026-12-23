---
tagline: '同样的梯度，不同的走法：从带惯性的小球到会校准方向的 Muon'
takeaways:
  - '动量累积历史梯度：方向一致就加速，来回震荡就抵消，稳态步长约放大 $1/(1-\beta)$ 倍。'
  - 'Adam = 动量 + 逐参数的步长归一，$\Delta\theta=-\eta\,\hat m/(\sqrt{\hat v}+\epsilon)$，步长几乎不受梯度大小影响。'
  - 'AdamW 把权重衰减从梯度里拿出来单独做，是训练大模型的长期默认项。'
  - 'Muon 把整个权重矩阵的更新近似正交化，让弱方向也得到更新，已被多个大模型用于预训练。'
  - '学习率通常比选哪种优化器更要紧；比较优化器前，要把两边都调好。'
papers:
  - title: 'Adam: A Method for Stochastic Optimization'
    authors: Diederik Kingma, Jimmy Ba
    year: 2014
    url: 'https://arxiv.org/abs/1412.6980'
    note: 深度学习里被引用最多的论文之一
  - title: 'Decoupled Weight Decay Regularization'
    authors: Ilya Loshchilov, Frank Hutter
    year: 2017
    url: 'https://arxiv.org/abs/1711.05101'
    note: AdamW
  - title: 'Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour'
    authors: Priya Goyal 等
    year: 2017
    url: 'https://arxiv.org/abs/1706.02677'
    note: 大批量训练的线性缩放与预热
  - title: 'Muon: An optimizer for hidden layers in neural networks'
    authors: Keller Jordan 等
    year: 2024
    url: 'https://kellerjordan.github.io/posts/muon/'
    note: Muon 的原始说明，以博客形式发布
  - title: 'Muon is Scalable for LLM Training'
    authors: Jingyuan Liu 等（Moonshot AI）
    year: 2025
    url: 'https://arxiv.org/abs/2502.16982'
    note: 把 Muon 推到大语言模型规模的两个关键改动
---
[[backprop|反向传播]] 给了你一支指南针，指着脚下最陡的下坡方向。你在一条狭长的山谷里：两壁陡峭，谷底平缓地通向远方的湖。

照着指南针走，你会不停撞墙：左壁、右壁、左壁、右壁。真正该去的方向坡度太小，几乎没走。步子大了会飞出山谷，小了一天也到不了。

优化器（optimizer）做的，就是把同一支指南针用得更聪明。

## 朴素做法为什么会撞墙

随机梯度下降（SGD）只有一行：

$$
\theta\leftarrow\theta-\eta\,g
$$

$\theta$ 是参数，$g$ 是一小批样本上算出的梯度，$\eta$ 是学习率。

取一个山谷 $L=\tfrac12(x^2+100y^2)$，$y$ 方向的陡峭程度是 $x$ 方向的 100 倍。$y$ 每步变成 $(1-100\eta)y$，要不发散，$\eta$ 必须小于 0.02。可在 $\eta=0.01$ 时，$x$ 每步只缩小 1%，走 100 步还剩约 37%。**最陡的方向限制了步长，最缓的方向拖慢了进度。** 这叫病态条件（ill-conditioning），[[optimization]] 里讲过它的几何。

## 动量：给小球一点重量

把梯度累积成速度 $m$，再按速度走：

$$
m\leftarrow\beta m+g,\qquad\theta\leftarrow\theta-\eta\,m
$$

$\beta$ 常取 0.9。山谷两壁的梯度一正一负，互相抵消；沿谷底的梯度始终同向，越攒越大。如果梯度一直是 $g$，速度会趋向 $g/(1-\beta)$，也就是 10 倍步长。

Nesterov 动量再聪明一点：先按惯性往前探一步，在那里看梯度，相当于提前刹车。

## 每个参数一把尺子：从 AdaGrad 到 Adam

另一条路是给每个参数单独定步长。AdaGrad（2011）让历史梯度大的参数走小步，但它把平方和一直累加，步长只减不增，训练久了就走不动。

Hinton 在 Coursera 的课件里给了修正：用滑动平均代替累加，叫 **RMSProp**。它没有正式论文，大家只好引用那页幻灯片。

2014 年的 **Adam** 把动量和 RMSProp 合在一起：

$$
\begin{aligned}
m&\leftarrow\beta_1m+(1-\beta_1)g, & v&\leftarrow\beta_2v+(1-\beta_2)g^2\\
\hat m&=\frac{m}{1-\beta_1^t}, & \hat v&=\frac{v}{1-\beta_2^t}\\
\theta&\leftarrow\theta-\eta\,\frac{\hat m}{\sqrt{\hat v}+\epsilon}
\end{aligned}
$$

- $m$ 是梯度的滑动平均，管方向，$\beta_1$ 常取 0.9。
- $v$ 是梯度平方的滑动平均，管尺度，$\beta_2$ 常取 0.999。
- $t$ 是步数。带帽子的是偏差修正后的值。
- $\epsilon$ 防止除零，常取 $10^{-8}$。

:::example 手算 Adam 的第一步
梯度 $g=0.1$，$m$、$v$ 从 0 开始。

1. $m=0.1\times0.1=0.01$，$v=0.001\times0.01=0.00001$。
2. 修正：$\hat m=0.01/0.1=0.1$，$\hat v=0.00001/0.001=0.01$。
3. 步长 $=\eta\times0.1/\sqrt{0.01}=\eta$。

把梯度换成 100，再算一遍，步长还是 $\eta$。Adam 看的是**信噪比**：梯度方向稳定就走满步，忽正忽负就走小步，绝对大小被约掉了。

如果省去修正，第一步会是 $0.01/\sqrt{0.00001}\approx3.16$ 倍的 $\eta$，一开局就迈得太大。
:::

想亲眼看区别，可以去 [[optimization]] 那篇的“山谷里的小球”实验，让 SGD、动量和 Adam 从同一处出发，比较三条轨迹。

## W 的位置：AdamW 改了什么

[[regularization-dl|权重衰减]] 让权重每步缩小一点。老做法是在损失里加 $\tfrac\lambda2\lVert\theta\rVert^2$，于是梯度多出一项 $\lambda\theta$。对 SGD，两种写法等价。

放进 Adam 就变味了：$\lambda\theta$ 也会被 $\sqrt{\hat v}$ 除一遍。梯度大的参数，衰减反而被削弱。**AdamW** 让衰减绕开这套机制，单独作用：

$$
\theta\leftarrow\theta-\eta\,\frac{\hat m}{\sqrt{\hat v}+\epsilon}-\eta\lambda\theta
$$

只挪动了一项的位置，泛化就明显改善。此后多年，它一直是训练 [[transformer|Transformer]] 的默认选择。

:::pitfall “Adam 自适应，所以不用调学习率”
Adam 自动调的是参数之间的**相对**步长，全局的 $\eta$ 仍然由你定，差三倍就可能从收敛变成发散。另外，Adam 并不处处占优：2017 年 Wilson 等人发现，在一些图像任务上调好的 SGD 加动量泛化更好；到了 Transformer 上，情况反过来，自适应方法明显更强。
:::

## 学习率的一生：预热、巡航、退火

大模型训练通常先用几百到几千步，把学习率从接近 0 升到峰值，这叫**预热**（warmup）。开局时 $v$ 的统计很不准，权重也乱，迈大步容易翻车。之后慢慢降下来，常用余弦曲线：

$$
\eta_t=\tfrac12\,\eta_{max}\Big(1+\cos\frac{\pi t}{T}\Big)
$$

$T$ 是总步数。走到一半，学习率正好是峰值的一半。后期步子变小，才能落进谷底，不在两壁间来回弹。

批量变大时，梯度噪声减小，可以迈更大的步。2017 年 Goyal 等人的经验规则是**线性缩放**：批量乘 $k$，学习率也乘 $k$，再配上预热。他们用 256 块 GPU、批量 8192，一小时训完了 ResNet-50。规则有上限，批量大到一定程度，每步的收益就不再增加。对 Adam 类方法，常见经验是按 $\sqrt k$ 缩放。

## 优化器也要占地方

Adam 要为每个参数多存 $m$ 和 $v$ 两个数。以 70 亿参数的模型为例，全用 32 位浮点（4 字节）存储：参数 28 GB，$m$ 和 $v$ 共 56 GB，梯度再要 28 GB，合计 112 GB。还没算激活值，一张 80 GB 的卡已经放不下。这是大模型训练要把状态切开、分到多张卡上的原因之一，见 [[distributed-training]]。

另一件常备工具是**梯度裁剪**。算出全部梯度拼成的长向量的长度，超过上限就等比例缩短。比如梯度是 $(3,4)$，长度 5，上限为 1，就缩成 $(0.6,0.8)$。方向不变，只是不许一步跨太远。偶尔混进来的坏批次，就不至于毁掉几周的训练。

## Muon：把矩阵当矩阵看

Adam 把一个 $1000\times1000$ 的权重矩阵看成一百万个互不相干的数。可它本来是个线性变换，有自己的方向结构。Keller Jordan 等人观察到，Transformer 里隐藏层矩阵的更新往往近似低秩：少数几个方向占了绝大部分能量，其余方向几乎没动。

2024 年底的 **Muon**（MomentUm Orthogonalized by Newton–Schulz）这样处理。先按动量得到更新矩阵 $M$，做 [[linear-algebra|奇异值分解]] $M=U\Sigma V^\top$，然后把所有奇异值换成 1：

$$
\theta\leftarrow\theta-\eta\,UV^\top
$$

$\Sigma$ 记录各方向的强弱，扔掉它，强方向和弱方向就迈同样大的步。

直接算 SVD 太慢，Muon 用 Newton–Schulz 迭代近似：只做矩阵乘法，GPU 最擅长。最简单的版本对每个奇异值反复做 $\sigma\leftarrow1.5\sigma-0.5\sigma^3$。从 0.5 出发：0.5 → 0.6875 → 0.869 → 0.975，三步就接近 1。Muon 用了系数更激进的五次多项式，默认迭代 5 次，能把很小的奇异值快速抬起来，代价是最后停在 1 附近的一个区间里，并不精确等于 1。

:::intuition 合唱团指挥
动量矩阵是一支合唱团，三个大嗓门盖过了其他人。Adam 给每位歌手单独调麦克风。Muon 听的是**声部**：找出彼此独立的旋律线，让每条都一样响。
:::

它只管隐藏层的二维矩阵。嵌入层、输出头、偏置和归一化的增益仍然交给 AdamW。

:::frontier Muon 走到哪了（截至 2026 年末）
- 2024 年末它在 NanoGPT 竞速里把纪录提速约 1.35 倍，由此出名。
- 2025 年 2 月，月之暗面的 Moonlight 报告指出，放大规模要加两样东西：权重衰减，以及按矩阵形状调整每个参数的更新尺度。他们估计达到同等效果约需 AdamW 一半的算力。
- 2025 年 7 月，万亿参数的 Kimi K2 用改进版 MuonClip 训练，额外限制注意力分数过大。
- 2026 年 4 月发布的 DeepSeek-V4 在技术报告里写明，多数模块用 Muon，嵌入、输出头、RMSNorm 权重等仍用 AdamW。

冷静的一面：2025 年斯坦福的一项对照研究把各家超参数都仔细调过后，新优化器相对 AdamW 的加速不超过 1.4 倍，在 12 亿参数的模型上只剩约 1.1 倍。也有工作认为，按规模正确调整超参数后，1.4 倍左右的优势能够保住，不过只验证到 14 亿参数。“快多少”还没有定论，“能用于最大规模的训练”已经有了实例。
:::

## 出了问题怎么查

| 现象 | 先怀疑 |
|---|---|
| 几步之内变成 NaN | 学习率太大，或没有预热 |
| 损失平稳但下降极慢 | 学习率太小 |
| 平时正常，偶尔尖峰 | 坏批次，加梯度裁剪（把梯度总范数限制在上限内） |
| 训练损失低，验证差 | [[generalization|过拟合]]，不关优化器的事 |

从头训练一个大模型时，这些选择会连成一整套配方，见 [[training-recipe]]。

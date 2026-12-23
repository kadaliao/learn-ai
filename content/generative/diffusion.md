---
tagline: '把一滴墨水的扩散倒着放，噪声里就浮出一张脸'
takeaways:
  - '前向过程一步步加噪声，不用学；反向过程学会每次去掉一点噪声。'
  - '任意时刻可一步到达：$x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon$。'
  - '训练目标简单到惊人：猜出加进去的噪声，$\lVert\epsilon-\epsilon_\theta(x_t,t)\rVert^2$。'
  - 'DDPM 每步再撒一点随机，DDIM 走确定的路，因而能大步跳过。'
  - '代价是采样慢，后续大量工作都在把上千步压缩到几步甚至一步。'
papers:
  - title: 'Deep Unsupervised Learning using Nonequilibrium Thermodynamics'
    authors: Jascha Sohl-Dickstein 等
    year: 2015
    url: https://arxiv.org/abs/1503.03585
    note: 从非平衡热力学借来想法，扩散模型的起点
  - title: 'Denoising Diffusion Probabilistic Models'
    authors: Jonathan Ho, Ajay Jain, Pieter Abbeel
    year: 2020
    url: https://arxiv.org/abs/2006.11239
    note: DDPM，简化损失并做出高质量图像
  - title: 'Denoising Diffusion Implicit Models'
    authors: Jiaming Song, Chenlin Meng, Stefano Ermon
    year: 2020
    url: https://arxiv.org/abs/2010.02502
    note: DDIM，确定性采样与跳步
  - title: 'Diffusion Models Beat GANs on Image Synthesis'
    authors: Prafulla Dhariwal, Alex Nichol
    year: 2021
    url: https://arxiv.org/abs/2105.05233
    note: 在 ImageNet 上超过 GAN
  - title: 'Back to Basics: Let Denoising Generative Models Denoise'
    authors: Tianhong Li, Kaiming He
    year: 2025
    url: https://arxiv.org/abs/2511.13720
    note: 重新主张直接预测干净图像
---
往一杯清水里滴一滴墨。起初它有形状，几秒后拉出细丝，几分钟后整杯水均匀地泛灰。形状消失了。

如果把这段录像倒放，你会看到一杯灰水里，墨色慢慢聚拢，凝成一滴。现实里这不会发生。但假如有个人，能在**每一帧**准确说出“上一帧的墨，比现在稍微聚拢一点点，是朝这个方向”，那么把他的话一帧帧连起来，倒放就成立了。

扩散模型就是训练出这样一个人。清水里的墨是一张照片，均匀的灰水是纯噪声。只要会倒放，从任何一杯灰水出发，都能凝出一张新的照片。

## 为什么要拆成很多小步

直接让网络把噪声变成照片，太难了。[[gan]] 这样做，训练像走钢丝；[[vae]] 这样做，结果偏模糊。

拆成一千小步，每一步的任务就变得平凡：给你一张稍微有点脏的图，擦干净一点点。去噪是个有标准答案的回归题，没有对手，没有博弈，损失稳稳下降。

:::intuition 雕刻家的说法
都说米开朗琪罗讲过，雕像本就在石头里，他只是去掉多余的部分。扩散模型也从一块“石头”开始，每一刀只去掉一点看起来最不像图像的东西。前几刀定姿势，最后几刀刻睫毛。
:::

## 前向：加噪声，不需要学

取一张真图 $x_0$。每一步把它缩小一点点，再掺进一点高斯噪声：

$$
x_t=\sqrt{\alpha_t}\;x_{t-1}+\sqrt{1-\alpha_t}\;\epsilon_t,\qquad \epsilon_t\sim\mathcal N(0,I)
$$

- $t$ 是步数，从 1 到 $T$，经典设置 $T=1000$。
- $\alpha_t$ 略小于 1，是人定好的时间表，常写成 $1-\beta_t$，$\beta_t$ 是这一步的噪声量。
- $\epsilon_t$ 是和图像一样大的噪声，每个像素独立抽取。
- 两个系数都带根号，是为了让总方差保持不变：$\alpha_t+(1-\alpha_t)=1$。

好消息是不必真的走 $t$ 步。高斯噪声叠高斯噪声还是高斯噪声，合并之后得到一步直达的公式：

$$
x_t=\sqrt{\bar\alpha_t}\;x_0+\sqrt{1-\bar\alpha_t}\;\epsilon,\qquad \bar\alpha_t=\alpha_1\alpha_2\cdots\alpha_t
$$

$\bar\alpha_t$ 读作“alpha bar”，是到第 $t$ 步为止**原图信号还剩多少**。它从接近 1 一路降到接近 0。DDPM 的原始时间表走到第 1000 步时，$\bar\alpha_T$ 约为 $0.00004$，原图基本消失，只剩标准高斯噪声。

:::example 用一个像素走一遍
设某像素 $x_0=2$，此刻 $\bar\alpha_t=0.64$，抽到噪声 $\epsilon=-0.5$。

$x_t=\sqrt{0.64}\times2+\sqrt{0.36}\times(-0.5)=1.6-0.3=1.3$。

网络只看得见 $1.3$ 和时刻 $t$。它的考题是：刚才加进去的噪声是多少？
:::

## 训练：猜猜我加了什么噪声

2020 年，Jonathan Ho 等人的 DDPM 把训练目标化简成了一行：

$$
\mathcal L=\mathbb E_{x_0,\,t,\,\epsilon}\Big[\big\lVert\,\epsilon-\epsilon_\theta(x_t,\,t)\,\big\rVert^2\Big]
$$

逐个看：

- $\mathbb E_{x_0,t,\epsilon}$：随机挑一张图、随机挑一个时刻、随机抽一份噪声，取平均。
- $\epsilon$：真正加进去的噪声，也就是标准答案，因为是我们自己加的。
- $\epsilon_\theta(x_t,t)$：网络的猜测，$\theta$ 是参数。它看脏图和时刻，输出一张和图一样大的“噪声图”。
- $\lVert\cdot\rVert^2$：每个像素的误差平方，加起来。

接着上面的例子：网络猜 $-0.4$，真值 $-0.5$，损失是 $0.01$。

猜中了噪声，就等于猜中了原图。把直达公式反过来解：

$$
\hat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\;\epsilon_\theta}{\sqrt{\bar\alpha_t}}
$$

代入得 $\hat x_0=(1.3+0.6\times0.4)/0.8=1.925$，离真值 2 不远。

整个训练循环只有几行：

```python
import torch

T = 1000
beta = torch.linspace(1e-4, 0.02, T)
abar = torch.cumprod(1 - beta, dim=0)          # 即公式里的 alpha bar

def loss_fn(model, x0):                         # x0: [批量, 维度]
    t = torch.randint(0, T, (x0.shape[0],))     # 每个样本随机挑一个时刻
    a = abar[t][:, None]
    eps = torch.randn_like(x0)
    xt = a.sqrt() * x0 + (1 - a).sqrt() * eps   # 一步加噪到 t
    return ((eps - model(xt, t)) ** 2).mean()   # 猜噪声
```

:::deep 这个损失和 ELBO 是什么关系
把 $x_1,\dots,x_T$ 看成潜变量，扩散模型就是一个有 $T$ 层的 [[vae]]，只是编码器固定为“加噪”，没有可学参数。写出它的 ELBO，主要部分会分解成一串 KL 项，每一项比较两个高斯分布：真实的反向一步 $q(x_{t-1}\mid x_t,x_0)$ 与模型的反向一步 $p_\theta(x_{t-1}\mid x_t)$。

当方差固定时，两个高斯的 KL 正比于均值之差的平方。再把均值用 $\epsilon$ 表示，得到带权重的噪声预测误差 $w_t\lVert\epsilon-\epsilon_\theta\rVert^2$。

DDPM 发现**把权重 $w_t$ 直接丢掉**，画质反而更好。因为原权重过分重视噪声极小的时刻，也就是肉眼看不见的细节；丢掉之后，网络把精力放回大结构。严格的似然因此变差一点，图却好看了。
:::

## 反向：从纯噪声走回来

生成时，先抽一张纯噪声 $x_T$，然后从 $t=T$ 数到 1，每次做三件事：让网络猜噪声；按公式减掉一小部分；再补上一点新噪声。

$$
x_{t-1}=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{1-\alpha_t}{\sqrt{1-\bar\alpha_t}}\;\epsilon_\theta(x_t,t)\right)+\sigma_t z,\qquad z\sim\mathcal N(0,I)
$$

$\sigma_t$ 是这一步补充噪声的强度，最后一步取 0。

刚擦掉又撒回去，图什么？公式里的括号只给出“上一步的平均位置”。真实的上一步是一整团可能性，围着这个平均散开。只取平均，点会越聚越拢，画面丢失细节；撒回恰当的噪声，每一时刻的分布才和前向过程对得上。

:::pitfall “一步预测出 $\hat x_0$ 不就完了？”
公式确实允许。可在 $t$ 很大时，$\hat x_0$ 是无数可能原图的平均，看上去像隔着浓雾的影子。它只适合用来指方向。走一小步，雾散一点，再重新估计，方向才越来越具体。
:::

## DDIM：同一个网络，大步走

1000 步意味着跑 1000 次网络。2020 年的 DDIM 发现，不必重新训练，只换一种走法：

$$
x_s=\sqrt{\bar\alpha_s}\;\hat x_0+\sqrt{1-\bar\alpha_s}\;\epsilon_\theta(x_t,t),\qquad s<t
$$

先猜原图，再用**同一份猜出来的噪声**，重新加噪到更干净的时刻 $s$。$s$ 不必是 $t-1$，可以一下跳过二十步。

继续那个像素：从 $\bar\alpha_t=0.64$ 跳到 $\bar\alpha_s=0.81$，得 $0.9\times1.925+0.436\times(-0.4)\approx1.558$，向 2 靠近了。

它没有随机项，所以同一份初始噪声永远得到同一张图。这带来两个好处：50 步左右就有不错的画质；可以在两份噪声之间插值，看一张图平滑地变成另一张。

该动手了。先拖动时间轴，看一个形状怎样溶解成一团高斯云。再反向播放，比较两种采样：DDPM 的点一路抖动，DDIM 的点划出平滑的曲线。

:::lab diffusion-2d

## 网络长什么样

输入输出都是同样大小的图，既要把握全局，又要保留像素级细节。早期几乎都用 U-Net，见 [[segmentation]]：[[residual|残差]] 卷积块、少量注意力，加上左右跳接。时刻 $t$ 被编码成一组正弦值，注入每一层，因为“满屏噪声时该做的事”和“只剩毛刺时该做的事”完全不同，而它们共用一套权重。

2022 年底起，Transformer 逐渐接手，那是 DiT 的故事，见 [[text-to-image]]。

## 五年冷板凳

这个想法出自 2015 年。Jascha Sohl-Dickstein 有物理学背景，他从非平衡热力学借来一个事实：如果扩散的每一步足够小，倒过来的每一步也有同样简单的形式，都是高斯。论文很优雅，画出的图却比不过随后的 GAN，关注者寥寥。

2019 年，斯坦福的宋飏和 Stefano Ermon 从另一条路走到了同一个地方，他们学的是“概率密度往哪边升高”，见 [[score-flow-matching]]。2020 年 DDPM 在 CIFAR-10 上拿到 3.17 的 FID，终于和 GAN 平起平坐。2021 年，OpenAI 的 Dhariwal 和 Nichol 宣布在 ImageNet 上超过了 GAN。一年后，Stable Diffusion 让它走进了普通人的电脑。

:::history 物理学的回礼
[[hopfield-boltzmann|玻尔兹曼机]] 借用了平衡态统计物理，扩散模型借用了非平衡态。两代生成模型都从物理学家那里拿走了公式。如今扩散模型又被用回科学，去生成蛋白质结构和天气预报，见 [[protein-folding]] 与 [[ai-for-science]]。
:::

## 到底该让网络猜什么

猜噪声 $\epsilon$、猜原图 $x_0$、猜两者的某种组合 $v$，三者可以互相换算。数学上等价，实践中不等价，因为网络的误差会被不同的系数放大。看 $\hat x_0$ 的公式：分母是 $\sqrt{\bar\alpha_t}$，噪声极大时它接近 0，$\epsilon$ 上的一点误差就会被放大几十上百倍。所以高噪声处，$v$ 或 $x_0$ 更稳。

:::frontier 2025 年末的一次“回到原点”
黎天鸿与何恺明在《Back to Basics》里主张直接预测干净图像。理由是：自然图像只占像素空间里一片低维的薄层，噪声却充满整个空间，让容量有限的网络去输出噪声，是强人所难。他们用普通 ViT 直接在像素上切大块训练，ImageNet 256×256 的一组对照里，预测原图的 FID 是 8.62，预测噪声则崩到 372。这篇论文入选 CVPR 2026。这个悬殊出现在高维的大块像素上，换到压缩过的潜空间，噪声和速度预测一直用得好好的。
:::

到这里，模型会画图了，但它画什么由骰子决定。怎样让它听话？请看 [[guidance-control]]。怎样让它少走几步？请看 [[score-flow-matching]]。

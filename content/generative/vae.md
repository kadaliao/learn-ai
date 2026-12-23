---
tagline: '把每张脸变成地图上的一个地址，空白处住着从未存在的人'
takeaways:
  - 'VAE 把每个输入编码成一个分布 $\mathcal N(\mu,\sigma^2)$，再从中抽样解码，潜空间因此连续可走。'
  - '训练目标是 ELBO：重建得像，同时让编码分布不要离先验太远。'
  - '重参数化 $z=\mu+\sigma\epsilon$ 把随机性挪到旁边，梯度才能穿过抽样这一步。'
  - '高斯情形的 KL 有闭式解：$\tfrac12(\mu^2+\sigma^2-\ln\sigma^2-1)$。'
  - 'VQ-VAE 把潜变量换成离散编号；今天的文生图模型仍靠它这一族压缩图像。'
papers:
  - title: 'Auto-Encoding Variational Bayes'
    authors: Diederik P. Kingma, Max Welling
    year: 2013
    url: https://arxiv.org/abs/1312.6114
    note: VAE 原论文，ICLR 首届时间检验奖
  - title: 'Stochastic Backpropagation and Approximate Inference in Deep Generative Models'
    authors: Danilo Jimenez Rezende, Shakir Mohamed, Daan Wierstra
    year: 2014
    url: https://arxiv.org/abs/1401.4082
    note: 几乎同时独立提出相近方法
  - title: 'Neural Discrete Representation Learning'
    authors: Aäron van den Oord, Oriol Vinyals, Koray Kavukcuoglu
    year: 2017
    url: https://arxiv.org/abs/1711.00937
    note: VQ-VAE
---
先做个失败的实验。训练一个普通的[[representation-learning|自编码器]]：编码器把一张人脸压成两个数，解码器再从这两个数还原人脸。训练完，还原得挺好。

现在，在这个二维平面上随便点一个位置，让解码器画出来。多半是一团鬼影。

为什么？没有人告诉过它要好好利用这块平面。它把每张脸钉在某个孤立的点上，点与点之间是无人区。它学会了**存档**，没有学会**想象**。

2013 年底，阿姆斯特丹大学的 Diederik Kingma 和 Max Welling 用一个小改动填平了无人区。

## 改动：地址不再是点，而是一小团雾

编码器不再输出一个点，改为输出一个小小的高斯分布：中心 $\mu$ 和宽度 $\sigma$。解码器拿到的是从这团雾里随机抽的一个点 $z$。

同一张脸，这次抽到这里，下次抽到旁边，解码器都得还原出同一张脸。于是中心附近的一整片区域，都被迫变得有意义。两张脸的雾一旦重叠，重叠处就得画出介于两者之间的脸。

只有这条还不够。网络会偷懒：把每团雾缩成针尖，再彼此推得老远，又退回到普通自编码器。所以要加第二条规矩：**每团雾都不能离标准正态分布 $\mathcal N(0,1)$ 太远**。这样所有的雾被拢到原点周围，挤在一起，不留大片空白。

```flow
图像 x -> 编码器 | 输出 μ 和 σ -> 抽样 | z = μ + σε -> 解码器 | 从 z 画图 -> 重建图
```

生成新图时，把编码器扔掉，从 $\mathcal N(0,1)$ 里抽一个 $z$，交给解码器。

:::intuition 图书馆与地图
普通自编码器像随手堆放的仓库：每件东西都有编号，编号之间毫无规律。VAE 像城市地图：相似的店开在一条街上，沿街走过去，咖啡馆慢慢变成面包房。
:::

## 目标函数：两股力拔河

写成要最小化的损失：

$$
\mathcal L=\underbrace{-\mathbb E_{q(z\mid x)}\big[\log p(x\mid z)\big]}_{\text{重建误差}}+\underbrace{D_{\mathrm{KL}}\big(q(z\mid x)\,\Vert\,p(z)\big)}_{\text{离先验多远}}
$$

- $q(z\mid x)$ 是编码器给出的那团雾。
- $p(z)$ 是先验，取标准正态 $\mathcal N(0,I)$。
- $p(x\mid z)$ 是解码器：给定地址 $z$，原图出现的可能性。假设为高斯时，它就化为像素的平方误差。
- $\mathbb E$ 表示对抽样取平均，$D_{\mathrm{KL}}$ 是两个分布的差距，见 [[information-theory]]。

重建项希望雾又小又分开，好让每张图地址唯一。KL 项希望雾又大又重叠，什么信息都别留。训练就是在两者之间找平衡。

从信息的角度看更清楚：KL 项就是**这个地址平均用了多少信息量**。每多记一点细节，都要付通信费。

:::example 手算 KL
一维高斯对标准正态有闭式解：

$$
D_{\mathrm{KL}}=\tfrac12\left(\mu^2+\sigma^2-\ln\sigma^2-1\right)
$$

编码器输出 $\mu=1,\;\sigma=0.5$。代入：$\tfrac12(1+0.25-\ln0.25-1)=\tfrac12(0.25+1.386)\approx0.818$。

若 $\mu=0,\sigma=1$，结果是 0，说明这个维度完全照抄先验，对 $x$ 只字未提。
:::

:::deep 这个损失从哪来：ELBO
我们真正想要的是让数据的概率 $p(x)=\int p(x\mid z)p(z)\,dz$ 尽量大。这个积分要遍历所有 $z$，算不出来。

引入任意一个分布 $q(z\mid x)$，可以推出恒等式

$$
\log p(x)=\underbrace{\mathbb E_{q}\big[\log p(x\mid z)\big]-D_{\mathrm{KL}}\big(q(z\mid x)\Vert p(z)\big)}_{\text{ELBO}}+D_{\mathrm{KL}}\big(q(z\mid x)\Vert p(z\mid x)\big)
$$

最后一项是 $q$ 与真实后验 $p(z\mid x)$ 的差距，算不出来，但它一定不小于 0。所以前两项合起来是 $\log p(x)$ 的**下界**，叫证据下界（Evidence Lower BOund）。把下界往上推，就在间接地提高数据的概率，同时让 $q$ 靠近真实后验。

“变分”二字指的就是：用一族好算的 $q$ 去逼近算不出来的后验。
:::

## 重参数化：给随机性开个侧门

有个技术难题。“从 $\mathcal N(\mu,\sigma^2)$ 里抽一个数”是掷骰子，掷骰子没有导数。[[backprop|反向传播]] 走到这里就断了，编码器收不到任何信号。

解法漂亮得让人拍腿。先从固定的标准正态抽一个 $\epsilon$，再算

$$
z=\mu+\sigma\,\epsilon,\qquad \epsilon\sim\mathcal N(0,1)
$$

$z$ 的分布一点没变，但现在它是 $\mu$ 和 $\sigma$ 的普通函数，$\partial z/\partial\mu=1$，$\partial z/\partial\sigma=\epsilon$。随机性成了从侧门进来的一个输入，主路畅通了。

比如 $\mu=1,\sigma=0.5$，抽到 $\epsilon=-0.4$，则 $z=0.8$。如果解码器觉得 $z$ 应该大一点，梯度会告诉编码器：把 $\mu$ 调大；又因为 $\epsilon$ 是负的，把 $\sigma$ 调小。

```python
import torch

def vae_loss(x, encoder, decoder, beta=1.0):
    mu, logvar = encoder(x).chunk(2, dim=-1)       # 预测对数方差，保证方差为正
    eps = torch.randn_like(mu)
    z = mu + torch.exp(0.5 * logvar) * eps         # 重参数化
    recon = ((decoder(z) - x) ** 2).sum(-1)
    kl = 0.5 * (mu**2 + logvar.exp() - logvar - 1).sum(-1)
    return (recon + beta * kl).mean()
```

## 去潜空间里走一走

现在亲手感受一下。在下面的二维地图上慢慢拖动，看解码出来的形象怎样连续变化。留意三件事：两个形象之间的过渡是否自然；走到离原点很远、先验几乎不覆盖的地方会发生什么；中间有没有空洞。

:::lab latent-space

给一个小提醒：真实的图像 VAE 会用几十到几百维潜空间，二维只是为了让你看得见。维数低，挤在一起的东西就多，过渡也更容易出现突兀的跳变。

潜空间里的方向常常带有含义。把一批戴眼镜的脸的平均地址，减去不戴眼镜的平均地址，得到一个“眼镜方向”。沿着它走，任何人都会慢慢长出一副眼镜。这和 [[word-embeddings|词向量]] 的类比是同一种现象。

不过方向通常是搅在一起的，加眼镜的同时可能变老。2017 年的 **β-VAE** 在 KL 前乘一个大于 1 的系数 $\beta$，收紧信息预算，逼每个维度各管一件事，得到更**解耦**的表示。代价是重建更糊。后来的理论工作还指出，没有额外假设或监督，纯靠无监督数据无法保证解耦。

## 它为什么总是有点糊

VAE 生成的脸像隔着一层毛玻璃。常见的解释有两条。

其一，像素平方误差奖励“取平均”。如果同一个 $z$ 附近既可能是向左的发丝，也可能是向右的，误差最小的答案是两者的平均，也就是一片模糊。

其二，为了好算，$q$ 被限制成简单的高斯，和真实后验有差距，不同图片的雾互相重叠，解码器只好折中。

:::pitfall 后验坍缩
解码器太强时会出现相反的毛病。如果解码器本身是一个强大的 [[autoregressive|自回归模型]]，光靠前文就能猜出后文，它干脆不理会 $z$。KL 降到 0，看上去很美，潜变量却成了摆设。所以 **KL 接近 0 不是好消息**。常见对策是让 $\beta$ 从 0 慢慢升到 1，或者给 KL 设一个免费额度。
:::

## VQ-VAE：把地址变成编号

2017 年，van den Oord 等人把连续地址换成了离散的。准备一本有 512 个向量的**码本**（codebook），编码器的每个输出都替换成码本里最近的那个。于是一张图变成一张编号表，比如 $32\times32$ 个编号。

压缩了多少？编号有 512 种，每个 9 比特，$32\times32\times9=9216$ 比特。原图 $256\times256\times3$ 个字节是 1572864 比特，压到约 $1/171$。

“找最近的那个”同样不可导。这次的办法更粗暴：前向时替换，反向时假装没发生，把解码器端的梯度直接抄给编码器，叫**直通估计**（straight-through）。

编号的妙处在于，图像从此长得像文字。把编号序列交给自回归模型或 Transformer，就能“写”出图来。2021 年的第一代 DALL·E 走的就是这条路。

## 它老了，却无处不在

单独拿 VAE 画图的人已经不多，清晰度先后输给了 [[gan]] 和 [[diffusion]]。但它换了岗位，当起了地基：

- **图像压缩器。** Stable Diffusion 先用一个 VAE 把 $512\times512\times3$ 的图压成 $64\times64\times4$，扩散只在这个小空间里进行，见 [[text-to-image]]。它的 KL 权重极小，还加了感知损失和对抗损失，所以不糊。
- **思想源头。** 扩散模型可以看成一个有上千层潜变量、编码器固定为“加噪声”的 VAE，训练目标也从 ELBO 推出。
- **想象环境。** 早期的 [[world-models|世界模型]] 用 VAE 把游戏画面压成几十个数，智能体就在这些数字里练习。

:::history 迟到的奖章
2024 年，ICLR 首次颁发时间检验奖，得主正是这篇 2013 年底挂上 arXiv 的论文。Rezende、Mohamed 和 Wierstra 在几周后独立发表了几乎相同的想法。Kingma 另一篇家喻户晓的作品，是优化器 Adam，见 [[optimizers]]。
:::

糊的根源，部分在于“像不像”由像素误差来裁判。如果让另一个网络来当裁判呢？这个念头就是 [[gan|生成对抗网络]]。

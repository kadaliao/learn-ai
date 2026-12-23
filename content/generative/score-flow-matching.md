---
tagline: '给空间里每个点插一支箭头，噪声顺着箭头流成图像'
takeaways:
  - '分数是对数概率密度的梯度 $\nabla_x\log p(x)$，指向“更像真实数据”的方向。'
  - '噪声预测与分数只差一个系数：$s_\theta=-\epsilon_\theta/\sqrt{1-\bar\alpha_t}$。'
  - '扩散既可写成随机微分方程，也可写成与它边缘分布相同的常微分方程。'
  - '流匹配直接回归速度：$x_t=(1-t)x_0+t\,x_1$，目标是 $x_1-x_0$。'
  - '路径越直，需要的步数越少；一致性模型和 MeanFlow 则直接学跳跃。'
papers:
  - title: 'Generative Modeling by Estimating Gradients of the Data Distribution'
    authors: Yang Song, Stefano Ermon
    year: 2019
    url: https://arxiv.org/abs/1907.05600
    note: 分数匹配加多级噪声
  - title: 'Score-Based Generative Modeling through Stochastic Differential Equations'
    authors: Yang Song 等
    year: 2020
    url: https://arxiv.org/abs/2011.13456
    note: 用 SDE 与 ODE 统一两条路线
  - title: 'Flow Matching for Generative Modeling'
    authors: Yaron Lipman 等
    year: 2022
    url: https://arxiv.org/abs/2210.02747
    note: 流匹配
  - title: 'Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow'
    authors: Xingchao Liu, Chengyue Gong, Qiang Liu
    year: 2022
    url: https://arxiv.org/abs/2209.03003
    note: Rectified Flow 与 reflow
  - title: 'Mean Flows for One-step Generative Modeling'
    authors: Zhengyang Geng 等
    year: 2025
    url: https://arxiv.org/abs/2505.13447
    note: 学平均速度，从零训练单步生成
---
想象你被蒙上眼，扔在一片丘陵里。山顶是“像真照片”的地方，山谷是噪声。你不知道地图，也不知道海拔，但每踩一步，都有人告诉你脚下哪边是上坡。

顺着上坡走，你就能到山顶。**不需要知道山有多高，只需要知道坡朝哪边。**

这句话就是分数模型的核心。它和 [[diffusion|扩散模型]] 从两个方向挖隧道，最后在山腹里碰了头。

## 分数：只问方向，不问概率

设数据的概率密度是 $p(x)$。直接学 $p(x)$ 有个老大难：概率总和必须等于 1，要算这个归一化常数，就得遍历所有可能的图像。

换成学**分数**（score）：

$$
s(x)=\nabla_x\log p(x)
$$

$\nabla_x$ 是对 $x$ 求梯度。为什么它好学？设 $p(x)=\tilde p(x)/Z$，$Z$ 是那个讨厌的常数。取对数变成 $\log\tilde p(x)-\log Z$，再求导，常数项直接消失。

:::example 高斯分布的分数
$\mathcal N(\mu,\sigma^2)$ 的分数是 $-(x-\mu)/\sigma^2$。取 $\mu=2,\sigma=0.5$，站在 $x=3$ 处，分数是 $-1/0.25=-4$。负号说“往回走”，数字说“偏得越远，拉力越大”。
:::

有了分数就能抽样。**朗之万采样**每次沿分数走一小步，再加一点随机抖动。只走不抖，所有点会挤到山顶；加上抖动，点的分布才会停在 $p(x)$。

## 噪声预测，原来就是分数

问题来了：真实图像周围几乎全是空地，那里没有数据，分数学不到。2019 年，宋飏和 Ermon 的办法是给数据加各种强度的噪声。大噪声把山摊得很宽，远处也有坡；小噪声保留山顶的细节。采样时从大噪声一级级降下来。

这听起来就是扩散。算一下就知道真的是。给定 $x_0$，加噪后的 $x_t$ 服从均值 $\sqrt{\bar\alpha_t}x_0$、方差 $1-\bar\alpha_t$ 的高斯。套用上面的公式：

$$
\nabla_{x_t}\log p(x_t\mid x_0)=-\frac{x_t-\sqrt{\bar\alpha_t}\,x_0}{1-\bar\alpha_t}=-\frac{\epsilon}{\sqrt{1-\bar\alpha_t}}
$$

分数就是**噪声取反，再除以噪声的标准差**。对所有可能的 $x_0$ 取平均后，这个关系依然成立，所以 DDPM 里猜噪声的网络，一直在偷偷学分数。“去掉噪声”和“往高概率处走”是同一个动作。

## 一条随机的路，一条确定的路

2020 年底，宋飏等人把步长缩到无穷小，离散的加噪变成一个随机微分方程（SDE）。它有一个反向的 SDE，里面唯一未知的就是分数。学会分数，就能倒着走。

更妙的是，还存在一个**常微分方程**（ODE），没有随机项，却在每个时刻都有相同的概率分布，叫**概率流 ODE**。

:::intuition 一群蚂蚁与一条河
SDE 像一群乱跑的蚂蚁，每只的路线都不同，但整群的疏密按规律变化。ODE 像一条平稳的河，每滴水沿确定的流线走。任何时刻拍张俯视图，两者的疏密一模一样。
:::

DDPM 可以看成前者的离散版，DDIM 可以看成后者的离散版。ODE 还有额外的好处：可以用数值分析里成熟的求解器来加速；能反着走，把一张真图变回它对应的噪声；还能算出似然。

## 流匹配：别绕了，直接画箭头

既然最后要的就是一条把噪声送到数据的河，为什么还要先定义加噪、再推导反向？2022 年，好几个小组几乎同时提出：直接指定路线，让网络学每一点的流速。

最简单的路线是直线。这里换一套习惯记号：$x_0$ 是**噪声**，$x_1$ 是**数据**，$t$ 从 0 走到 1。

$$
x_t=(1-t)\,x_0+t\,x_1,\qquad \mathcal L=\mathbb E\,\big\lVert v_\theta(x_t,t)-(x_1-x_0)\big\rVert^2
$$

$v_\theta$ 是网络预测的速度，$x_1-x_0$ 是这条直线上的恒定速度。

例子：噪声 $x_0=-1$，数据 $x_1=3$，$t=0.25$ 时位于 $0.75\times(-1)+0.25\times3=0$，目标速度是 $4$。

:::pitfall 时间方向与下标会打架
不同论文的约定相反。DDPM 里 $x_0$ 是干净图，时间越大越脏；很多流匹配论文里 $x_0$ 是噪声，时间越大越干净。读代码第一件事，是确认 $t=0$ 是哪一头。装反了，模型会认真地把图像变成噪声。
:::

训练代码比扩散还短：

```python
import torch

def fm_loss(model, x1):                 # x1: 真实数据 [批量, 维度]
    x0 = torch.randn_like(x1)           # 噪声端
    t = torch.rand(x1.shape[0], 1)
    xt = (1 - t) * x0 + t * x1          # 直线上的一点
    return ((model(xt, t) - (x1 - x0)) ** 2).mean()

@torch.no_grad()
def sample(model, x, steps=20):         # 从噪声 x 出发
    for i in range(steps):
        t = torch.full((x.shape[0], 1), i / steps)
        x = x + model(x, t) / steps     # 欧拉法：沿箭头走一小步
    return x
```

## 训练用的是直线，走出来却是弯的

这里有个常被忽略的细节。训练时每对噪声与数据之间确实是直线，但许多条直线会在同一点**交叉**。

比如一条从 $-1$ 走到 $1$，另一条从 $1$ 走到 $-1$，$t=0.5$ 时都在 $0$，速度一个是 $2$，一个是 $-2$。网络在这点只能给一个答案，平方误差下最优的是平均值 $0$。河水不能对穿自己，于是真实流线会拐弯。

**Rectified Flow** 的补救叫 reflow：用训练好的模型从噪声生成一批图，把“这份噪声和它生成的图”重新配对，再训练一次。新的配对不怎么交叉，路径更直。路径完全笔直时，一步就能走完。

时间采样也有讲究。Stable Diffusion 3 的团队发现，多练中间时刻、少练两端，效果更好，因为中间最难。SD3 和 FLUX 都属于整流流这一族，见 [[text-to-image]]。

## 一步到位：从走路到跳跃

几十步仍嫌慢。少步生成的办法大致有三类。

| 思路 | 学什么 | 代表 |
|---|---|---|
| 一致性 | 轨迹上任何一点，都直接映射到同一个终点 | 一致性模型（2023）、LCM |
| 蒸馏 | 让一步的学生模仿多步老师的输出分布 | DMD、对抗蒸馏 |
| 平均速度 | 不学瞬时速度，学一段时间内的平均速度 | MeanFlow（2025） |

平均速度这个念头很直观。欧拉法用起点的瞬时速度走一大步，遇到弯道就冲出去。如果网络直接告诉你“从现在到终点，平均速度是多少”，乘上时间就到了，弯不弯都无所谓。

:::frontier 截至 2026 年
MeanFlow 不需要预训练老师，从零训练，在 ImageNet 256×256 上只跑一次网络就得到 3.43 的 FID。2026 年 1 月的 pixel MeanFlow 进一步去掉潜空间，直接在像素上单步生成，报告 FID 2.22。

这些都是按类别生成的标准考场。在文字控制的大模型上，一两步的结果往往还会损失一些多样性或细节，步数与画质的取舍仍在。
:::

流匹配不挑数据类型，只要是连续的量就行。机器人用它生成动作，见 [[vla]]；[[video-generation|视频]] 和声音也在用。它给出了一条干净的路，接下来的问题是，怎么让这条路通向我们**想要**的那张图？见 [[guidance-control]]。

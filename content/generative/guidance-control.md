---
tagline: '噪声里藏着千万张图，怎样伸手指一指，就让它只长出你要的那张'
takeaways:
  - 'CFG：$\hat\epsilon=\epsilon_{\varnothing}+w(\epsilon_c-\epsilon_{\varnothing})$，把“有条件”和“无条件”的差别放大 $w$ 倍。'
  - '$w$ 越大越听话，但多样性下降，过大还会过饱和、失真。'
  - 'ControlNet 复制一份编码器，用零卷积接回去，让轮廓、姿态、深度图来控制构图。'
  - 'LoRA 只训练几十 MB 的低秩增量，就能教会模型一种画风或一个人物。'
papers:
  - title: 'Classifier-Free Diffusion Guidance'
    authors: Jonathan Ho, Tim Salimans
    year: 2022
    url: https://arxiv.org/abs/2207.12598
    note: CFG
  - title: 'Adding Conditional Control to Text-to-Image Diffusion Models'
    authors: Lvmin Zhang, Anyi Rao, Maneesh Agrawala
    year: 2023
    url: https://arxiv.org/abs/2302.05543
    note: ControlNet
  - title: 'DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation'
    authors: Nataniel Ruiz 等
    year: 2022
    url: https://arxiv.org/abs/2208.12242
    note: 用几张照片教会模型一个特定对象
  - title: 'SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations'
    authors: Chenlin Meng 等
    year: 2021
    url: https://arxiv.org/abs/2108.01073
    note: 加一半噪声再去噪的编辑方法
---
把“一只戴红帽子的柯基，水彩画”交给早期的文字条件扩散模型，你大概会得到一只狗。帽子可能有，也可能没有。水彩？看运气。

模型并非没读懂。训练数据里，图片的说明文字常常残缺又含糊，它学会了对文字半信半疑。它给出的是“说明文字大概这样写的图”，你要的是“**格外**符合这句话的图”。

引导（guidance）就是把这份“格外”加进去的旋钮。

## 分类器引导：旁边站个指路人

[[score-flow-matching|分数]] 是对数概率的梯度，贝叶斯公式（见 [[probability]]）在这里变得很顺手。设 $c$ 是条件，比如“柯基”：

$$
\nabla_x\log p(x\mid c)=\nabla_x\log p(x)+\nabla_x\log p(c\mid x)
$$

左边是我们要的方向。右边第一项是普通扩散模型给的“往真实图像走”，第二项是“往更像柯基的方向走”，由一个图像分类器提供。

2021 年 OpenAI 用这个办法让扩散模型在 ImageNet 上超过了 GAN。他们还发现，把第二项乘上一个大于 1 的数，画质更好。

麻烦是得专门训练一个能看懂噪声图的分类器，而且它只认识固定的类别，听不懂句子。

## CFG：让模型和自己比

2022 年，Ho 和 Salimans 把分类器去掉了。他们的观察是：“有多像柯基”这个方向，用生成模型自己就能算出来，**有条件的预测减去无条件的预测**就是。

训练时动一点手脚：随机把约 10% 的样本的文字换成空白，同一个网络就学会了两种模式。生成时每一步跑两次，然后外推：

$$
\hat\epsilon=\epsilon_{\varnothing}+w\,(\epsilon_c-\epsilon_{\varnothing})
$$

- $\epsilon_{\varnothing}$ 是没有文字时预测的噪声。
- $\epsilon_c$ 是看着文字 $c$ 预测的噪声。
- $w$ 是引导强度。$w=0$ 不理文字，$w=1$ 是老实的条件生成，$w>1$ 是“再过分一点”。

:::example 一个像素的外推
$\epsilon_{\varnothing}=0.2$，$\epsilon_c=0.3$，$w=7.5$。

$\hat\epsilon=0.2+7.5\times0.1=0.95$。文字只让预测挪了 0.1，CFG 把这一步放大成 0.75。
:::

:::intuition 漫画家的手法
漫画家画你，会先想“普通人长什么样”，再找出你和普通人的差别，把差别夸大。鼻子略大，就画成很大。结果比照片更像“你”。夸大过了头，就成了怪物。
:::

这就是 $w$ 的两面。Stable Diffusion 早期版本常用 7 左右。再往上，颜色过饱和，对比刺眼，构图千篇一律。原因是外推出来的点已经离开了网络熟悉的区域。

:::pitfall 不同软件里的“引导强度”不能直接比
原论文的写法是 $(1+w)\epsilon_c-w\,\epsilon_{\varnothing}$，它的 $w=0$ 等于这里的 $w=1$。另外，有些模型（如开放权重的 FLUX.1 dev）把引导强度蒸馏进了网络，界面上的“3.5”是喂给网络的一个数字，并没有真的跑两次。照抄参数前先看清是哪一种。
:::

CFG 的账单是每步两次网络，时间翻倍。所以有了**引导蒸馏**：训练一个学生，直接输出外推后的结果，一次搞定。研究还发现，只在中间一段噪声水平上使用引导，画质和多样性反而更好，两头可以省掉。

“负面提示词”也是它的副产品：把 $\epsilon_{\varnothing}$ 换成“模糊、多余的手指”对应的预测，外推就会背离这些东西。

## ControlNet：文字说不清的，画给它看

“左手叉腰，右手指天，重心在右腿。”用文字描述姿势是一种折磨，给一张火柴人骨架图却只要一秒。

2023 年初，斯坦福的张吕敏等人提出 **ControlNet**。原模型花了巨资训练，不能弄坏，于是：

```flow
原网络 | 权重冻结，一动不动 -> 相加 | 两边汇合 -> 输出 | 听话的图
骨架、边缘、深度图 -> 编码器副本 | 可训练 -> 零卷积 | 初始全为 0 -> 相加
```

**零卷积**是点睛之笔：一层 1×1 卷积，权重和偏置都从 0 开始。训练第一步，副本的输出乘 0 等于没接，原模型的能力毫发无伤。之后控制信号像慢慢拧开的水龙头，一点点流进来。

权重全是 0，会不会永远学不动？不会。对 $y=wx$，$\partial y/\partial w=x$。只要输入 $x$ 不是 0，$w$ 就有梯度，走一步就离开 0 了。

这篇论文拿了 ICCV 2023 的马尔奖。同类的还有轻量的 T2I-Adapter，以及用图片当提示的 IP-Adapter。

## 教它认识你的猫：微调与 LoRA

提示词只能调用模型已经知道的东西。它不认识你家的猫。

**Textual Inversion**（2022）只学一个新的“词向量”，模型本身不动。**DreamBooth**（2022）用三到五张照片微调整个模型，把一个生僻词绑到你的猫身上，同时让它继续练习普通的猫，免得从此所有猫都长你家那样。

更流行的是 **LoRA**。它不改原权重 $W$，只学一个低秩的增量 $BA$，原理见 [[lora-peft]]。一个 $768\times768$ 的矩阵有 589824 个数；秩取 8 时，$B$ 和 $A$ 一共 $768\times8\times2=12288$ 个，只有 1/48。文件从几个 GB 缩到几十 MB，可以像贴纸一样随时贴上、撕下，还能把画风和人物两张贴纸叠着用。

社区里因此长出了成千上万个 LoRA。争议也随之而来：用某位在世画家的作品训练一个“同款画风”，往往既没有告知，也没有报酬。

## 改图：加一半噪声，再走回来

编辑的难处是**该变的变，不该变的别动**。

最简单的是 **SDEdit**：给原图加噪到中途，再带着新提示词去噪。加多少噪声叫“重绘强度”。加 30%，大轮廓还在，只改质感；加 80%，几乎是重画。粗糙的涂鸦能变成风景画，靠的就是它。

**局部重绘**（inpainting）只让遮罩内的区域参与生成，每一步都把遮罩外的部分换回原图对应的加噪版本。

再往后，编辑越来越像说话。InstructPix2Pix（2022 年底）能听懂“把天空换成黄昏”。它的训练数据是合成的：让语言模型写编辑指令，让图像模型生成前后两张图。

:::frontier 截至 2026 年 12 月
编辑已经并入主模型。2025 年的 FLUX.1 Kontext 把参考图和文字一起放进同一个序列里处理，谷歌俗称 Nano Banana 的图像模型和 OpenAI 的 GPT Image 系列都支持多轮对话式修改。2026 年 1 月的 FLUX.2 klein 用一个 40 亿参数的开放权重模型，同时做文生图和多参考图编辑。

ControlNet 式的精确控制仍有自己的位置：建筑师要的是严格贴合线稿，“差不多那个意思”是不够的。
:::

引导告诉我们怎样听话，还没说清一件事：文字究竟怎样变成网络能用的信号，一张大图又怎么算得动？下一站是 [[text-to-image]]。

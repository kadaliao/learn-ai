---
tagline: '一句话长成一幅画：把噪声、语言和一张压缩过的画布接到一起'
takeaways:
  - '潜空间扩散先用 VAE 把图压小约 48 倍，再在小画布上去噪，消费级显卡才跑得动。'
  - '文字经编码器变成一串向量，通过交叉注意力或与图像 token 拼接来指挥画面。'
  - 'DiT 用 Transformer 取代 U-Net，证明算力投入越多、FID 越低。'
  - 'SD3 与 FLUX 的共同配方：整流流、双流 Transformer、更强的文本编码器。'
  - '2025 年起，图像生成并入多模态大模型，文字渲染和对话式编辑进步明显。'
papers:
  - title: 'High-Resolution Image Synthesis with Latent Diffusion Models'
    authors: Robin Rombach 等
    year: 2021
    url: https://arxiv.org/abs/2112.10752
    note: 潜空间扩散，Stable Diffusion 的基础
  - title: 'Scalable Diffusion Models with Transformers'
    authors: William Peebles, Saining Xie
    year: 2022
    url: https://arxiv.org/abs/2212.09748
    note: DiT
  - title: 'Scaling Rectified Flow Transformers for High-Resolution Image Synthesis'
    authors: Patrick Esser 等
    year: 2024
    url: https://arxiv.org/abs/2403.03206
    note: Stable Diffusion 3 与 MMDiT
  - title: 'Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding'
    authors: Chitwan Saharia 等
    year: 2022
    url: https://arxiv.org/abs/2205.11487
    note: Imagen，说明强文本编码器的价值
---
2022 年 8 月 22 日，一个几 GB 的文件被放到网上。任何人下载它，在一块游戏显卡上敲一句英文，几秒后就能得到一幅从未存在过的画。

它叫 Stable Diffusion。此前几个月，DALL·E 2 和 Imagen 已经让人惊叹，但一个要排队申请，一个干脆不开放。这个文件的不同在于，它在**你的**电脑上。

让这件事成为可能的，是一个关于省钱的主意。

## 在小画布上画画

[[diffusion]] 要反复跑几十次网络，每次都处理整张图。$512\times512\times3$ 是 786432 个数字，太贵了。

可是这些数字大多在描述人眼不关心的细节：皮肤上某个像素比邻居亮 1 级。慕尼黑大学的 Rombach 等人把工作拆成两段：

```flow
训练第一段 | VAE 学会压缩与还原 -> 图 512×512×3 | 786432 个数 -> 潜变量 64×64×4 | 16384 个数 -> 还原 | 几乎看不出差别
```

[[vae|VAE]] 的编码器把图压到 $64\times64\times4$，正好是原来的 1/48。之后的扩散**全部在这张小画布上进行**，最后由解码器还原一次。语义和构图交给扩散，纹理交给解码器，各干各的强项。

这叫**潜空间扩散**（latent diffusion）。代价是 VAE 压掉的东西再也回不来。早期模型画远处的小脸和小字总是糊成一团，解码器要负一部分责任：8×8 个像素被挤进 4 个数字里。后来的模型把通道从 4 增加到 16，小字立刻清楚许多。

## 文字怎样指挥画面

句子先送进文本编码器，变成一串向量，每个 token 一个。接下来要让画布上的每个位置都能“读”这句话。

最初的办法是**交叉注意力**，机制见 [[attention]]：图像的每个位置发出查询 $Q$，文字提供键 $K$ 和值 $V$。画到帽子那一块时，它主要去读“红色”和“帽子”。

$$
\text{Attention}(Q_{\text{图}},K_{\text{文}},V_{\text{文}})=\operatorname{softmax}\!\left(\frac{Q_{\text{图}}K_{\text{文}}^\top}{\sqrt{d}}\right)V_{\text{文}}
$$

$d$ 是向量的维数，除以它的平方根是为了防止 softmax 过早饱和。

用谁来读句子也很要紧。Stable Diffusion 1 用 [[clip]] 的文本塔，它懂视觉概念，但对语序和关系不敏感，“红方块压着蓝球”和“蓝方块压着红球”在它眼里差不多。谷歌的 Imagen 改用纯文本训练的 T5，发现**加大文本编码器比加大图像网络更划算**。

再加上 [[guidance-control|CFG]] 放大文字的影响，一套能用的文生图系统就齐了。

:::pitfall “提示词写不好”很多时候怪数据
网上图片的说明常是“IMG_2041”或一句广告语。用这种数据训练，模型自然不听细节。DALL·E 3 的团队在 2023 年公开了他们的主要改进：用一个专门的模型给训练图**重写详细说明**。听话程度大涨，网络结构并不是重点。今天几乎所有主流模型都这么做。
:::

## DiT：把 U-Net 换成 Transformer

2022 年底，Peebles 和谢赛宁问：U-Net 真的必要吗？他们把潜变量切成小块当 token，像 [[vision-transformer|ViT]] 那样处理，叫 **DiT**（Diffusion Transformer）。

:::example 数一数 token
$256\times256$ 的图，潜变量是 $32\times32\times4$。块边长取 2，得到 $16\times16=256$ 个 token。

换成 $1024\times1024$，潜变量 $128\times128$，token 是 $64\times64=4096$ 个。边长 4 倍，token 16 倍，注意力的配对 256 倍。
:::

时刻 $t$ 和类别怎么告诉网络？他们比较了几种做法，胜出的是 **adaLN-Zero**：用 $t$ 和条件算出每层归一化的缩放和平移，再加一个初值为 0 的门控，让每个残差块一开始什么都不做。又是“从零开始”的智慧，和 ControlNet 的零卷积一样。

最重要的发现是一条规律：无论加深、加宽还是把块切小，只要**计算量增加，FID 就跟着下降**。最大的 DiT-XL/2 在 ImageNet 256×256 上达到 2.27。这等于说，图像生成也可以走 [[scaling-laws|缩放]] 的老路。作者之一 Peebles 随后去了 OpenAI，参与领导了 Sora。

## SD3 与 FLUX：今天的标准配方

2024 年 3 月的 Stable Diffusion 3 论文把几条线拧到一起：

- 训练目标换成整流流，路径更直，见 [[score-flow-matching]]。
- 架构换成 **MMDiT**：文字和图像各有一套权重，但在注意力里拼成一个长序列，**双向**交流。此前文字只能被读，现在画面也能反过来影响对文字的理解。
- 文本编码器一口气用三个：两个 CLIP 加一个 T5。

核心作者中的多位随后离开 Stability AI，创办了 Black Forest Labs，2024 年 8 月发布 120 亿参数的 **FLUX.1**。2025 年 11 月的 **FLUX.2** 把主干扩大到 320 亿参数，文本编码器换成一个 Mistral 的视觉语言模型，能同时参考多张图。

:::history 从牛油果扶手椅开始
2021 年 1 月的第一代 DALL·E 并不是扩散模型。它先把图变成离散编号，再像写文章一样 [[autoregressive|逐个预测]]。“牛油果形状的扶手椅”让大众第一次意识到，机器会组合它没见过的概念。四年后，自回归路线又回来了。
:::

## 另一条路：让语言模型自己画

拼装式系统有道缝：语言模型理解你的话，转写成一段提示词，再交给另一个模型画。中间丢的东西找不回来。你说“把刚才那只猫换个姿势”，画图的模型并不知道“刚才”。

2025 年 3 月，OpenAI 开放了 GPT-4o 的原生图像生成。它的系统说明把 GPT-4o 描述为自回归的全能模型。图像和文字在同一个网络里，共享上下文，于是它能写对招牌上的长句，能按对话一轮轮修改，也能用上世界知识：说“画出水循环的示意图”，不必逐一交代箭头指向。同年 8 月，谷歌的 Gemini 2.5 Flash Image（网友叫它 Nano Banana）以人物一致性出圈。

自回归也有代价：逐个生成 token 较慢，离散化会损失细节。不少研究因此做混合：语言模型规划语义，扩散头负责细节。更完整的讨论见 [[native-multimodal]]。

| | 扩散 / 流 | 自回归 / 原生多模态 |
|---|---|---|
| 生成方式 | 整幅画同时由糊变清 | 一段段写出图像 token |
| 长处 | 纹理、速度、开放生态 | 指令、文字、多轮编辑 |
| 短处 | 复杂关系和长文字 | 计算较重，细节可能受损 |

:::frontier 截至 2026 年 12 月
- **OpenAI**：4 月发布 ChatGPT Images 2.0（gpt-image-2），带“思考”模式，可先推理、查资料再画；11 月更新到 Images 2.6，支持动图。架构没有公开，外界说它是自回归或混合都属推测。
- **Black Forest Labs**：7 月公布 FLUX 3，把图像、视频、声音和动作预测放进同一个模型；10 月放出 56 亿参数、开放权重的 FLUX 3 Image Klein。
- **Midjourney**：仍以审美见长，全程闭源，几乎不谈技术细节。

在 Arena 文生图盲测榜 12 月 16 日的快照上，GPT Image 系列占据前四，微软、Meta 和谷歌的模型紧随其后。榜单每周都在变，它量的是人的偏好，和事实正确是两码事。
:::

## 怎么评价一张不存在的画

没有标准答案，只能从几个角度凑：

- **FID** 看整体分布像不像真图，对单张好坏没有意义。
- **CLIP 分数** 看图文是否相符，但 CLIP 自己分不清左右和数量，让它当裁判，等于请近视的人看视力表。
- **组合性测试**，如 GenEval，用检测器核对“三个苹果在桌子左边”。
- **盲测投票**，让人二选一，算 Elo 分。

最常翻车的仍是计数、空间关系、否定句（“没有大象的房间”往往会出现大象），以及长段文字。

## 谁的画，谁的脸

Stable Diffusion 的训练集来自 LAION-5B，约 58.5 亿对从网上抓取的图文，其中有大量受版权保护的作品。2023 年起，艺术家和 Getty Images 先后起诉。Getty 在英国的案子于 2025 年 11 月判决，法院驳回了次级版权侵权的主张，只在水印相关的商标问题上部分支持 Getty；2026 年 12 月，上诉法院驳回了 Getty 的上诉，理由有两条：法条里的“物品”必须是有形物，下载的权重不算；模型里也并没有存着那些照片。但法院始终没有裁断训练本身是否需要许可，因为 Getty 中途撤回了那部分主张。“训练是否算合理使用”，各国至今没有统一答案，见 [[governance]]。

另一面是滥用：伪造新闻图、未经同意的私密影像。各家用提示词过滤、输出检测、C2PA 元数据和隐形水印来应对，但开放权重的模型可以关掉这些护栏。

让一张图动起来，听着像多画几张。实际上难度完全换了量级，见 [[video-generation]]。

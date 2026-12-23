---
tagline: '四亿张图配四亿句话，机器第一次把“看见”和“说出”放进同一个空间'
takeaways:
  - 'CLIP 有两个编码器，一个读图，一个读文字，输出归一化后用点积比较，同一对图文的分数要最高。'
  - '损失是批内的对称分类题：$N$ 张图配 $N$ 句话，对角线是正确答案，其余 $N^2-N$ 个组合都是负例。'
  - '零样本分类就是把类别名写成句子，再看图片离哪句话最近，分类器的权重由文字编码器现场生成。'
  - '它擅长“图里有什么”，不擅长数量、左右、谁对谁做了什么，因为训练时很少需要分辨这些。'
  - 'SigLIP 把批内 softmax 换成逐对的二分类，去掉全局归一化，小批量也能训好。'
papers:
  - title: 'Learning Transferable Visual Models From Natural Language Supervision'
    authors: Alec Radford 等
    year: 2021
    url: 'https://arxiv.org/abs/2103.00020'
    note: CLIP 原论文，附录和局限一节写得格外坦诚
  - title: 'Sigmoid Loss for Language Image Pre-Training'
    authors: Xiaohua Zhai 等
    year: 2023
    url: 'https://arxiv.org/abs/2303.15343'
    note: SigLIP，用逐对的 sigmoid 损失代替批内 softmax
  - title: 'SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features'
    authors: Michael Tschannen 等
    year: 2025
    url: 'https://arxiv.org/abs/2502.14786'
    note: 加入描述生成、自蒸馏等目标，补强定位和稠密特征
  - title: 'When and why vision-language models behave like bags-of-words, and what to do about it?'
    authors: Mert Yuksekgonul 等
    year: 2022
    url: 'https://arxiv.org/abs/2210.01936'
    note: 用打乱词序的句子揭示对比模型不太在意语序
---
拿一个苹果，在上面贴张纸条，手写四个字母“iPod”。2021 年，OpenAI 的研究者把这张照片喂给自家的新模型 CLIP，它很有把握地说：这是一台 iPod。

这个错误很好笑，也很说明问题。一个传统的图像分类器不会犯这种错，因为它根本不识字。CLIP 会上当，恰恰是因为它把图像和文字放进了同一个空间，写着“iPod”的苹果，在那个空间里离“iPod”这个词真的很近。

## 从一千个格子到一句话

[[imagenet-moment|ImageNet 时代]]的分类器有固定的一千个输出。想让它认识第 1001 种东西，得重新找人标注，再重新训练。标签本身也很贫乏：“金毛犬”只是一个编号 207，模型不知道它和“拉布拉多”更像，和“灭火器”不像。

网页上却有海量现成的说明：图片旁边的标题、替代文字、介绍。OpenAI 收集了 4 亿对图文，数据集叫 WIT（WebImageText）。接下来的问题是，用什么任务来学？

最直接的想法是让模型看图写出原文。他们试了，太慢。同一张狗的照片，原文可能是“我家豆豆三岁生日”，逐字预测它是强人所难。团队改成一道更容易的题：**给你一批图和一批文字，把它们配对**。论文报告，要达到同样的零样本准确率，把逐字生成换成只猜用了哪些词，效率提高约 3 倍；再换成配对，又提高约 4 倍。

## 两座塔，一个空间

CLIP（Contrastive Language–Image Pre-training）的结构简单得可以画在餐巾纸上：

```flow
图片 | 切成 14×14 像素的块 -> 图像编码器 | ViT 或 ResNet -> 图像向量 | 投影并归一化
文字 | 分词 -> 文字编码器 | Transformer -> 文字向量 | 投影并归一化
```

图像一侧常用 [[vision-transformer|视觉 Transformer]]：图片被切成小块，每块变成一个 token，最后汇总成一个向量。文字一侧也汇总成一个向量。两边各乘一个投影矩阵，落进维度相同的空间，再除以自己的长度，变成单位向量。

单位向量的点积就是余弦相似度。于是“这张图和这句话配不配”变成了一次点积。

:::intuition 一场盲配的舞会
$N$ 张图和 $N$ 句话走进舞厅，每人戴着一枚写有坐标的徽章。规则是：原配的坐标要靠近，非原配的要远离。没人规定“狗”该站在哪个角落，但为了同时满足几亿对约束，狗的照片和狗的句子只好都往一处走，猫站在不远处，发票站得很远。
:::

## 对比损失：批里的每个人都是干扰项

设批量为 $N$，第 $i$ 张图的向量是 $v_i$，第 $j$ 句话的向量是 $t_j$。图找文的损失是：

$$
\mathcal{L}_{\text{图→文}} = -\frac{1}{N}\sum_{i=1}^{N} \log \frac{\exp(v_i\cdot t_i/\tau)}{\sum_{j=1}^{N}\exp(v_i\cdot t_j/\tau)}
$$

这就是 InfoNCE 损失，也就是一道 $N$ 选 1 的 [[logistic-regression|softmax]] 分类题，正确答案在对角线上。再反过来算一遍文找图，两者取平均。

$\tau$ 是温度。为什么需要它？余弦相似度只能落在 $-1$ 到 $1$ 之间，直接放进 softmax，差距会被抹平。

:::example 温度到底改变了什么
某张图与三句话的相似度是 0.30（原配）、0.25、0.10。

- $1/\tau=1$：概率约为 0.36、0.34、0.30，几乎在瞎猜，梯度也分不清该推谁。
- $1/\tau=20$：约为 0.72、0.27、0.01。
- $1/\tau=100$：约为 0.993、0.007、0.000。

放大倍数越高，损失越盯着那个最像的干扰项。CLIP 让 $\tau$ 自己学，同时把放大倍数限制在 100 以内，防止训练失稳。
:::

负例从哪来？就来自同一个批次。批量 4 时，瞎猜的损失是 $\ln 4\approx1.39$；CLIP 用的批量是 32768，瞎猜的损失约 10.4。批越大，题目越难，学到的区分越细。代价是全部显卡要互相交换向量，才能凑出完整的相似度矩阵。

## 不训练就能分类

训练完成后，有趣的事来了。要区分猫、狗、飞机，不需要一张标注图，只要写三句话：

```python
import numpy as np

def zero_shot(image_vec, class_names, encode_text, scale=100.0):
    prompts = [f"a photo of a {c}" for c in class_names]
    T = np.stack([encode_text(p) for p in prompts])   # 每行一个类别向量
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    v = image_vec / np.linalg.norm(image_vec)
    logits = scale * (T @ v)                          # 文字向量充当分类器权重
    p = np.exp(logits - logits.max())
    return p / p.sum()
```

注意矩阵 `T`。它的位置，正好是传统分类器最后一层权重的位置。CLIP 把“写一句话”变成了“造一个分类器”。

为什么写 “a photo of a dog” 而不是只写 “dog”？因为训练时见到的多是句子，单个词少见，而且有歧义：crane 可以是鹤，也可以是起重机。论文里加上这个模板让 ImageNet 准确率提高 1.3 个百分点，再把 80 种模板的向量平均，又提高 3.5 个百分点。这大概是最早一批系统的 [[prompt-engineering|提示工程]] 数据。

最大的 CLIP 模型零样本在 ImageNet 上达到 76.2%，与当年用 128 万张标注图训练出来的 ResNet-50 持平。更重要的是，换成素描、漫画、奇怪角度的照片，ResNet-50 的成绩大跌，CLIP 稳得多。

## 它看不懂什么

:::pitfall “CLIP 理解了图片的内容”
它理解的更像一袋词。把“马在吃草”改成“草在吃马”，两句话的得分常常差不多。原因在训练题本身：同一批里很少同时出现这两句，光靠“有马、有草”就足以选对原配，模型没有动力去学语序。
:::

几类稳定的短板：

- **组合关系**：红方块在蓝球左边，还是蓝方块在红球左边？
- **数数**：五个苹果和六个苹果。
- **细粒度**：飞机型号、花的品种，除非网页描述里常常提到。
- **不常见的任务**：论文自己指出，CLIP 在手写数字 MNIST 上只有 88%，输给了直接用像素做的逻辑回归，因为网页图片里几乎没有那样的数字。

还有数据带来的偏见。网页怎样描述人，模型就怎样联想人，原论文专门用一节测试了它对不同人群的错误归类，见 [[fairness-privacy]]。

补救思路很直接：给批次里加“难负例”，比如把说明里的词序打乱当错误答案。模型会进步，但也可能只学会识别被打乱的句子，而非真正理解关系，所以要用没见过的改法来测。

## SigLIP：把选择题改成判断题

softmax 的分母要看遍整批，显卡之间必须交换所有相似度。2023 年 Google 的 SigLIP 换了个问法：不问“这 $N$ 句里哪句是原配”，只问每一对“你们是不是原配”。

$$
\mathcal{L} = -\frac{1}{N}\sum_{i,j}\log \sigma\big(z_{ij}(\alpha\, v_i\cdot t_j + b)\big)
$$

$z_{ij}$ 在原配时取 $+1$，否则取 $-1$，$\sigma$ 是 sigmoid，$\alpha$ 是可学习的放大倍数。每一对各算各的，不需要全局归一化。

偏置 $b$ 初始化为 $-10$，这个细节很有意思。批里绝大多数配对都是负例，如果一开始对每对都报五五开，损失会被负例淹没。先让模型默认说“不是”，训练才平稳。

| | CLIP | SigLIP |
|---|---|---|
| 问题形式 | $N$ 选 1 | 每对判断是否匹配 |
| 归一化 | 要看整行整列 | 不需要 |
| 对大批量的依赖 | 强 | 较弱 |

:::frontier 它成了别人的眼睛
今天很少有人单独用 CLIP 做分类，但它的后代到处都是。Stable Diffusion 用它的文字编码器读提示词，见 [[text-to-image]]。许多 [[vlm|视觉语言模型]] 直接拿 CLIP 或 SigLIP 的图像编码器当眼睛。2025 年的 SigLIP 2 加入了描述生成与自蒸馏目标，改善定位和稠密特征，补的正是“一张图只剩一个向量”丢掉的那些空间信息。
:::

CLIP 能告诉你图和话配不配，但它不会开口。要让模型看着图回答“这张发票的税额是多少”，还得把眼睛接到一张会说话的嘴上，那是 [[vlm]] 的故事。

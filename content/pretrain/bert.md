---
tagline: '把句子挖几个洞，让模型看着左右两边填空：2018 年，机器阅读开了窍'
takeaways:
  - 'BERT 只用 Transformer 编码器，每个词同时看左右两边。'
  - '掩码语言模型：选中 15% 的 token，其中 80% 换成 [MASK]，10% 换成随机词，10% 不动。'
  - '“预训练 + 微调”：先在海量无标注文本上学通识，再用几千条标注学具体任务。'
  - 'RoBERTa 说明原版没练够：去掉下一句预测，多喂数据、动态掩码，成绩大涨。'
  - 'BERT 不擅长写作，但在分类、检索、排序里又快又便宜，至今仍在大量服役。'
papers:
  - title: 'BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding'
    authors: Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova
    year: 2018
    url: 'https://arxiv.org/abs/1810.04805'
    note: BERT 原始论文
  - title: 'Deep contextualized word representations'
    authors: Matthew E. Peters et al.
    year: 2018
    url: 'https://arxiv.org/abs/1802.05365'
    note: ELMo，随语境变化的词向量
  - title: 'RoBERTa: A Robustly Optimized BERT Pretraining Approach'
    authors: Yinhan Liu et al.
    year: 2019
    url: 'https://arxiv.org/abs/1907.11692'
    note: 不改结构，只把训练做到位
  - title: 'Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder'
    authors: Benjamin Warner et al.
    year: 2024
    url: 'https://arxiv.org/abs/2412.13663'
    note: ModernBERT，用六年间的新零件重做编码器
---
“他走进 ___，取了两千块钱。”

空格里填什么？银行，或者取款机。注意你是怎么知道的：线索在**后半句**。只看“他走进”，你可能会猜教室、森林、死胡同。

小学语文的完形填空，成了 2018 年自然语言处理最成功的训练方法。那年 10 月，谷歌的雅各布·德夫林（Jacob Devlin）等人发布了 BERT，在 11 项任务上刷新纪录。一年之后，谷歌宣布把它用进搜索，影响约十分之一的美国英文查询。

## 一个词，应该有很多张脸

[[word-embeddings|词向量]] 给每个词发一张固定的证件照，“苹果发布会”和“苹果很甜”里的“苹果”长得一样。

2018 年初，艾伦人工智能研究所的 ELMo 迈出一步。它用双向 [[lstm|LSTM]] 把整句话读一遍，再取每个词处的隐状态当作向量。同一个词在不同句子里，向量就不同了，这叫**语境化表示**（contextualized representation）。

但 ELMo 的“双向”是拼出来的：一个网络从左往右读，另一个从右往左读，各读各的，最后并在一起。读到中间时，没有任何一层真正同时看见左右两边。

## 双向有个陷阱

用 [[transformer]] 的编码器，每个词本来就能看到全句，双向轻而易举。可是训练目标怎么定？

[[language-modeling|语言模型]] 的老目标是“猜下一个词”。如果每个词都能看到右边，下一个词就摆在眼前，答案被泄露了。GPT 的选择是戴上眼罩，只看左边。

BERT 的选择是保留双向，把答案**挖掉**。这就是**掩码语言模型**（Masked Language Model，MLM）：随机挑出 15% 的 token，让模型根据两边的上下文把它们猜回来，只在这些位置计算损失。

为什么是 15%？挖得太少，每句话只能练一两道题，浪费计算；挖得太多，剩下的线索不够猜。

## 80、10、10 的小心思

被选中的 token 并不都换成 `[MASK]`：

- 80% 换成 `[MASK]`：他走进 `[MASK]`，取了两千块钱。
- 10% 换成随机词：他走进 **香蕉**，取了两千块钱。
- 10% 保持原样：他走进 **银行**，取了两千块钱。

三种情况都要预测原来的词。

:::example 算一算一段文字练几道题
一段 200 个 token 的文字，选中 15%，也就是 30 个。其中约 24 个变成 `[MASK]`，3 个变成随机词，3 个不动。

模型在这 30 个位置上算损失，其余 170 个位置只提供线索。对比之下，GPT 在同一段文字上每个位置都是一道题，一次能练近 200 道。这是 MLM 的一笔隐性成本。
:::

为什么要这么绕？实际使用时，句子里根本没有 `[MASK]`。如果训练时只在看到 `[MASK]` 的地方动脑筋，模型就会对正常的词敷衍了事。混进随机词和原词，它不知道哪个位置会被考，只好对每个词都认真理解。

BERT 还配了第二个任务，**下一句预测**（Next Sentence Prediction，NSP）：给两句话，判断后一句是不是真的紧跟着前一句。后来发现这个任务太容易，用处不大。

## 先上通识课，再学专业

BERT 的输入开头有个特殊的 `[CLS]`，两句话之间用 `[SEP]` 隔开。[[tokenization|分词]] 用的是约三万个词的 WordPiece。

```flow
无标注文本 | 图书与维基百科，约 33 亿词 -> 预训练 | 完形填空 -> 通用模型 | 1.1 亿参数 -> 微调 | 几千条标注 -> 专用模型 | 情感、问答、实体识别
```

微调（fine-tuning）时，在顶上接一个小小的分类层，用标注数据把整个网络轻轻再练几轮。判断影评好坏，就取 `[CLS]` 位置的向量去分类；找人名地名，就给每个词分类；做阅读理解，就预测答案的起点和终点。

这套范式改变了行业的工作方式。以前每个任务都要设计专门的网络，从零训练，数据少就没辙。现在大家共用一个底座，标注几千条就能得到像样的结果。这正是 [[representation-learning|表征学习]] 盼了多年的场面，图像界的 [[imagenet-moment|ImageNet 预训练]] 终于在语言里有了对应物。

| | BERT-Base | BERT-Large |
|---|---|---|
| 层数 | 12 | 24 |
| 向量维度 | 768 | 1024 |
| 注意力头 | 12 | 16 |
| 参数量 | 1.1 亿 | 3.4 亿 |

:::history 芝麻街住满了人
ELMo 是《芝麻街》里的红毛怪，BERT 是他的邻居伯特。之后研究者玩上了瘾，陆续冒出 ERNIE、Big Bird、Grover、KERMIT。名字好笑，竞争是真的：GLUE 榜单 2018 年推出，一年左右就被模型追过了人类基线，只好再出一份更难的 SuperGLUE。
:::

## RoBERTa：不是模型不行，是没练够

2019 年，Facebook 的研究者复现 BERT 时起了疑心：它是不是根本没训练充分？他们不改结构，只改做法：

- 去掉下一句预测。
- 每次读到同一句话，都重新随机挖洞（动态掩码），不再重复同一套题。
- 批次更大，训练更久，数据从约 16 GB 增加到 160 GB。

结果 RoBERTa 追平或超过了当时几个号称改进了方法的后来者。这个教训很值钱：比较两个方法之前，先确认两边都练到位了。

另一条思路来自 ELECTRA（2020）。它让小模型把某些词替换成似是而非的假词，大模型逐个判断每个词是真是假。这样每个位置都是题目，不再只有 15%，同样的算力学得更多。

:::pitfall “BERT 就是小一号的 GPT”
两者都是 Transformer，训练目标和用法却不同。BERT 双向，擅长把已有的文字读透，给出一个判断或向量；它没有自然的“从左往右写”的办法。[[gpt-series|GPT]] 单向，天生会续写。让 BERT 写文章，就像让人用填空的方式写小说。
:::

## 为什么聊天的是 GPT，不是 BERT

2018 到 2020 年，BERT 一系在榜单上更风光。后来风向变了，原因有好几层：

- 生成能包办理解。分类可以写成“这条评论是正面还是负面？答：”，理解任务却包办不了写作。
- 单向模型每个位置都在学习，训练信号更密。
- [[gpt-series|GPT-3]] 展示了不用微调、只靠提示就能做新任务，省掉了标注和训练。

但“BERT 过时了”并不准确。垃圾评论过滤、商品分类、搜索里的 [[sentence-embeddings|向量召回与重排]]，每天要处理数以亿计的短文本。这些活不需要写一个字，用 1 亿参数的编码器，比叫醒一个千亿参数的大模型便宜几个数量级。

:::frontier 编码器的翻新
2024 年底的 ModernBERT 把六年间积累的零件都装了上去：旋转位置编码、GeGLU、FlashAttention，用 2 万亿 token 训练，上下文从 512 扩到 8192。2025 年又有 NeoBERT、多语言的 mmBERT（3 万亿 token，覆盖 1800 多种语言），还有 Ettin，用同样的配方成对训练编码器和解码器，让两条路线可以公平比较。[[rag|检索增强]] 的兴起，给了编码器一份稳定的新工作。
:::

自己动手填个空，只要几行：

```python
from transformers import pipeline
fill = pipeline('fill-mask', model='bert-base-chinese')
for r in fill('他走进[MASK]行，取了两千块钱。')[:3]:
    print(r['token_str'], round(r['score'], 3))   # 看它把多少概率给了“银”
```

完形填空还留下一份更远的遗产。把“挖掉一部分，让模型补回来”搬到图像上，就有了掩码自编码器，见 [[self-supervised-vision]]；把它推到极端，从全是洞的句子开始一步步填满，就成了 [[diffusion-llm|扩散语言模型]]。

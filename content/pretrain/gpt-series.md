---
tagline: '同一个简单目标，一次次放大：从写不通顺的续写机，到会听指令的助手'
takeaways:
  - 'GPT 只用带因果掩码的 Transformer 解码器，目标始终是预测下一个 token。'
  - '三代的主线：GPT-1 预训练加微调，GPT-2 零样本，GPT-3 少样本提示。'
  - '参数从 1.17 亿到 15 亿再到 1750 亿，结构几乎没变，变的是规模和数据。'
  - '预训练得到的是续写机；变成助手，还要靠指令微调和人类反馈。'
  - 'GPT-4 之后，进步来自更多方向：多模态、推理训练、工具使用，公开的细节却越来越少。'
papers:
  - title: 'Improving Language Understanding by Generative Pre-Training'
    authors: Alec Radford, Karthik Narasimhan, Tim Salimans, Ilya Sutskever
    year: 2018
    url: 'https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf'
    note: GPT-1
  - title: 'Language Models are Unsupervised Multitask Learners'
    authors: Alec Radford et al.
    year: 2019
    url: 'https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf'
    note: GPT-2，提出零样本做任务
  - title: 'Language Models are Few-Shot Learners'
    authors: Tom B. Brown et al.
    year: 2020
    url: 'https://arxiv.org/abs/2005.14165'
    note: GPT-3，系统展示上下文学习
  - title: 'GPT-4 Technical Report'
    authors: OpenAI
    year: 2023
    url: 'https://arxiv.org/abs/2303.08774'
    note: 报告了能力与安全测试，未公开结构和训练细节
---
2017 年，OpenAI 的亚历克·拉德福德（Alec Radford）等人训练了一个网络，任务是逐字符预测亚马逊的商品评论。训练完，他们在四千多个神经元里发现一个怪家伙：好评时它亮，差评时它暗。没有人教过它什么叫情感。为了猜准下一个字母，网络自己发明了“这人高不高兴”这个概念。

拉德福德抓住了这条线索：如果猜得更多、更准，还会冒出什么？

接下来几年，他和同事们把同一件事反复放大。这就是 GPT，生成式预训练 Transformer（Generative Pre-trained Transformer）。

## 一条固执的路线

GPT 的结构一句话说得完：把 [[transformer]] 的解码器单独拿出来，去掉交叉注意力，叠很多层，戴上因果掩码，预测下一个 [[tokenization|token]]。

$$
\mathcal L=-\frac1n\sum_{t=1}^{n}\log P_\theta(x_t\mid x_{<t})
$$

这种一个接一个、每次以前文为条件的生成方式叫**自回归**（autoregressive），见 [[autoregressive]]。

2018 年 10 月问世的 [[bert|BERT]] 选了双向填空，理解类榜单几乎全归了它。GPT 只能看左边，做阅读理解天生吃亏。OpenAI 没有改道。他们赌的是：续写才是更通用的任务，因为几乎任何问题都能写成一段等着被续完的文字。

## GPT-1：先读书，再学手艺

2018 年 6 月，GPT-1 登场：12 层，1.17 亿参数，读了七千多本未出版的书（BooksCorpus）。

它的卖点不是写作，而是**预训练加微调**：先用无标注的书学会语言，再用少量标注数据微调到具体任务，在 12 项任务中的 9 项上超过了当时的最好成绩。几个月后 BERT 用同样的套路、更大的模型和双向结构，抢走了风头。

## GPT-2：任务描述就藏在文字里

2019 年 2 月的 GPT-2 把参数加到 15 亿，数据换成约 40 GB 的网页，来源很取巧：Reddit 上得到至少 3 个 karma 的帖子里的外链。

它提出了一个大胆的问题：能不能连微调都省掉？网页里本来就有“法语原文……英文意思是……”，有问答，有文章加一句 “TL;DR”（太长不看）和摘要。要把这些续好，模型就得顺便学会翻译、问答、摘要。于是在文章后面加上 “TL;DR:”，它真的会写摘要。这叫**零样本**（zero-shot）。

成绩说实话很一般，摘要只比随便挑三句话强一点。真正引爆舆论的是一篇关于安第斯山谷里会说英语的独角兽的假新闻，续写得有模有样。OpenAI 以担心滥用为由，分阶段放出模型，到当年 11 月才公开完整版。有人称赞谨慎，也有人批评这是营销。

## GPT-3：给几个例子就够

2020 年 5 月，GPT-3 把参数推到 1750 亿，是 GPT-2 的一百多倍，训练用了约 3000 亿 token。结构仍是老样子，只在注意力里加了些稀疏模式。

论文标题点明了主角：《语言模型是少样本学习者》。你把任务写进提示里，附上几个例子：

:::example 不改一个参数，学会新任务
> 把词语改成反义词。
> 高 → 矮
> 快 → 慢
> 明亮 →

模型续写“昏暗”。没有训练，没有梯度，权重一个数都没动。换几行例子，它又去做别的任务了。

按照提示里例子的个数，分别叫零样本、单样本、少样本。模型越大，例子带来的提升也越明显。原理见 [[in-context-learning]]。
:::

它还会一点算术。少样本下，两位数加法几乎全对，三位数约八成正确，四位数掉到四分之一左右，五位数不到一成。有进步，也有清楚的边界。

| | GPT-1 | GPT-2 | GPT-3 |
|---|---|---|---|
| 时间 | 2018 年 6 月 | 2019 年 2 月 | 2020 年 5 月 |
| 参数 | 1.17 亿 | 15 亿 | 1750 亿 |
| 上下文 | 512 | 1024 | 2048 |
| 关键词 | 微调 | 零样本 | 少样本 |

光是存下 GPT-3 的权重，按每个参数 2 字节算，就要 $1750\text{亿}\times2=3500$ 亿字节，即 350 GB，当时没有一块显卡装得下。训练它的底气来自同年发表的 [[scaling-laws|缩放定律]]：OpenAI 的研究者发现，损失随规模下降的曲线平滑得可以提前预测。

## 续写机还不是助手

给原始的 GPT-3 输入：“请解释一下重力。”它可能续写：“请解释一下磁力。请解释一下摩擦力。”

它没坏。它见过很多试卷，试卷上一道题后面往往是另一道题。预训练模型的目标是**像语料**，不是**有帮助**。

:::pitfall “ChatGPT 就是 GPT-3 套了个聊天框”
中间隔着关键的一步。2022 年初的 InstructGPT 用 [[instruction-tuning|指令微调]] 和 [[rlhf|人类反馈强化学习]] 改造 GPT-3。标注者更喜欢 13 亿参数的 InstructGPT，胜过 1750 亿参数的原版 GPT-3。同年 11 月 30 日的 ChatGPT 沿用了这套方法，起点是更新的 GPT-3.5 系列。故事的后半段见 [[chatgpt-moment]]。
:::

:::intuition 图书馆与图书管理员
预训练像让一个人读完整座图书馆，他满腹经纶，却不知道你想要什么，只会接着你的话往下背。后续的训练教他当管理员：听懂问题，给出答案，不知道就说不知道。
:::

用几行代码就能感受原始续写机的脾气：

```python
from transformers import pipeline
gen = pipeline('text-generation', model='gpt2')   # 2019 年的小号 GPT-2，1.24 亿参数
out = gen('Please explain gravity.', max_new_tokens=30, do_sample=True)
print(out[0]['generated_text'])                   # 多半在接话，不是在回答
```

## GPT-4 之后：规模不再是唯一的主角

2023 年 3 月的 GPT-4 能看图，模拟律师资格考试的成绩被报告为约前 10%（后来有研究者认为这个百分位偏高）。它的技术报告明说不公开参数量、结构、数据和训练方法。从此 GPT 的内部细节，外界基本靠猜。

此后进步分成了几股：

- **感官变多**：2024 年 5 月的 GPT-4o 把文字、图像、声音放进同一个模型，见 [[native-multimodal]]。
- **学会先想再答**：2024 年 9 月的 o1 用强化学习训练长思维链，开启了 [[reasoning-models|推理模型]] 路线。
- **规模仍在走**：2025 年 2 月的 GPT-4.5 主打更大的预训练，评价分化，不少人觉得提升对不起价格。
- **合流**：2025 年 8 月的 GPT-5 由系统自动决定快答还是深想。同月 OpenAI 还放出了开放权重的 gpt-oss，这是 GPT-2 之后它首次开放语言模型权重。

:::frontier 2026 年的 GPT
版本更新越来越密。4 月发布的 GPT-5.5，据媒体报道是 GPT-4.5 之后首个完整重新预训练的底座。9 月 3 日，OpenAI 先推出 GPT-6 Astra，10 月再把 GPT-6 系列推给全体 ChatGPT 用户。公司称“AGI 时代”已经到来，这个说法争议很大，见 [[agi-debate]]。各家模型的对照见 [[model-landscape]]。
:::

回头看，这条路线最惊人的地方是它有多么单调：目标函数 2018 年就写好了，之后主要在放大，再在末端教它怎么跟人打交道。很多聪明的专用结构，在这种单调面前败下阵来，这正是 [[bitter-lesson|苦涩的教训]] 说的事。

可是放大要花真金白银。下一次训练该加参数，还是加数据？在烧掉几千万美元之前，能不能先算出来？

---
tagline: '模型从没见过字母，它看到的是一块块积木；很多怪毛病都出在切积木的刀上'
takeaways:
  - '分词把文字切成 token 并换成编号，词表大小与序列长度此消彼长。'
  - 'BPE 从单个字符或字节出发，反复合并最常见的相邻对，直到词表够大。'
  - '以字节为起点就不存在“没见过的字”，代价是冷门文字会被切得很碎。'
  - '数不清 strawberry 里有几个 r，一大原因是模型看到的是编号，不是字母。'
  - 'token 数决定账单和上下文占用，同样的意思在不同语言里价格不同。'
papers:
  - title: 'Neural Machine Translation of Rare Words with Subword Units'
    authors: Rico Sennrich, Barry Haddow, Alexandra Birch
    year: 2016
    url: 'https://arxiv.org/abs/1508.07909'
    note: 把 1994 年的压缩算法 BPE 引入神经网络分词
  - title: 'SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing'
    authors: Taku Kudo, John Richardson
    year: 2018
    url: 'https://arxiv.org/abs/1808.06226'
    note: 不依赖空格的分词工具，对中文、日文尤其友好
  - title: 'Language Model Tokenizers Introduce Unfairness Between Languages'
    authors: Aleksandar Petrov et al.
    year: 2023
    url: 'https://arxiv.org/abs/2305.15425'
    note: 量化同一句话在不同语言里的 token 数差距
  - title: 'Byte Latent Transformer: Patches Scale Better Than Tokens'
    authors: Artidoro Pagnoni et al.
    year: 2024
    url: 'https://arxiv.org/abs/2412.09871'
    note: 按熵动态切分字节的无分词器模型（BLT）
---
“strawberry 里有几个字母 r？”

2024 年，这个幼儿园级别的问题让好几个顶级大模型栽了跟头，它们自信地回答：两个。同一批模型能写诗、改代码、解微积分。

模型不笨，它只是**从来没看见过字母**。送到它眼前的不是 s-t-r-a-w-b-e-r-r-y，而是几个编号。GPT-4 的分词器会把这个词切成 `str`、`aw`、`berry` 三块，每块换成一个整数（前面带空格时，整个词干脆只是一个编号）。问它有几个 r，等于拿三张身份证号，问你三个人的名字里共有几个撇。

## 按词切，按字切，都不对

[[language-modeling|语言模型]] 要从一个词表里挑下一个单元。单元该多大？

- **整词**：“猫”“running”各占一格。词表轻松上百万，还总有没见过的新词，只能记作 `<unk>`。人名、网址、错别字全军覆没。
- **单个字符**：词表小，什么都能写。可是一篇文章变得极长，而 [[transformer|注意力]] 的开销随长度平方增长，模型还得花大量力气把字母拼成词。

折中方案叫**子词**（subword）：常见的词保持完整，少见的词拆成零件。“tokenization” 可以是 `token` 加 `ization`，两个零件模型都很熟。

怎么决定哪些片段该成为零件？让数据自己投票。

## BPE：一刀一刀，不如一对一对

字节对编码（Byte Pair Encoding，BPE）本是 1994 年菲利普·盖奇（Philip Gage）发表的压缩算法。2016 年，Sennrich 等人把它搬进机器翻译。规则只有一句话：**找出最常见的相邻一对，把它们粘成一个新符号，重复。**

:::example 手工合并五步
语料里有四个词，括号里是出现次数：low（5）、lower（2）、newest（6）、widest（3）。先全拆成字母，词尾加记号 `_`。

数相邻对：e-s 出现在 newest 和 widest 里，$6+3=9$ 次；s-t、t-_ 也是 9 次；w-e 有 $2+6=8$ 次；l-o 有 $5+2=7$ 次。

| 步 | 最常见的一对 | 次数 | 合并出 |
|---|---|---|---|
| 1 | e + s | 9 | es |
| 2 | es + t | 9 | est |
| 3 | est + _ | 9 | est_ |
| 4 | l + o | 7 | lo |
| 5 | lo + w | 7 | low |

（次数相同时按先出现的来。第一步后 newest 里的 e 被 s 抢走，w-e 只剩 lower 的 2 次，所以没轮到它。）

现在来了一个从没见过的词 lowest。按同样的顺序合并，得到 `low` + `est_`。它没见过这个词，却认出了“低”和“最”。
:::

起始符号的个数加上合并次数，就是词表大小，所以想要多大的词表，就合并多少次。合并规则按顺序存下来，切新词时照着做一遍，结果永远确定。

```python
from collections import Counter

words = {tuple('low_'): 5, tuple('lower_'): 2, tuple('newest_'): 6, tuple('widest_'): 3}

def merge(word, pair):
    out, i = [], 0
    while i < len(word):
        if word[i:i+2] == pair: out.append(word[i] + word[i+1]); i += 2
        else: out.append(word[i]); i += 1
    return tuple(out)

for step in range(5):
    pairs = Counter()
    for w, c in words.items():
        for p in zip(w, w[1:]): pairs[p] += c
    best = max(pairs, key=pairs.get)          # 并列时取最先数到的
    words = {merge(w, best): c for w, c in words.items()}
    print(step + 1, best, pairs[best])
print(list(words))
```

现在换成你自己的句子。输入一段文字，一步步按合并，看彩色的切片怎样由碎变整。先试一段重复较多的英文，再换成中文，比较同样长度下的切片数，最后把 strawberry 放进去。

:::lab tokenizer-bpe

## 三个亲戚

| 方法 | 怎么决定合并 | 谁在用 |
|---|---|---|
| BPE | 合并出现次数最多的一对 | GPT、Llama 3、Qwen |
| WordPiece | 合并后让语料概率提升最多的一对 | [[bert|BERT]] |
| Unigram | 从大词表开始，逐步删掉最没用的 | [[t5-encoder-decoder|T5]] |

WordPiece 常用的打分是 $\frac{\text{次数}(ab)}{\text{次数}(a)\times\text{次数}(b)}$。它看重“这两个是不是总黏在一起”，而不只是“出现得多不多”。

**SentencePiece** 不是第四种算法，它是一个工具，可以跑 BPE 或 Unigram。它把空格也当作普通字符（写成 `▁`），直接在原始文本上学，不要求事先按空格分词。这对不写空格的中文、日文、泰文很重要。

## 从字节出发，就没有生字

世界上有十几万个 Unicode 字符，全放进词表太浪费。GPT-2 的做法是退到更底层：任何文字在 UTF-8 里都是字节，字节只有 256 种。以这 256 个为起点做 BPE，任何语言、表情、乱码都能表示，`<unk>` 从此消失。

代价由冷门文字承担。一个常用汉字占 3 个字节，“猫”是 `E7 8C AB`。如果训练分词器的语料几乎全是英文，这三个字节就没机会合并，一个汉字要花 2 到 3 个 token。GPT-2 时代的中文就是这样。后来的词表越做越大，GPT-2 约 5 万，GPT-4 约 10 万，GPT-4o 约 20 万，中文常用词也有了自己的位置，效率才追上来。

:::pitfall “一个 token 等于一个字”
没有固定换算。英文里一个 token 平均约四分之三个词。中文取决于分词器：常用词可能两三个字合成一个 token，生僻字可能一个字拆成两三个。估算账单，请直接用对应模型的分词器数一遍。
:::

这也是公平问题。2023 年 Petrov 等人比较了同一批句子的各语言译文，发现 token 数最多能差到约 15 倍。同样一句话，有些语言的使用者要付更多钱，等更久，能塞进上下文的内容也更少。

## 刀痕留下的怪毛病

- **数字母**：前面说过的 strawberry。模型可以背下某些词的拼写，或者先把字母逐个写出来再数，这样就对了。所以它“学得会”，只是没有直接看见。
- **算术**：“1234” 可能切成 `123`+`4`，“12345” 切成 `123`+`45`，个位数对不齐，进位就难学。有些模型因此规定数字逐位切，或三位一组切。
- **多一个空格**：“ hello”（带空格）和 “hello” 是两个不同的编号。提示词末尾不小心多留一个空格，结果可能变差。
- **幽灵 token**：2023 年初，有人发现让 GPT-3 复述 “ SolidGoldMagikarp” 会得到胡言乱语。这是某个 Reddit 用户名，在分词器语料里常见，拿到了编号，在训练模型的语料里却极少出现，于是它的向量几乎没被训练过。

:::history 一个压缩算法的第二春
盖奇当年把 BPE 发表在《C Users Journal》上，目标是给资源紧张的机器压缩数据。二十多年后，它成了几乎每个大语言模型的第一道工序。压缩和理解都在寻找重复出现的结构，这已经不是第一次巧遇了。
:::

## 能不能扔掉这把刀

分词器是流水线里少有的不能和模型一起训练的环节，早就有人想拆掉它。直接吃字节的 ByT5 在 2021 年证明可行，但序列长了好几倍，太贵。

:::frontier 无分词器的几条路
2024 年底 Meta 的字节潜变量 Transformer（Byte Latent Transformer，BLT）让一个小模型先估计“下一个字节有多难猜”，在难猜的地方下刀。好猜的长串合成一大块，难猜处切细，算力花在刀刃上。论文称在同等算力下追平了用分词器的对照模型，对拼写错误也更耐受。

2025 年的 H-Net 让切分位置在训练中端到端地学出来。同年底 Ai2 的 Bolmo 换了省钱的思路，把现成的子词模型改造成字节模型，花费不到常规预训练 token 数的 1%。到 2026 年仍有不少新方案发表，不过主流商用大模型公开的做法还是子词分词。
:::

切完之后，每个 token 编号会去嵌入表里领一个向量，正式进入网络。词表越大，嵌入表和输出层也越大：20 万词表乘 4096 维，单这一张表就有 8 亿多个参数。一把刀切在哪里，后面几百亿参数都要跟着适应。

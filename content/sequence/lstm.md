---
tagline: '给记忆修一条传送带，再装三道会学习的门：该忘的忘，该留的留很久'
takeaways:
  - '细胞状态用加法更新：$c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t$，梯度沿它回传时只乘遗忘门，不必反复乘同一个矩阵。'
  - '三道门都是 0 到 1 之间的软开关：遗忘门管留多少，输入门管写多少，输出门管说多少。'
  - '遗忘门接近 1 时记忆能撑很久，所以常把它的偏置初始化成正数。'
  - 'GRU 把门减到两道，参数约为 LSTM 的四分之三，多数任务上难分胜负。'
papers:
  - title: 'Long Short-Term Memory'
    authors: Sepp Hochreiter, Jürgen Schmidhuber
    year: 1997
    url: 'https://doi.org/10.1162/neco.1997.9.8.1735'
    note: 提出恒定误差流与门控单元；这一版还没有遗忘门
  - title: 'Learning to Forget: Continual Prediction with LSTM'
    authors: Felix Gers, Jürgen Schmidhuber, Fred Cummins
    year: 2000
    url: 'https://doi.org/10.1162/089976600300015015'
    note: 加上遗忘门，形成今天通用的 LSTM
  - title: 'Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation'
    authors: Kyunghyun Cho et al.
    year: 2014
    url: 'https://arxiv.org/abs/1406.1078'
    note: GRU 的出处
  - title: 'xLSTM: Extended Long Short-Term Memory'
    authors: Maximilian Beck et al.
    year: 2024
    url: 'https://arxiv.org/abs/2405.04517'
    note: Hochreiter 团队用指数门控和矩阵记忆重新改造 LSTM
---
1991 年，慕尼黑工业大学的学生塞普·霍赫赖特（Sepp Hochreiter）写了一篇德文毕业论文。他证明了一件让人泄气的事：[[rnn|循环神经网络]] 里的误差信号往回走时，会指数级地缩小或放大。网络理论上能记很久，训练却教不会它记很久。

六年后，他和导师于尔根·施密德胡伯（Jürgen Schmidhuber）发表了解药，名字有点拗口：长短期记忆（Long Short-Term Memory，LSTM）。意思是，让短期记忆维持得很长。

## 先问一个简单的问题：乘几才不会变

误差每往回走一步就乘一个因子。乘 0.9，五十步后剩千分之五；乘 1.1，变成一百多倍。能一直稳住的只有一个数：1。

LSTM 的核心想法就这么直接：造一个格子，让它的内容默认**原样抄到下一步**，相当于乘 1。原论文把它叫做“恒定误差传送带”（constant error carousel）。这个格子就是**细胞状态**（cell state）$c_t$。

光会原样抄写还不够。记忆如果不能改，就没用；如果谁都能改，很快又会被无关信息涂满。于是要有门卫。

## 三道门，三个问题

每读一个新词，LSTM 对着上一步的输出 $h_{t-1}$ 和当前输入 $x_t$，问自己三个问题：

- **遗忘门**（forget gate）$f_t$：旧记忆留多少？
- **输入门**（input gate）$i_t$：新内容写进去多少？
- **输出门**（output gate）$o_t$：此刻要把多少记忆说出来？

三道门长得一样，都是一层小网络加一个 sigmoid，输出 0 到 1 之间的数：

$$
f_t=\sigma(W_f[h_{t-1},x_t]+b_f),\quad i_t=\sigma(W_i[h_{t-1},x_t]+b_i),\quad o_t=\sigma(W_o[h_{t-1},x_t]+b_o)
$$

同时准备一份“候选新内容” $\tilde c_t=\tanh(W_c[h_{t-1},x_t]+b_c)$。然后更新：

$$
c_t = f_t\odot c_{t-1} + i_t\odot \tilde c_t,\qquad h_t = o_t\odot\tanh(c_t)
$$

$\odot$ 是逐元素相乘。细胞状态有几百个格子，每个格子有自己的门值，所以它可以一边忘掉这个，一边记住那个。

:::intuition 一块有人管理的白板
细胞状态是会议室的白板。遗忘门拿着板擦，输入门拿着笔，输出门决定此刻念哪几行给大家听。普通 RNN 没有这三个人，每次有人发言，整块白板都要重写一遍。
:::

## 走一遍数字

:::example 换主语的一刻
设某个格子记着“当前主语是单数还是复数”，$+1$ 表示单数，$-1$ 表示复数。现在 $c_{t-1}=0.9$（单数），新词是“孩子们”。

门的打分经过 sigmoid 后得到 $f_t=0.1$（旧主语可以忘了），$i_t=0.9$（新主语要记下），候选值 $\tilde c_t=-1$。

$$c_t = 0.1\times0.9 + 0.9\times(-1) = 0.09-0.9=-0.81$$

记忆从“单数”翻成了“复数”。如果接下来是“昨天在公园里”这类与主语无关的词，理想的门值是 $f\approx1$、$i\approx0$，于是 $-0.81$ 几乎原封不动地传下去，直到动词出现，输出门才打开。
:::

这个例子是为了讲清机制编的，真实网络的格子很少这么整齐。不过也有过漂亮的发现：2015 年 Karpathy 等人在字符级 LSTM 里找到了专门追踪引号是否闭合的格子，还有一个记录当前行写到第几个字符的格子，没有人教过它们。

## 为什么这样就不容易消失

沿着细胞状态往回求导，如果只看这条主路：

$$
\frac{\partial c_t}{\partial c_{t-1}} \approx f_t
$$

普通 RNN 在这里要乘上矩阵 $W_h$ 和 $\tanh$ 的导数，LSTM 只乘一个门值。门值取 0.99，走 100 步还剩 $0.99^{100}\approx0.37$。更要紧的是，这个因子由网络自己控制，遇到该记住的东西，它可以把门推到接近 1。

加法更新是全部秘密所在。[[residual|残差连接]] 十八年后用同一个念头救活了上百层的图像网络：给信号留一条以加法为主的路。带门的 Highway 网络正是从 LSTM 过渡到 ResNet 的中间一环。

:::pitfall “LSTM 彻底解决了梯度消失”
它只是大大缓解。遗忘门如果平均是 0.95，50 步后就只剩 $0.95^{50}\approx0.08$。梯度爆炸也仍会发生，因为误差还会从 $h_t$ 那条路绕着走，所以训练时照样要做梯度裁剪。
:::

由此得到一个实用技巧：把遗忘门的偏置初始化为 1 或 2。$\sigma(0)=0.5$，刚开始每步就忘掉一半，还没学会记忆就已经失忆；$\sigma(2)\approx0.88$，至少给了学习一个机会。

还有件常被讲错的事：1997 年的原版 LSTM **没有遗忘门**，细胞状态只会往上累加，没有主动清空的办法，处理连续不断的长流时数值可能越积越大。2000 年 Gers 等人补上遗忘门，才有了今天的标准样式。

## GRU：能不能少一道门

2014 年，Cho 等人提出门控循环单元（Gated Recurrent Unit，GRU）。它把细胞状态和隐状态合成一个，把“忘多少”和“写多少”绑在一起：

$$
h_t = (1-z_t)\odot h_{t-1} + z_t\odot\tilde h_t
$$

更新门 $z_t$ 越大，写得越多，忘得也越多，两者此消彼长。另有一道重置门 $r_t$，决定计算候选内容时参考多少旧记忆。

| | LSTM | GRU |
|---|---|---|
| 门 | 遗忘、输入、输出 | 更新、重置 |
| 状态 | $c_t$ 与 $h_t$ 两份 | 只有 $h_t$ |
| 权重组数 | 4 组 | 3 组 |
| 忘与写 | 各管各的 | 绑在一起 |

谁更好？多项大规模对比的结论是差别不大，看任务。数据少、要省算力，可以先试 GRU；需要精确计数一类的任务，LSTM 往往占优，因为它的细胞值可以一直累加，GRU 的状态则被限制在一定范围内。

用 PyTorch 数一下参数就能看到这个 4 比 3：

```python
import torch.nn as nn
count = lambda m: sum(p.numel() for p in m.parameters())
lstm, gru = nn.LSTM(128, 256), nn.GRU(128, 256)
print(count(lstm), count(gru), count(gru) / count(lstm))  # 比值为 0.75
```

## 它撑起了整整一个时代

大约从 2013 年到 2018 年，凡是和序列有关的产品，背后多半有 LSTM。谷歌的语音识别在 2015 年换上了它，2016 年的谷歌神经机器翻译（GNMT）用了 8 层编码器加 8 层解码器的 LSTM，手机键盘的下一词预测、手写识别也靠它。2018 年的 ELMo 用双向 LSTM 给每个词生成随语境变化的向量，直接启发了 [[bert|BERT]]。DeepMind 打《星际争霸 II》的 AlphaStar 和 OpenAI 打 Dota 2 的程序，核心记忆也是 LSTM。

让它让位的主要原因是速度。门控解决了记忆，没解决排队：第 100 步仍要等第 99 步。[[transformer|Transformer]] 可以整句并行，同样的预算能喂进多得多的数据。

:::frontier 老将返场：xLSTM
2024 年，Hochreiter 团队发表 xLSTM，做了两处改造。sLSTM 用指数函数代替 sigmoid 门，让新信息能更果断地改写旧记忆；mLSTM 把细胞状态从向量扩成矩阵，并去掉步与步之间的隐状态依赖，于是可以并行训练。2025 年他们放出 70 亿参数的 xLSTM 7B，用约 2.3 万亿 token 训练，论文报告的语言能力与同规模模型相当，推理更快、内存恒定。它与 [[state-space-models|Mamba 一族]] 属于同一股潮流，目前还没有成为主流大模型的默认选择。
:::

LSTM 解决了“记多久”，下一个难题是“怎么把一句话变成另一句话”。用两个 LSTM，一个负责读，一个负责写，这就是 [[seq2seq|序列到序列]]。

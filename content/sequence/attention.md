---
tagline: '不再把整句话塞进一张纸条，而是写到哪里，就回头看哪里'
takeaways:
  - '注意力是一次软检索：用查询 Q 去比对所有键 K，按匹配程度把值 V 加权平均。'
  - '缩放点积注意力：$\operatorname{softmax}\!\big(QK^\top/\sqrt{d_k}\big)V$。'
  - '点积的方差随维度 $d_k$ 增长，除以 $\sqrt{d_k}$ 把它拉回 1，softmax 才不会一家独大、梯度断流。'
  - 'softmax 让每行权重非负且和为 1，所以“看”的总量固定：多看这里，就得少看那里。'
  - '注意力权重说明信息从哪里流来，但不等于模型决策的完整解释。'
papers:
  - title: 'Neural Machine Translation by Jointly Learning to Align and Translate'
    authors: Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio
    year: 2014
    url: 'https://arxiv.org/abs/1409.0473'
    note: 注意力在神经机器翻译中的开山之作
  - title: 'Effective Approaches to Attention-based Neural Machine Translation'
    authors: Minh-Thang Luong, Hieu Pham, Christopher D. Manning
    year: 2015
    url: 'https://arxiv.org/abs/1508.04025'
    note: 系统比较了点积等几种打分方式
  - title: 'Attention Is All You Need'
    authors: Ashish Vaswani et al.
    year: 2017
    url: 'https://arxiv.org/abs/1706.03762'
    note: 缩放点积注意力与 QKV 写法的出处
  - title: 'Attention is not Explanation'
    authors: Sarthak Jain, Byron C. Wallace
    year: 2019
    url: 'https://arxiv.org/abs/1902.10186'
    note: 质疑把注意力权重当作模型解释
---
“小猫没有追上老鼠，因为**它**太累了。”

“它”是谁？你几乎瞬间就回头看了一眼“小猫”。把结尾换成“因为它太快了”，你的目光又落到了“老鼠”身上。同一个字，该看哪里，取决于此刻要弄清什么。

注意力机制（attention）做的就是这一眼。它让模型在处理某个词时，自己决定该回头看哪些词、每个看几分。今天的大语言模型每生成一个词，都要这样回看成千上万次。

## 从一张纸条到随时翻书

2014 年，蒙特利尔大学的德米特里·巴赫达瑙（Dzmitry Bahdanau）正在和 [[seq2seq]] 的瓶颈较劲。编码器把整句话压进一个固定长度的向量，长句子的译文惨不忍睹。

他的改法是：编码器把**每个词**的隐状态 $h_1,\dots,h_n$ 都留着。解码器每写一个词，先给所有源词打分，再按分数做加权平均，得到这一步专用的上下文：

$$
e_{t,i}=\operatorname{score}(s_{t-1},h_i),\qquad \alpha_{t,i}=\frac{\exp(e_{t,i})}{\sum_j\exp(e_{t,j})},\qquad c_t=\sum_i\alpha_{t,i}h_i
$$

$s_{t-1}$ 是解码器此刻的状态。打分函数是一个小网络，和翻译任务一起训练，没有人告诉它哪个词对应哪个词。

训练完画出 $\alpha$，奇妙的事出现了：一张对齐图。英法翻译大体沿着对角线走，遇到 “European Economic Area” 对应 “zone économique européenne” 这种词序颠倒的地方，亮点也跟着反过来。模型自己学会了**对齐**（alignment），这在旧式翻译系统里需要专门的模块。

:::history 名字是最后才定的
Bahdanau 后来回忆，这个想法来自他中学学英语做翻译的经验：目光在原文和译文之间来回移动。最初它叫 RNNSearch，“attention” 这个词是导师 Yoshua Bengio 在论文收尾阶段加上去的。
:::

## 图书馆里的三样东西：Q、K、V

2017 年的 [[transformer|Transformer]] 把这个想法整理成了三个角色，借用的是检索的语言：

- **查询**（Query，Q）：我想找什么。
- **键**（Key，K）：每个词挂在外面的标签，告诉别人“我是什么”。
- **值**（Value，V）：真正被取走的内容。

:::intuition 软性的图书馆
你拿着借书条（Q）走进图书馆，拿它和每本书的书脊标签（K）比对。普通检索只给你最匹配的那一本，注意力给你的是混合物：最像的书抄 79%，另外两本各抄 11%，揉成一页笔记。因为是平滑的混合而不是非此即彼的挑选，整个过程可以求导，也就能用 [[backprop|反向传播]] 来训练。
:::

为什么要把 K 和 V 分开？标签和内容本来就是两回事。“它”要靠“我是个动物名词”这个标签找到“小猫”，拿走的却应该是小猫的具体信息。

三样东西都从同一批词向量变来，只是乘了三个不同的矩阵：

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
$$

$X$ 每行是一个词。$W_Q$、$W_K$、$W_V$ 是要学习的参数。当 Q 和 K、V 都来自同一句话时，叫**自注意力**（self-attention）；Q 来自译文、K 和 V 来自原文时，叫**交叉注意力**（cross-attention），Bahdanau 那种就属于后者。

## 用三个词，把每个数都算出来

句子只有三个词：“猫 饿 它”（想成“猫饿了，它……”）。为了能手算，词向量只有 3 维，含义由我们指定为[动物，状态，代词]：

| 词 | 词向量 $x$ |
|---|---|
| 猫 | $(1,0,0)$ |
| 饿 | $(0,1,0)$ |
| 它 | $(1,0,1)$ |

“它”既是代词，又带一点动物的味道。再给三个矩阵，取 $d_k=4$，$V$ 只用 2 维，含义是[猫味，饿味]：

$$
W_Q=\begin{pmatrix}0&1&0&1\\1&0&1&0\\2&0&1&0\end{pmatrix},\quad
W_K=\begin{pmatrix}2&0&1&1\\0&1&0&1\\-2&0&0&0\end{pmatrix},\quad
W_V=\begin{pmatrix}10&0\\0&10\\-10&0\end{pmatrix}
$$

**第一步，做出 Q、K、V。** “它”的词向量是 $(1,0,1)$，所以它的查询是 $W_Q$ 的第一行加第三行：

$$q_{它}=(0,1,0,1)+(2,0,1,0)=(2,1,1,1)$$

同理得到所有的键和值：

| 词 | $k$ | $v$ |
|---|---|---|
| 猫 | $(2,0,1,1)$ | $(10,0)$ |
| 饿 | $(0,1,0,1)$ | $(0,10)$ |
| 它 | $(0,0,1,1)$ | $(0,0)$ |

**第二步，打分。** 用“它”的查询和每个键做点积：

- 对猫：$2\times2+1\times0+1\times1+1\times1=6$
- 对饿：$2\times0+1\times1+1\times0+1\times1=2$
- 对它自己：$2\times0+1\times0+1\times1+1\times1=2$

**第三步，缩放。** $d_k=4$，除以 $\sqrt4=2$，得到 $(3,1,1)$。

**第四步，softmax。** $e^3=20.09$，$e^1=2.72$，总和约 $25.52$。

$$\text{权重}=\left(\tfrac{20.09}{25.52},\ \tfrac{2.72}{25.52},\ \tfrac{2.72}{25.52}\right)=(0.787,\ 0.107,\ 0.107)$$

**第五步，加权取值。**

$$0.787\times(10,0)+0.107\times(0,10)+0.107\times(0,0)=(7.87,\ 1.07)$$

“它”的新表示里灌进了浓浓的猫味，外加一点饿味。代词从此知道了自己指的是谁。

对另外两个词重复同样的步骤，就得到整张注意力表。每一行是一个词的目光分配，和为 1：

| 谁在看 ↓ | 猫 | 饿 | 它 |
|---|---|---|---|
| 猫 | 0.274 | 0.452 | 0.274 |
| 饿 | 0.629 | 0.140 | 0.231 |
| 它 | 0.787 | 0.107 | 0.107 |

三行可以一起算，写成矩阵就是那条著名的公式：

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

这里的矩阵是我们凑出来的。真实模型里，它们从随机数开始，靠预测下一个词的误差一点点磨成形。

## 为什么除以 $\sqrt{d_k}$

如果不缩放，上面的分数是 $(6,2,2)$，softmax 之后变成 $(0.965,0.018,0.018)$，几乎成了一言堂。这还只是 4 维。

设 $q$ 和 $k$ 的每个分量互相独立、均值 0、方差 1。点积是 $d_k$ 项之和，每一项 $q_ik_i$ 的方差是 1，加起来方差就是 $d_k$，标准差是 $\sqrt{d_k}$。维度 512 时，分数随手就能到 $\pm23$ 上下。

分数差 20，softmax 的两端就差 $e^{20}\approx 5$ 亿倍，输出几乎是独热向量。这时的 softmax 处在平坦区，梯度趋近于零，网络没法学会“应该少看一点那边”。除以标准差 $\sqrt{d_k}$，不管维度多大，分数都回到方差约为 1 的正常范围。

除以 $d_k$ 行不行？那样方差变成 $1/d_k$，维度一大，所有分数都挤在 0 附近，权重近乎平均，等于谁都没重点看。$\sqrt{d_k}$ 是刚好的那一档。

:::deep softmax 的梯度为什么会断
softmax 输出 $p$，对分数 $z$ 的导数是
$$\frac{\partial p_i}{\partial z_j}=p_i(\delta_{ij}-p_j)$$
当 $p\approx(1,0,0)$ 时，$p_1(1-p_1)\approx0$，其他项也都含有接近 0 的 $p$，整个雅可比矩阵接近零。用上面的数字对比“猫”自己的那项：缩放后 $0.787\times0.213=0.168$，不缩放 $0.965\times0.035=0.034$，信号弱了约五倍。
:::

## 亲眼看它转头

在下面的句子里点选不同的词，看弧线连向谁。先点代词，再切换到“相邻”“语法”这些不同的头，注意同一个词的目光会完全改变。然后拖动温度：调低时弧线收成一根，调高时散成一片，这正是上一节里“缩放”在起作用。

:::lab attention-heat

## 从头写一遍

```python
import numpy as np

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)      # 减去最大值，防止指数溢出
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def attention(Q, K, V):
    scores = Q @ K.T / np.sqrt(K.shape[-1])    # 每个查询对每个键打分
    A = softmax(scores)                        # 每行和为 1
    return A @ V, A

X  = np.array([[1,0,0],[0,1,0],[1,0,1]])       # 猫、饿、它
WQ = np.array([[0,1,0,1],[1,0,1,0],[2,0,1,0]])
WK = np.array([[2,0,1,1],[0,1,0,1],[-2,0,0,0]])
WV = np.array([[10,0],[0,10],[-10,0]])
out, A = attention(X @ WQ, X @ WK, X @ WV)
print(A.round(3)); print(out.round(2))         # 最后一行：0.787 0.107 0.107
```

点积不是唯一的打分方式。Bahdanau 用的是加性打分 $w^\top\tanh(W_1s+W_2h)$，表达力略强，但要逐对过一个小网络。点积能写成一次矩阵乘法，正好是显卡最拿手的事，于是它赢了。

## 它看不见什么，又说明了什么

自注意力有个惊人的盲点：它不知道词序。把三个词打乱，每个词得到的结果一模一样，只是跟着换了位置，“猫追狗”和“狗追猫”在它眼里没有区别。补救办法见 [[positional-encoding|位置编码]]。

它的账单也很清楚：$n$ 个词两两打分，要 $n^2$ 次。1000 个词是一百万，10 万个词是一百亿。怎样省下这笔钱，催生了 [[efficient-attention]] 这个领域。

:::pitfall “注意力图就是模型的理由”
弧线画出来太像解释了。但 2019 年 Jain 和 Wallace 发现，在一些分类任务上，把注意力权重换成很不一样的分布，预测几乎不变。同年 Wiegreffe 和 Pinter 以《Attention is not not Explanation》回应，认为这种反例不足以否定注意力的解释价值，要看你问的是哪种解释。比较稳妥的说法是：权重告诉你信息从哪里搬来，没有告诉你搬来之后怎么用。更细致的工具见 [[mechanistic-interpretability]]。
:::

到这里，注意力仍是 RNN 旁边的助手。2017 年，八位作者问了一个大胆的问题：如果只留注意力，把 RNN 整个扔掉呢？

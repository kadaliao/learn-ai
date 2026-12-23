---
tagline: '不问每步值几分，直接把带来好结果的动作变得更常见'
takeaways:
  - '策略梯度定理：$\nabla J=\mathbb{E}\big[\sum_t\nabla\log\pi_\theta(a_t\mid s_t)\,\Psi_t\big]$，$\Psi_t$ 是对这一步的评分。'
  - '减去只依赖状态的基线不改变期望，却能大幅降低方差。'
  - '优势 $A(s,a)=Q(s,a)-V(s)$ 说的是：这个动作比平时的水平好多少。'
  - 'Actor 负责行动，Critic 负责估价；GAE 用 $\lambda$ 在偏差与方差之间调节。'
papers:
  - title: 'Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning'
    authors: Ronald Williams
    year: 1992
    note: REINFORCE 的出处
  - title: 'Policy Gradient Methods for Reinforcement Learning with Function Approximation'
    authors: Richard Sutton 等
    year: 1999
    note: 策略梯度定理
  - title: 'High-Dimensional Continuous Control Using Generalized Advantage Estimation'
    authors: John Schulman 等
    year: 2015
    url: 'https://arxiv.org/abs/1506.02438'
    note: GAE
  - title: 'Asynchronous Methods for Deep Reinforcement Learning'
    authors: Volodymyr Mnih 等
    year: 2016
    url: 'https://arxiv.org/abs/1602.01783'
    note: A3C
---
学投篮时，你不会先列一张表，写明每个出手角度值几分，再查表选最大的。你投一球，进了，就想“刚才那样再来一次”；没进，就少来一点。

[[dqn]] 属于查表派：先学价值，再推出动作。策略梯度（policy gradient）属于投篮派：直接用一个网络 $\pi_\theta(a\mid s)$ 输出动作的概率，然后调参数，**让带来好结果的动作更可能再出现**。

这么做有三个好处。动作可以是连续的，让网络输出均值和方差就行。策略可以是随机的，石头剪刀布的最优解本来就是随机。目标也很直接，优化的正是我们关心的总分。

## 奖励不能求导，怎么办

目标是期望回报：

$$
J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\big[R(\tau)\big]
$$

$\tau$ 是一整条轨迹，$R(\tau)$ 是它的总分。麻烦在于，$R$ 来自游戏或人类打分，是个黑箱，[[backprop|反向传播]] 穿不过去。

关键的一步是：轨迹的**得分**不依赖 $\theta$，轨迹出现的**概率**依赖。所以可以对概率求导：

$$
\nabla_\theta J=\mathbb{E}\Big[\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\;R(\tau)\Big]
$$

$\nabla\log\pi$ 指向“让刚才的动作更可能”的方向，$R(\tau)$ 决定往这个方向走多少，得分为负就反着走。奖励只当系数用，不需要可导，环境的转移概率也不出现在式子里。

:::deep 对数是从哪冒出来的
$J=\sum_\tau P_\theta(\tau)R(\tau)$，对它求导，利用 $\nabla P=P\,\nabla\log P$：

$$
\nabla J=\sum_\tau P_\theta(\tau)\,\nabla\log P_\theta(\tau)\,R(\tau)=\mathbb{E}\big[\nabla\log P_\theta(\tau)\,R(\tau)\big]
$$

乘回一个 $P$，求和就重新变成期望，于是可以靠采样估计。

轨迹概率是 $P_\theta(\tau)=P(s_0)\prod_t\pi_\theta(a_t\mid s_t)P(s_{t+1}\mid s_t,a_t)$。取对数后乘积变求和，环境的转移项与 $\theta$ 无关，求导时消失，只剩策略那一项。
:::

## 手算一次更新

只有两个动作，策略用 softmax，得分 $\theta=(0,0)$，所以两个动作各 0.5。

对 softmax 有个好记的结果：选中动作 $a$ 时，$\nabla_{\theta_i}\log\pi(a)=\mathbb 1[i=a]-\pi_i$。

:::example 投进了一球
抽到动作 1，奖励为 1，学习率取 1。

1. 梯度为 $(1-0.5,\;0-0.5)\times1=(0.5,-0.5)$。
2. 更新后 $\theta=(0.5,-0.5)$。
3. 新概率 $\pi_1=\dfrac{e^{0.5}}{e^{0.5}+e^{-0.5}}\approx0.731$。

一次成功，概率从 50% 升到 73%。如果奖励是 0，什么都不变；如果是 -1，就会降到 27%。
:::

这个算法叫 **REINFORCE**，1992 年由 Williams 提出。它写起来像分类任务的 [[logistic-regression|交叉熵]]，只有两处不同：标签是自己采样出来的动作，每个样本按得分加权。

## 连续动作：挪动钟形曲线

机器人的力矩可以是任意实数，没法给每个取值单独一个概率。常见做法是让网络输出均值 $\mu$，动作从以它为中心、标准差为 $\sigma$ 的正态分布里抽。这时对均值的梯度很好记：

$$
\nabla_\mu\log\pi(a)=\frac{a-\mu}{\sigma^2}
$$

:::example 稍微用力一点，结果更好
当前 $\mu=1.0$，$\sigma=0.5$。这次抽到 $a=1.2$，比平时好 2 分，学习率取 0.1。

梯度为 $\dfrac{1.2-1.0}{0.25}\times2=1.6$，新均值 $1.0+0.1\times1.6=1.16$。

曲线的中心朝那次好动作挪了一截。如果结果比平时差 2 分，中心就会挪到 0.84，离它远一点。
:::

$\sigma$ 就是探索的幅度。它也能学习，训练顺利时会自己慢慢变小，动作越来越稳。

## 方差：它最大的毛病

假设两个动作的得分分别是 101 和 99。明明动作 1 更好，可 99 也是大正数，抽到动作 2 时，它的概率照样被猛推一把。

算算对 $\theta_1$ 的梯度估计：抽到动作 1 时是 $0.5\times101=50.5$；抽到动作 2 时是 $-0.5\times99=-49.5$。平均是 0.5，方向正确，但每次都在正负五十之间乱跳。靠平均把信号从噪声里捞出来，需要海量样本。

**基线**（baseline）来救场。把得分减去 100：抽到动作 1 是 $0.5\times1=0.5$；抽到动作 2 是 $-0.5\times(-1)=0.5$。平均仍是 0.5，波动没了。

为什么可以随便减？因为所有动作的概率加起来恒等于 1，$\nabla\log\pi$ 的期望为 0。只要基线不依赖所选的动作，减掉它就不改变平均值。

:::intuition 老板只夸超出预期的部分
每个人不管干得怎样都发一百块，奖金就不传递任何信息。换成“比平时水平高多少”，一眼就知道什么该多做。
:::

还有一处免费的改进：动作只影响它**之后**的奖励，所以给第 $t$ 步打分时，只算从 $t$ 开始的回报，过去的分数是纯噪声。

## 演员与评论家

最自然的基线，是这个状态平时的水平，也就是 $V(s)$。减去它得到**优势**（advantage）：

$$
A(s,a)=Q(s,a)-V(s)
$$

于是需要两个网络。**Actor**（演员）是策略，负责行动；**Critic**（评论家）学 $V$，负责估价。评论家用 [[q-learning|TD 学习]] 训练，还能让演员不必等到散场：每一步的 TD 误差

$$
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)
$$

就是优势的一个估计。

```flow
状态 | s -> 演员 | 按概率选动作 -> 环境 | 给出 r 与 s′ -> 评论家 | 算 δ：比预期好多少 -> 更新 | 演员调概率，评论家修正预期
```

2016 年的 **A3C** 让多个演员在各自的环境里并行，异步更新同一套参数。大家同时处在不同场景，样本自然多样，连 [[dqn|经验回放]] 都省了。论文报告，它只用一台 16 核 CPU 机器，训练一天就超过了在 GPU 上训练更久的 DQN 系方法。后来人们发现异步并不关键，同步版本 A2C 更简单，效果也不差。

:::pitfall Actor 的“损失”不代表表现
代码里常写 `loss = -(logp * advantage).mean()`。它只是一个求导后恰好等于策略梯度的代用品，数值升降没有意义。判断训练好坏，要看平均回报。另外，优势必须从计算图里断开，否则梯度会错误地流进评论家。
:::

## GAE：看几步再下结论

用一步 TD 误差当优势，方差小，但全仗评论家估得准，有偏差。用完整回报减 $V$，没有这种偏差，方差却大。**广义优势估计**（GAE）把所有步长的估计按指数权重混合，最后化简成很清爽的式子：

$$
\hat A_t=\sum_{l\ge0}(\gamma\lambda)^l\,\delta_{t+l}=\delta_t+\gamma\lambda\,\hat A_{t+1}
$$

$\lambda=0$ 只看一步，$\lambda=1$ 看到底，常用 0.95。实现时从后往前扫一遍即可。

:::example 倒着算三步
$\delta=(1,-2,4)$，$\gamma=1$，$\lambda=0.5$，之后结束。

- $\hat A_3=4$
- $\hat A_2=-2+0.5\times4=0$
- $\hat A_1=1+0.5\times0=1$

第二步当时看着糟糕（$\delta=-2$），但它引出了后面的好结果，综合起来不亏不赚。
:::

## 走得太远会掉下悬崖

策略梯度还有一个特有的危险。监督学习里一步走坏了，数据还在，可以改回来。这里的数据是**策略自己产生的**：一次更新过猛，策略变差，收集来的数据跟着变差，下一次更新就更没指望。许多训练曲线好端端地突然崩掉，原因就在这里。

而且它是 on-policy 的，每批数据按理只能用一次，更新完就作废，十分浪费。

:::frontier 从游戏到大模型
训练大语言模型的 [[grpo-rlvr|GRPO]] 可以看成 REINFORCE 的近亲：对同一个问题采样一组回答，用组内平均分当基线，省掉了单独的评论家网络。三十年前的公式，换了一片战场。

选择基线仍然是关键：组内回答全对或全错时，优势都是 0，这道题就提供不了任何信号。所以题目难度要与模型水平匹配。
:::

有没有办法把步子控制在安全范围内，还能把同一批数据多用几遍？这就是 [[ppo]] 要回答的问题。

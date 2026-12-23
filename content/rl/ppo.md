---
tagline: '给策略套上安全带：每次只许改一点点，却因此走得最远'
takeaways:
  - '概率比 $r_t(\theta)=\pi_\theta(a_t\mid s_t)/\pi_{old}(a_t\mid s_t)$ 让旧数据可以重复使用几遍。'
  - '裁剪目标：$\min\big(r_tA_t,\ \operatorname{clip}(r_t,1-\epsilon,1+\epsilon)A_t\big)$，改过头就不再给好处。'
  - 'TRPO 用 KL 硬约束保证安全，PPO 用一行裁剪近似它，换来简单和通用。'
  - 'PPO 的表现很大一部分来自实现细节，例如优势标准化和 KL 早停。'
  - '在 RLHF 里，状态是已写出的文字，动作是下一个 token，另有一项 KL 惩罚拉住原模型。'
papers:
  - title: 'Proximal Policy Optimization Algorithms'
    authors: John Schulman 等（OpenAI）
    year: 2017
    url: 'https://arxiv.org/abs/1707.06347'
    note: PPO
  - title: 'Trust Region Policy Optimization'
    authors: John Schulman 等
    year: 2015
    url: 'https://arxiv.org/abs/1502.05477'
    note: TRPO，PPO 的前身
  - title: 'Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO'
    authors: Logan Engstrom 等
    year: 2020
    url: 'https://arxiv.org/abs/2005.12729'
    note: 发现 PPO 的优势很大程度来自代码层面的细节
  - title: 'Training language models to follow instructions with human feedback'
    authors: Long Ouyang 等
    year: 2022
    url: 'https://arxiv.org/abs/2203.02155'
    note: InstructGPT，把 PPO 用于人类反馈
---
蒙着眼在山脊上走，手里有一张刚拍的照片，只照得清脚下一米。照片说往左更高。你会怎么走？

迈半步，重新拍一张，再走。没人会凭一张照片往左冲二十米。

[[policy-gradient|策略梯度]] 的数据就是这张照片：它由当前策略产生，只在当前策略附近可信。步子太大，照片就过期了；而一旦摔下去，接下来拍到的全是谷底。PPO（Proximal Policy Optimization，近端策略优化）给出的规矩很朴素：**一张照片可以多看几眼，但别走出它照得清的范围。**

## 先学会重复用一张照片

朴素策略梯度每批数据只用一次，太浪费。想用旧策略 $\pi_{old}$ 收集的数据来评价新策略 $\pi_\theta$，需要修正：某个动作在新策略下的概率是旧策略的两倍，它就该算两份。这个倍数叫**概率比**：

$$
r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{old}(a_t\mid s_t)}
$$

于是可以优化代理目标 $\mathbb E[r_t(\theta)A_t]$，$A_t$ 是优势，表示这个动作比平时好多少。刚开始 $r_t=1$，它的梯度恰好等于普通策略梯度。

问题是，这个目标没有刹车。只要 $A_t>0$，把 $r_t$ 推到 100 看起来就赚 100 倍。可照片早就照不到那里了。

## TRPO：画一个信赖圈

2015 年的 TRPO（信赖域策略优化）加上硬约束：

$$
\max_\theta\ \mathbb E\big[r_t(\theta)A_t\big]\quad\text{且}\quad\mathbb E\big[D_{KL}(\pi_{old}\,\|\,\pi_\theta)\big]\le\delta
$$

[[information-theory|KL 散度]] 衡量新旧两个分布差多远。为什么不直接限制参数的变动？因为参数动一点，行为可能大变；参数动很多，行为也可能没变。应当限制的是**行为**的变化。

:::example KL 有多大
两个动作，旧策略 (0.5, 0.5)，新策略 (0.6, 0.4)：

$$
D_{KL}=0.5\ln\frac{0.5}{0.6}+0.5\ln\frac{0.5}{0.4}\approx-0.0912+0.1116=0.0204
$$

TRPO 常把上限设在 0.01 上下，按这个标准，这样的改动已经超标。
:::

TRPO 理论漂亮，训练稳定，但要算二阶信息、做共轭梯度和线搜索，代码复杂，也难与 Dropout 或策略价值共享参数的网络配合。

## PPO：一行裁剪代替一整套约束

2017 年，还是舒尔曼（John Schulman）等人，问了一个工程师的问题：能不能只用普通的梯度下降，得到差不多的效果？

$$
L^{CLIP}=\mathbb E\Big[\min\big(r_tA_t,\ \operatorname{clip}(r_t,1-\epsilon,1+\epsilon)\,A_t\big)\Big]
$$

$\epsilon$ 常取 0.1 到 0.2。看起来绕，分情况读就清楚了。

:::example 四种情况，取 $\epsilon=0.2$
| 优势 $A$ | 概率比 $r$ | $rA$ | 裁剪后 | 取较小者 | 含义 |
|---|---|---|---|---|---|
| +2 | 1.1 | 2.2 | 2.2 | 2.2 | 好动作，继续加 |
| +2 | 1.5 | 3.0 | 2.4 | 2.4 | 加够了，梯度为 0 |
| -2 | 0.5 | -1.0 | -1.6 | -1.6 | 减够了，梯度为 0 |
| -2 | 1.5 | -3.0 | -2.4 | -3.0 | 坏动作反而变多，照罚不误 |

最后一行是取 $\min$ 的用意。如果走错了方向，不能因为“超出范围”就免罚，梯度必须保留，好把它拉回来。
:::

:::intuition 试用期的奖金
新做法有效，奖金随改动幅度增加，到 20% 封顶，再激进也不多给。做错了没有封顶，错多少扣多少。于是人人都会改进，但没人冒进。
:::

:::pitfall “裁剪保证了概率比不会超出范围”
它只是让超出后**不再有好处**，并没有拦住。参数是共享的，别的样本更新时，照样可能把这个样本的比率推到 1.2 之外。所以实践中还会监控 KL，超过阈值就提前结束这一轮。
:::

## 完整的一轮

```flow
收集 | 多个环境各走一段 -> 估价 | 用 GAE 算优势 -> 优化 | 打乱成小批，重复几遍 -> 丢弃 | 旧数据作废，重新收集
```

总损失有三部分：裁剪后的策略目标、价值网络的回归误差、一点熵奖励，用来防止策略过早变得死板。

```python
import torch

def ppo_loss(logp_new, logp_old, adv, value, ret, entropy,
             eps=0.2, c_v=0.5, c_ent=0.01):
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)   # 优势标准化
    ratio = (logp_new - logp_old).exp()             # 对数相减再取指数，更稳
    s1 = ratio * adv
    s2 = ratio.clamp(1 - eps, 1 + eps) * adv
    policy = -torch.min(s1, s2).mean()
    value_loss = 0.5 * (value - ret).pow(2).mean()
    return policy + c_v * value_loss - c_ent * entropy.mean()
```

`logp_old`、`adv` 和 `ret` 都在收集数据时算好并固定，不参与求导。

## 魔鬼在三十多个细节里

论文只有十来页，照着写却常常复现不出成绩。2020 年 Engstrom 等人做了拆解：奖励缩放、学习率退火、正交初始化、价值裁剪这些“顺手做的”代码细节，对成绩的影响可能不亚于裁剪本身。他们还发现，PPO 相对 TRPO 的优势大部分可以由这些细节解释。后来有人整理出一份清单，列了 37 条。

这给了我们两条教训。读强化学习论文时，要问提升来自主张的那个点子，还是来自旁边的工程。自己动手时，先用公认靠谱的实现跑通，再改。

排障时先看三个数（范围是经验值）：

| 指标 | 健康的样子 | 异常说明 |
|---|---|---|
| 新旧策略的近似 KL | 约 0.01 量级 | 突然变大：学习率太高或重复遍数太多 |
| 被裁剪的样本比例 | 一到三成 | 接近 0：步子太小；过半：步子太大 |
| 熵 | 缓慢下降 | 早早归零：探索已死 |

## 为什么成了 RLHF 的起点

PPO 在很多任务上并非最省样本的算法，胜在皮实、通用、容易并行。OpenAI 用它训练了 Dota 2 的 OpenAI Five，2019 年击败了世界冠军战队 OG。几年之后，它接到了一份完全不同的工作：教语言模型听话。

把对应关系列出来：

| 强化学习 | 语言模型 |
|---|---|
| 状态 | 提示词加上已写出的 token |
| 动作 | 下一个 token |
| 策略 | 语言模型本身 |
| 奖励 | 写完后，奖励模型给整段回答打一个分 |
| 一局 | 一个回答 |

训练中其实有两根缰绳，很容易混为一谈。

**第一根是裁剪**，拉住的是上一轮的策略，保证每次更新不过猛，每轮都会重新设定参照点。

**第二根是额外的 KL 惩罚**，拉住的是训练开始前的原始模型 $\pi_{ref}$，参照点从头到尾不变：

$$
\text{总奖励}=r_{RM}(x,y)-\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{ref}(y\mid x)}
$$

$x$ 是提示词，$y$ 是回答，$r_{RM}$ 是奖励模型的分数，$\beta$ 控制缰绳松紧。为什么需要它？奖励模型只在正常文本附近可信。没有约束，语言模型会找到奖励模型的漏洞，写出分数极高的胡话，这是 [[reward-hacking|奖励破解]] 的典型场景。完整流程见 [[rlhf]]。

:::example 两个回答，谁的总分高
取 $\beta=0.1$，概率比的对数用整段回答的对数概率相减。

- 回答甲堆满华丽辞藻，奖励模型给 3.0。它在当前模型下的对数概率是 -40，在原模型下是 -52。总奖励 $3.0-0.1\times12=1.8$。
- 回答乙平实准确，奖励模型给 2.2，对数概率分别是 -45 和 -46。总奖励 $2.2-0.1\times1=2.1$。

甲的分数更高，却是靠说原模型几乎不会说的话换来的，扣完之后反而输给乙。$\beta$ 太小，模型会滑向甲；太大，则什么新东西也学不到。
:::

另一个麻烦是奖励来得太晚。一段 500 个 token 的回答，只在末尾有一个分数，前面 499 步的奖励都是 0。价值网络的任务，是每写一个词就重新估计“照这样写下去大概能得几分”；估计突然下降的地方，多半就是写坏了的那个词。优势由此分摊到每个 token。

:::frontier PPO 还是标配吗
2022 年的 InstructGPT 让“RLHF 就用 PPO”成了默认印象。代价是显存里通常要同时放四个模型：策略、价值、奖励、参考。之后出现了两条减负路线。

- [[dpo|DPO]] 跳过强化学习，直接从偏好数据优化。
- [[grpo-rlvr|GRPO]] 去掉价值网络，用同一问题的一组回答互相比较来估计优势，2024 年由 DeepSeek 提出，随推理模型 R1 走红。

GRPO 仍保留了 PPO 的概率比和裁剪，所以读懂这一篇，后面就省力得多。去掉价值网络的做法如今在推理训练里很常见，PPO 仍是比较时绕不开的基准。
:::

---
tagline: '一次代数代换，让奖励模型和强化学习双双消失，只剩一行分类损失'
takeaways:
  - 'RLHF 的最优策略满足 $\pi^*\propto\pi_{\text{ref}}\,e^{r/\beta}$，反解出奖励就能把奖励模型消掉。'
  - 'DPO 损失是对“隐式奖励差”做二分类：好回答的概率比参考模型涨得多，坏回答的涨得少。'
  - '$\beta$ 越小越敢偏离参考模型；IPO、KTO、SimPO 分别改动损失形状、数据要求和参考模型。'
  - '便宜稳定，但依赖固定的离线数据；在线 RL 能练自己的错误，难任务上往往更强。'
papers:
  - title: 'Direct Preference Optimization: Your Language Model is Secretly a Reward Model'
    authors: Rafael Rafailov, Archit Sharma, Eric Mitchell 等
    year: 2023
    url: https://arxiv.org/abs/2305.18290
    note: DPO 原始论文
  - title: 'A General Theoretical Paradigm to Understand Learning from Human Preferences'
    authors: Mohammad Gheshlaghi Azar, Mark Rowland, Bilal Piot 等
    year: 2023
    url: https://arxiv.org/abs/2310.12036
    note: 提出 IPO，指出 DPO 在偏好近乎确定时会过拟合
  - title: 'Is DPO Superior to PPO for LLM Alignment? A Comprehensive Study'
    authors: Shusheng Xu, Wei Fu, Jiaxuan Gao 等
    year: 2024
    url: https://arxiv.org/abs/2404.10719
    note: 仔细调好的 PPO 在各项测试中胜过 DPO
  - title: 'Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization'
    authors: Noam Razin, Sadhika Malladi, Adithya Bhaskar 等
    year: 2024
    url: https://arxiv.org/abs/2410.08847
    note: 解释为什么 DPO 训练中好回答的概率也会下降
---
2023 年春天，想在自己实验室里复现 [[rlhf|RLHF]] 的人大多会卡在同一处：四个模型挤在显存里，PPO 的超参数一碰就炸，奖励曲线上蹿下跳。

这时斯坦福的几位研究者发表了一篇论文，副标题写着：“你的语言模型其实偷偷就是一个奖励模型。”他们发现，沿着 RLHF 的目标函数往前多推两步，奖励模型会自己从公式里消失。剩下的东西，用十行代码就能训练。

## 把最优解写出来，再倒着读

RLHF 想最大化“奖励减去 $\beta$ 倍 KL”。先假设奖励函数 $r(x,y)$ 已知，这个问题有现成的最优解：

$$
\pi^*(y\mid x)=\frac{1}{Z(x)}\,\pi_{\text{ref}}(y\mid x)\,\exp\!\Big(\frac{r(x,y)}{\beta}\Big)
$$

意思很直白：从参考模型 $\pi_{\text{ref}}$ 出发，奖励高的回答按指数放大，奖励低的缩小，再用 $Z(x)$ 归一化，让概率加起来等于 1。$Z(x)$ 要对所有可能的回答求和，根本算不出来，通常到这里就走不下去了。

DPO 的作者换了个方向，把 $r$ 解出来：

$$
r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)}+\beta\log Z(x)
$$

现在回想 Bradley–Terry 模型：人选 $y_w$ 而不是 $y_l$ 的概率只取决于**奖励之差**。两个回答对应同一个提问，$Z(x)$ 相同，一减就没了。算不出来的那一项，恰好不需要算。

:::intuition 隐式奖励
不必另请裁判。一个回答的“奖励”，就是当前模型比参考模型更愿意说它的程度，乘上 $\beta$。模型的概率表本身就是记分牌。
:::

## 一行损失，每一项在做什么

把上面的差代进 Bradley–Terry 的负对数似然，得到 DPO（direct preference optimization，直接偏好优化）的损失：

$$
\mathcal L_{\text{DPO}}=-\,\mathbb E\left[\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right)\right]
$$

- $y_w$ 是被选中的回答，$y_l$ 是落选的。
- $\pi_\theta$ 是正在训练的模型，$\pi_{\text{ref}}$ 是冻结的起点。
- 整个回答的对数概率，是各 token 对数概率之和。
- $\sigma$ 把隐式奖励差变成“模型认为好回答会赢”的概率。

:::example 手算一次
设 $\beta=0.1$。训练一阵后，好回答的对数概率比参考模型高 0.5，坏回答的低 1.5。

1. 差值是 $0.5-(-1.5)=2.0$，乘以 $\beta$ 得 0.2。
2. 胜率 $\sigma(0.2)\approx0.550$。
3. 损失 $-\ln0.550\approx0.598$，比起点的 $\ln2\approx0.693$ 略低。

差值要到 20 左右，胜率才会接近 0.88。这就是 $\beta$ 小的含义：模型得偏离参考很远，损失才肯放过它。
:::

写成代码，确实只有几行：

```python
import math

def dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=0.1):
    # 四个输入都是整段回答的对数概率
    margin = beta * ((pi_w - ref_w) - (pi_l - ref_l))
    return math.log(1 + math.exp(-margin))   # 即 -log sigmoid(margin)

print(round(dpo_loss(-19.5, -31.5, -20.0, -30.0), 3))  # 0.598
```

没有采样，没有价值网络，也没有单独的裁判。数据是现成的 $(x, y_w, y_l)$ 三元组，训练起来和普通的微调差不多。论文的摘要实验里，GPT-4 担任评委，拿模型写的摘要和人写的参考摘要比，DPO 的胜率约 61%，PPO 约 57%。

损失的梯度也很有个性。它的大小正比于 $\beta\,(1-\sigma(\cdot))$：模型已经分得很清的数据对，胜率接近 1，几乎不再产生推力；分错的数据对推力最大。DPO 因此会自动把力气花在还没学会的比较上，这一点和 [[logistic-regression|逻辑回归]] 完全一样，毕竟它本来就是一个二分类。

## $\beta$ 是一根绳子，方向容易记反

$\beta$ 沿用了 RLHF 目标里的含义：对偏离参考模型的惩罚力度。

- **$\beta$ 大**：偏离一点点，隐式奖励差就够大，损失很快变小，模型留在原地附近。
- **$\beta$ 小**：同样的偏离只换来一点奖励差，模型必须走得更远。

常见取值在 0.1 上下，Llama 3 用的就是 0.1。取得太小，模型容易忘记怎样好好说话；取得太大，等于白训。

## 训练时好回答的概率也在掉

盯着 DPO 的训练曲线看，会遇到一件怪事：损失在降，差值在涨，可好回答 $y_w$ 的概率也在往下走。

回头看损失就明白了。它只在乎两者的**差**。好回答掉 5、坏回答掉 15，差值照样涨 10。那些丢掉的概率去了哪里？可能流向某个数据里从没出现过的回答。2024 年 Razin 等人称之为**似然位移**（likelihood displacement），并给出一个刺眼的例子：本想训练模型更会拒绝有害请求，结果因为两个候选回答太相似，拒绝率反而大幅下降。

:::pitfall “损失下降，说明模型更爱说好答案”
只能说明它更加区分得开这一对。实践中要同时盯住 $y_w$ 的绝对概率，混入一点监督微调损失，并删掉两个回答几乎一样的数据对。
:::

## 三个改版，各补一个洞

| 方法 | 改了什么 | 适合什么场合 |
|---|---|---|
| IPO | 不用 $\log\sigma$，改成让差值逼近一个固定目标的平方损失 | 偏好几乎一边倒，DPO 会把差值推向无穷 |
| KTO | 不需要成对数据，每个回答只要一个“赞”或“踩” | 手里只有产品里的点赞记录 |
| SimPO | 去掉参考模型，改用按长度平均的对数概率，再要求一个最小间隔 | 想省显存，并压住越训越长的毛病 |

KTO 的名字来自行为经济学家卡尼曼和特沃斯基，借用了他们的前景理论：人对损失的感受比对收益更强。

## 和 RLHF 到底怎么选

双方都有扎实的证据。

**支持 DPO 的一边**：实现简单，稳定，算力省。Zephyr、Tülu 3 和 Llama 3 的后训练都用过它。对话风格、格式、语气这类目标，它通常够用。

**支持在线强化学习的一边**：DPO 学的是一批固定的旧回答，多半来自别的模型。模型自己会犯的错，数据里可能一条都没有。2024 年清华等机构的对比研究发现，把 PPO 的细节调好之后，它在从对话到代码竞赛的各项测试里都胜过 DPO，差距在难的代码题上尤其大。

折中的办法是把 DPO 做成循环：用当前模型采样，打分，凑成新的偏好对，再训练一轮。这样保住了简单的损失，也练到了自己的错误。

:::frontier 它如今在工具箱的哪一格
截至 2026 年，前沿推理模型的主力是带可验证奖励的在线强化学习，见 [[grpo-rlvr]]。DPO 退到了更合适的位置：低成本地调整风格与偏好，在小团队和中等算力的微调里仍是默认选项之一，图像生成模型的偏好微调也常用它的变体。
:::

DPO 留下的那句副标题值得记住：语言模型的概率里藏着一个奖励函数。可这个奖励来自人的一次次比较。如果连比较也交给 AI 来做，会发生什么？这是 [[constitutional-ai]] 的问题。

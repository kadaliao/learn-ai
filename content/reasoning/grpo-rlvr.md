---
tagline: '让一组答卷互相当参照，省掉那个最难训练的估分员，推理模型就此有了引擎'
takeaways:
  - 'GRPO 对同一题采样一组回答，用组内标准化分数当优势：$\hat A_i=\frac{r_i-\mathrm{mean}(r)}{\mathrm{std}(r)}$，不再需要价值网络。'
  - 'RLVR 用程序核对答案来给奖励：便宜、客观、难以讨好，但只适用于能核对的任务。'
  - '全对或全错的组优势为零，学不到东西，所以题目难度要卡在模型能力的边缘。'
  - '“RL 到底有没有教会新推理”仍有争论：怀疑方看 pass@k，支持方看长时间训练与组合技能。'
papers:
  - title: 'DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models'
    authors: Zhihong Shao, Peiyi Wang, Qihao Zhu 等
    year: 2024
    url: https://arxiv.org/abs/2402.03300
    note: 首次提出 GRPO
  - title: 'DAPO: An Open-Source LLM Reinforcement Learning System at Scale'
    authors: Qiying Yu, Zheng Zhang, Ruofei Zhu 等
    year: 2025
    url: https://arxiv.org/abs/2503.14476
    note: 公开了让 GRPO 在大规模上稳定工作的四个技巧
  - title: 'Understanding R1-Zero-Like Training: A Critical Perspective'
    authors: Zichen Liu, Changyu Chen, Wenjun Li 等
    year: 2025
    url: https://arxiv.org/abs/2503.20783
    note: 指出 GRPO 的长度偏差，提出 Dr. GRPO
  - title: 'Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?'
    authors: Yang Yue, Zhiqi Chen, Rui Lu 等
    year: 2025
    url: https://arxiv.org/abs/2504.13837
    note: 怀疑方的代表作，NeurIPS 2025 口头报告
  - title: 'ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models'
    authors: Mingjie Liu, Shizhe Diao, Ximing Lu 等
    year: 2025
    url: https://arxiv.org/abs/2505.24864
    note: 支持方的代表作，NeurIPS 2025
---
一位老师改作文，只能给分，不会写评语。他想知道一篇 70 分的作文算好还是差，于是请来一位“估分员”：看一眼题目，就猜这个班的平均水平是多少。高于预估的，表扬；低于的，批评。

估分员很难培养。题目千奇百怪，他自己也得读懂每道题才估得准，工资快赶上老师了。

有人提了个笨办法：别估了，让同一个学生把这道题写 16 遍，平均分不就有了吗？

这个笨办法叫 GRPO。它把 [[ppo|PPO]] 里那位昂贵的估分员，也就是价值网络（critic），直接请出了门。

## 从 PPO 里拿掉一个大模型

[[policy-gradient|策略梯度]] 的核心是**优势**：这个回答比平常水平好多少。PPO 用一个价值网络来预测“平常水平”。对大语言模型来说，价值网络往往和策略一样大，显存和算力各占一份。而且整篇回答写完才有一个分数，要它在写到一半时预测最终得分，本来就很难准。

2024 年 2 月，DeepSeek 的 DeepSeekMath 论文提出 **GRPO**（group relative policy optimization，组相对策略优化）。对同一道题 $q$，用当前策略采样一组 $G$ 个回答 $o_1,\dots,o_G$，分别得到奖励 $r_1,\dots,r_G$，优势就是组内的标准化分数：

$$
\hat A_{i}=\frac{r_i-\operatorname{mean}(r_1,\dots,r_G)}{\operatorname{std}(r_1,\dots,r_G)}
$$

同一个回答里的所有 token 共用这一个优势。

:::example 四份答卷，手算优势
一道题采样 4 个回答，只有第一个答对，奖励是 1、0、0、0。

- 平均值 $=0.25$。
- 标准差 $=\sqrt{(0.75^2+3\times0.25^2)/4}=\sqrt{0.1875}\approx0.433$。
- 答对的：$(1-0.25)/0.433\approx+1.73$。答错的：$(0-0.25)/0.433\approx-0.58$。

再看另一道题，4 个里对了 3 个：答对的只得 $+0.58$，唯一答错的得 $-1.73$。

难题上的一次成功备受奖励，容易题上的一次失误要重重挨罚。没有人告诉算法题目难易，它自己从组里看出来了。
:::

## 完整的目标函数

$$
\mathcal J(\theta)=\mathbb E\left[\frac1G\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\Big(\min\big(\rho_{i,t}\hat A_i,\;\operatorname{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\hat A_i\big)-\beta\,\mathrm{KL}\big[\pi_\theta\Vert\pi_{\text{ref}}\big]\Big)\right]
$$

其中 $\rho_{i,t}=\dfrac{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}\mid q,o_{i,<t})}$。从里往外读：

- $\rho_{i,t}$ 是新旧策略对同一个 token 的概率之比。1 表示没变，1.3 表示新策略更爱写它。
- $\operatorname{clip}$ 和 $\min$ 来自 PPO：比值一旦超出 $[1-\varepsilon,1+\varepsilon]$，继续推也没有额外好处，防止一步迈得太大。
- KL 项拴住策略，别离参考模型 $\pi_{\text{ref}}$ 太远，作用与 [[rlhf|RLHF]] 里相同。$\beta$ 是绳子的松紧。
- $\frac{1}{|o_i|}$ 按回答的长度取平均，$\frac1G$ 再对组取平均。
- 我们要**最大化** $\mathcal J$。写成损失时加个负号。

接着上面的例子：答对的回答里某个 token，$\rho=1.3$，$\varepsilon=0.2$，$\hat A=1.73$。未裁剪的值是 $1.3\times1.73\approx2.25$，裁剪后是 $1.2\times1.73\approx2.08$，取小的那个。这个 token 已经涨够了，本轮不再推它。

```python
def group_advantages(rewards, eps=1e-6):
    n = len(rewards)
    mean = sum(rewards) / n
    std = (sum((r - mean) ** 2 for r in rewards) / n) ** 0.5
    return [(r - mean) / (std + eps) for r in rewards]

print([round(a, 2) for a in group_advantages([1, 0, 0, 0])])  # [1.73, -0.58, -0.58, -0.58]
print(group_advantages([1, 1, 1, 1]))                         # 全是 0：全班都会，学不到东西
```

最后一行指出了实践中的关键：**全对或全错的组没有梯度**。题目必须卡在“有时会、有时不会”的地带。

## RLVR：让程序当裁判

GRPO 管的是怎么更新，奖励从哪来是另一个问题。数学题有标准答案，代码有测试用例，用一小段程序就能判对错。这叫**可验证奖励的强化学习**（RL with verifiable rewards，RLVR），名字来自 2024 年底的 Tülu 3 论文。

与奖励模型相比，它有三个好处：判断不带偏见，不会被长篇大论打动；几乎不花钱；策略走得再远，$1+1$ 仍然等于 2，裁判不会因为没见过而糊涂。所以 KL 的绳子可以放得很松，DAPO 等方法干脆把 $\beta$ 那一项去掉。

DeepSeek-R1-Zero 是最有名的示范：不做监督微调，直接对预训练底座用 GRPO 加规则奖励，AIME 2024 的正确率从 15.6% 升到 77.9%。它的故事在 [[reasoning-models]]。

:::pitfall “可验证奖励不会被钻空子”
程序不会被奉承，但会有漏洞。只核对最后一个数字，就会放过瞎蒙的答案；测试用例太少，模型会对着用例写死返回值。它把 [[reward-hacking|奖励破解]] 从“讨好人”变成了“找程序的漏洞”，没有让它消失。
:::

## DAPO：让它在大规模下跑稳

R1 公布了方法，许多关键细节却语焉不详。字节跳动与清华的团队按论文复现，用 Qwen2.5-32B 在 AIME 2024 上只拿到 30 分，而 DeepSeek 同规模的版本是 47 分。他们一步步排查，把补上的技巧全部公开，合称 DAPO，最终达到 50 分。四个技巧各治一种病：

| 技巧 | 病症 | 药方 |
|---|---|---|
| 放宽上界裁剪 | 模型越训越单调，不再探索 | 上界放到 0.28，下界保持 0.2，让小概率 token 有机会涨上来 |
| 动态采样 | 全对或全错的组浪费算力 | 丢掉这些组，一直采到凑满有用的 |
| token 级损失 | 长回答里的每个 token 分量太轻 | 把所有 token 放在一起取平均 |
| 超长惩罚 | 写到长度上限被截断，对错难分 | 过滤掉，或随长度渐进扣分 |

同一时期的 Dr. GRPO 从公式里找出另一处偏差。看 $\frac{1}{|o_i|}$：答错的回答优势为负，写得越长，每个 token 分到的惩罚越轻。模型于是学会了一种怪癖：**不会做的题就多写点**。去掉长度归一化和除以标准差这两处，这种膨胀便随之缓解。

## RL 真的教会了推理，还是只教会了发挥

这是 2025 年以来最热闹的一场争论。

**怀疑方。** 清华的 Yue 等人换了一把尺子。平时比的是单次正确率（pass@1），他们改看 **pass@k**：采样 $k$ 次，至少对一次的比例。$k$ 小时，RL 训练过的模型领先；$k$ 增大到几十、几百次，没训练过的底座反而追上并超过。他们由此认为，RL 主要让模型更稳定地说出**本来就会**的解法，还顺便丢掉了一些冷门却有用的路子。

:::intuition 用数字理解这把尺子
底座单次只有 2% 的机会答对。采样 256 次，至少对一次的概率是 $1-0.98^{256}\approx0.994$。它“会”，只是极少说出口。RL 可以把 2% 提到 60%，对用户是天壤之别，但按 pass@256 来看几乎没有变化。

若底座的概率真的是 0，采样多少次都是 0。争论的焦点就在：RL 能不能点亮这些零？
:::

还有更让人不安的结果。Shao 等人发现，用**随机**给出的奖励训练 Qwen2.5-Math-7B，MATH-500 也能提高 21.4 个百分点，用真实奖励是 29.1。同样的把戏在 Llama3 和 OLMo2 上多半失灵。他们的解释是，裁剪机制会放大模型原有的高概率习惯。另有研究指出，Qwen2.5 在常用数学测试集上可能存在数据污染。教训是：只在一个模型家族上得到的“RL 提升”，要打个问号。

**支持方。** 英伟达的 ProRL 认为，大家训练得太短了。他们把训练拉长，任务扩展到逻辑谜题等多个领域，并定期重置参考模型。结果有些谜题，底座无论采样多少次都是零分，训练后的模型却能稳定通过。（要留意，他们的起点是一个 15 亿参数、已经蒸馏过推理能力的小模型，换成大模型是否同样成立，还需要更多证据。）2026 年初的一项研究给出一种机制：RL 把每个小步骤的成功率磨高，多步连乘之后，原先几乎不可能走通的长链条就走通了。

**条件派。** 2025 年底的一项受控实验用人工合成的任务从头训练模型，发现关键在底座：如果预训练里有过基本技能的种子，RL 能帮它推广到更难的组合；如果一点都没有，RL 也变不出来。

现在能说得比较稳的是：RL 极大提高了模型调用已有能力的可靠性，在长时间训练、任务合适时能组合出新的解法；它难以凭空补上底座完全缺失的知识。至于“组合出新解法”算不算“新的推理能力”，各方用的定义并不相同，部分分歧就来自这里。

## 这台引擎开向哪里

:::frontier 2025 到 2026 年的演变
GRPO 家族仍是主力。DeepSeek-V4 用 GRPO 分别训练不同领域、不同思考强度的专家，再用 [[distillation|在线策略蒸馏]] 合为一体。对话、写作这类没有标准答案的任务，做法是写出评分细则，让会推理的模型逐条核对，把“不可验证”变成“大致可验证”。训练环境也从一问一答，扩展到会操作代码库和浏览器的 [[agent-loop|智能体]]。
:::

还有一个老问题跟着规模一起变大：一篇几万 token 的思考，最后只换来一个 0 或 1，平摊到每个 token 上，信息稀薄得可怜。怎样给过程更细的反馈又不被钻空子，正是 [[process-verifiers]] 想解决的事。

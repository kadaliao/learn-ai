---
tagline: '把 16 位的小数压成 4 位，模型瘦到四分之一，却几乎没变笨。凭什么？'
takeaways:
  - '量化用整数近似小数：$q=\operatorname{round}(x/s)+z$，$s$ 是缩放因子，$z$ 是零点。'
  - '难点在离群值：一个特别大的数会撑大刻度，把其余数字挤进少数几格。逐组缩放能缓解。'
  - 'GPTQ 用后面的权重补偿前面的舍入误差，AWQ 保护会遇到大激活值的通道，QAT 在训练时就习惯低精度。'
  - '权重大小约等于参数量乘以比特数再除以 8，外加缩放因子的开销。'
  - '主流做法已从“训练后再压缩”走向“训练时就用低精度”，2026 年已有不少旗舰以 4 位格式发布。'
papers:
  - title: 'LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale'
    authors: Tim Dettmers, Mike Lewis, Younes Belkada, Luke Zettlemoyer
    year: 2022
    url: https://arxiv.org/abs/2208.07339
    note: 发现大模型激活里的离群特征
  - title: 'GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers'
    authors: Elias Frantar, Saleh Ashkboos, Torsten Hoefler, Dan Alistarh
    year: 2022
    url: https://arxiv.org/abs/2210.17323
    note: 逐列量化并补偿误差
  - title: 'AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration'
    authors: Ji Lin et al.
    year: 2023
    url: https://arxiv.org/abs/2306.00978
    note: 按激活值大小保护重要通道
  - title: 'The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits'
    authors: Shuming Ma et al.
    year: 2024
    url: https://arxiv.org/abs/2402.17764
    note: BitNet b1.58，权重只取三个值
  - title: Pretraining Large Language Models with NVFP4
    authors: NVIDIA
    year: 2025
    url: https://arxiv.org/abs/2509.25149
    note: 用 4 位浮点做预训练
---
一个 700 亿参数的模型，用 16 位存是 140 GB，要两张 H100 才装得下。压成 4 位，只剩 35 GB 多一点，一台内存够大的笔记本就能跑。

每个数字从 65536 种取值变成 16 种，丢掉了绝大部分信息。奇怪的是，回答几乎看不出差别。

这说明那些小数点后面的位数，模型本来就没怎么用。**量化**（quantization）就是把它们找出来扔掉的手艺。

## 一把刻度更粗的尺子

量化就是换一把粗尺子量东西。先定刻度 $s$，再把每个数四舍五入到最近的刻度：

$$
q = \operatorname{round}\!\left(\frac{x}{s}\right) + z,\qquad \hat x = s\,(q - z)
$$

$x$ 是原来的数，$q$ 是存下来的整数，$\hat x$ 是还原值。$z$ 叫**零点**，表示真正的 0 对应哪个整数。

- **对称量化**：$z=0$，刻度左右对称。简单快，适合以 0 为中心的权重。
- **非对称量化**：$z\neq0$，刻度可以整体平移，适合只有正数或明显偏向一边的激活值。

:::example 手算 INT4 对称量化
权重 $(-1.4,\ 0.33,\ 0.88,\ 0.05)$，INT4 对称取 $-7$ 到 $7$。
1. 最大绝对值 1.4，刻度 $s=1.4/7=0.2$。
2. 除以刻度并取整：$-7,\ 1.65\to2,\ 4.4\to4,\ 0.25\to0$。
3. 还原：$-1.4,\ 0.4,\ 0.8,\ 0$。
4. 误差：$0,\ 0.07,\ -0.08,\ -0.05$，都不超过半格，也就是 0.1。
:::

现在把一整组权重放到这把尺子下面。从 FP32 一路压到 INT8、INT4、INT2 和三值，盯住直方图怎样变成一根根柱子；然后切换“逐张量”和“逐通道”，看误差掉了多少。

:::lab quantize-lens

## 一个大个子毁掉整张合影

拍合影时，如果有个三米高的人，镜头就得拉远，其他人都变成小点。量化也这样。

假设上面的例子里混进一个 14.0。刻度变成 $14/7=2$，原来四个数除以 2 再取整，得到 $-1,0,0,0$。三个数直接归零，信息全没了。

对付的办法是**别让所有人用同一把尺子**：

- **逐张量**：整个矩阵一个刻度，最省，最怕离群值。
- **逐通道**：每行或每列一个刻度。
- **逐组**：每 32 个、128 个数一个刻度，大个子只影响自己那一小组。

刻度本身也要占地方。每 16 个 4 位数配一个 8 位刻度，平均每个数是 $4+8/16=4.5$ 位。英伟达的 **NVFP4** 大致就是这样，用的还是 4 位浮点而不是整数，取值中间密、两头疏，更贴合权重的分布。

2022 年 Tim Dettmers 等人发现，大模型的激活值里有少数维度特别大，最多能到其他维度的 20 倍左右，而且模型离不开它们。他们的 LLM.int8() 把这些维度单独用 16 位算，其余用 8 位，让 1750 亿参数的模型几乎无损地跑在 8 位上。

## 舍入也有学问：GPTQ 与 AWQ

直接四舍五入，到 8 位还行，到 4 位就开始掉分。**训练后量化**（post-training quantization, PTQ）的各种方法，都在想办法把误差藏到不要紧的地方。它们只需要几百条样本文本，不用重新训练。

**GPTQ** 的思路是补偿。它一列一列地量化，每压完一列，就算出输出偏了多少，然后微调还没压的那些列，把偏差补回来。

**AWQ** 的思路是保护。它观察哪些通道会遇到大的激活值。权重误差要乘上激活值才变成输出误差，所以遇到大激活的那百分之一左右的权重格外重要。AWQ 先把它们放大再量化，让它们分到更细的相对刻度，然后在另一头缩回去。

:::intuition 会打包行李的人
四舍五入是把每件衣服都压扁。GPTQ 发现左边鼓了，就把右边塞得平一点。AWQ 先问哪件是明天面试要穿的，单独放平。
:::

你在模型下载页常看到的 **GGUF** 是 llama.cpp 使用的文件格式，里面可以装各种位数。`Q4_K_M` 表示以 4 位为主、分组量化的中等配置，部分重要的层用更高位数，平均下来接近每个权重 5 位。

## 从小就习惯：量化感知训练

如果能改训练过程，就有更强的办法。**量化感知训练**（quantization-aware training, QAT）在前向计算时假装已经量化，让模型在训练中适应误差。

有个小障碍：取整函数的导数几乎处处为 0，梯度传不回去。常用的招数叫**直通估计**（straight-through estimator）：反向时假装取整那一步不存在，梯度直接穿过去。数学上不严谨，实践中很好用。

```python
import torch

def fake_quant(x, bits=4):
    qmax = 2 ** (bits - 1) - 1
    s = x.detach().abs().max() / qmax
    q = torch.clamp(torch.round(x / s), -qmax, qmax) * s
    return x + (q - x).detach()   # 前向用 q，反向当作恒等函数

w = torch.tensor([-1.4, 0.33, 0.88, 0.05], requires_grad=True)
y = fake_quant(w)
y.sum().backward()
print(y.detach())   # 约 [-1.4, 0.4, 0.8, 0.0]
print(w.grad)       # 全是 1，梯度照常通过
```

极端的例子是微软的 **BitNet b1.58**：权重只取 $-1,0,1$ 三个值，乘法变成加减法。$\log_2 3\approx1.58$，名字由此而来。它必须从头这样训练，把现成的模型硬压成三值会严重损坏。2025 年微软放出了一个约 20 亿参数的版本，更大规模的公开验证仍然很少。

## 到底省了多少

| 位数 | 70B 权重 | 还需要留意 |
|---|---|---|
| FP16 / BF16 | 140 GB | 基准 |
| INT8 / FP8 | 70 GB | 通常几乎无损 |
| 4 位（含刻度约 4.5 位） | 约 39 GB | 好方法下损失小，推理题更敏感 |
| 2~3 位 | 约 18~26 GB | 明显变差，适合将就 |

节省的不止容量。生成速度受制于读内存的速度，见 [[gpu-accelerators]]。权重小到四分之一，单用户的生成速度上限就提高到接近 4 倍。

权重之外，[[kv-cache|KV 缓存]]也能量化。激活值的动态范围大，通常最难压。

:::frontier 截至 2026 年 12 月：低精度成了出厂设置
几个旗舰直接以低精度发布。DeepSeek-V4 的专家权重是 FP4，多数其他参数是 FP8；Kimi K3 从监督微调阶段起做 QAT，权重 4 位、激活 8 位。DeepSeek-V4.1-Flash 连主要的 KV 缓存都用 4 位存。

预训练也在往下走。英伟达用 NVFP4 训练了 550B 的 Nemotron 3 Ultra，报告里的消融实验显示，与 BF16 相比训练损失的相对差距平均低于 0.4%。它的 4 位推理版从 1121 GB 压到 352 GB。代价也写在模型卡上：Terminal-Bench 2.1 从 56.4 降到 53.9，SWE-bench Verified 从 70.7 降到 69.5。
:::

## 怎么知道压坏了没有

:::pitfall “困惑度没变，所以没有损失”
困惑度看的是平均表现，见 [[language-modeling]]。压坏的地方常在少数关键步骤：长推理里算错一个数，工具调用漏一个括号，小语种突然变差。要用自己的任务测，尤其是长输出的任务。一步的错误率从 0.1% 升到 0.2%，走一千步之后，全对的概率从约 37% 降到约 14%。
:::

挑位数的实用顺序：先试 8 位，几乎不用担心；显存不够再试带分组刻度的 4 位；宁可用大一号模型的 4 位版，通常也好过小一号模型的 16 位版。低于 3 位，先想想是不是该换个小模型。

想把模型塞进手机，光量化还不够，见 [[edge-deployment]]。想在 4 位的底座上做微调，见 [[lora-peft|QLoRA]]。

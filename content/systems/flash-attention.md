---
tagline: '一次乘法都没少算，却快了好几倍：省下来的全是在路上跑的时间'
takeaways:
  - 'FlashAttention 是精确算法，结果与标准注意力相同，省的是显存读写，不是计算。'
  - '它把注意力切成小块，在片上高速缓存里算完，从不把 $N\times N$ 的分数矩阵写回显存。'
  - '分块的关键是在线 softmax：边走边维护最大值与归一化和，遇到新最大值就给旧结果打折。'
  - '显存占用从 $O(N^2)$ 降到 $O(N)$，长上下文因此变得可行。'
  - '编译器能自动融合算子，但最关键的内核仍常由人按硬件特点手工打磨。'
papers:
  - title: 'FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness'
    authors: Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré
    year: 2022
    url: https://arxiv.org/abs/2205.14135
    note: 提出 IO 感知的分块精确注意力
  - title: 'FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning'
    authors: Tri Dao
    year: 2023
    url: https://arxiv.org/abs/2307.08691
    note: 改进任务划分，在 A100 上再快约一倍
  - title: 'FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision'
    authors: Jay Shah et al.
    year: 2024
    url: https://arxiv.org/abs/2407.08608
    note: 面向 H100，利用异步执行与 FP8
  - title: 'FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling'
    authors: Ted Zadouri et al.
    year: 2026
    url: https://arxiv.org/abs/2603.05451
    note: 面向 Blackwell，瓶颈从乘法转移到了 softmax
---
2022 年之前，研究者为了让注意力变快，发明了几十种近似算法，理论上把计算量砍掉一大半。奇怪的是，很多方法在真实的 GPU 上并没有更快。

这时斯坦福的博士生 Tri Dao 等人反过来做。他们一次乘法都没省，反而多算了一些，结果快了好几倍，答案还是精确的。

所有人都在优化计算，而时间其实花在了别处。

## 厨师在跑腿

GPU 里的存储分好几层，越快的越小。以 A100 为例，论文给出的数量级是：

| 层级 | 容量 | 带宽 |
|---|---|---|
| 片上 SRAM | 每个核心约 192 KB，全片约 20 MB | 约 19 TB/s |
| HBM 显存 | 40 GB | 约 1.5 TB/s |
| 主机内存 | 1 TB 以上 | 约 12.8 GB/s |

片上比显存快十几倍，但小了两千倍。见 [[gpu-accelerators]]。

标准做法把注意力拆成一串独立的操作：算 $QK^\top$，写回显存；读出来做 softmax，写回；再读出来乘 $V$，写回。中间那张分数表有 $N\times N$ 那么大。

:::intuition 厨房和仓库
灶台很快但只有一小块台面，食材放在楼下仓库。标准做法是：切完菜送回仓库，再取上来下锅，炒完送回仓库，再取上来装盘。FlashAttention 每次只拿一小份食材，在台面上切好、炒好、装好盘，一趟搞定。菜没有少炒，楼梯少跑了。
:::

:::example 那张表有多大
$N=8192$，32 个头，每个分数 2 字节：$8192^2\times2\times32\approx4.3$ GB，这只是一层。
而查询、键、值本身，每个头 128 维时，三份合计只有 $3\times8192\times32\times128\times2\approx0.2$ GB。
绝大部分搬运，都是为了一张用完就扔的表。
:::

## 拦路虎：softmax 要看全行

想法简单：把 $Q$ 和 $K$ 切成小块，每次只在片上算一小格分数，马上乘上对应的 $V$，累加进结果，分数就地扔掉。

卡住的是 softmax。它的分母要对整行求和，只看见一小块时，怎么知道分母是多少？

答案是**先记账，后结算**。为了数值稳定，softmax 通常先减去最大值 $m$：

$$
\text{输出} = \frac{\sum_j e^{s_j-m}\,v_j}{\sum_j e^{s_j-m}}
$$

每处理一块，只维护三样东西：目前的最大值 $m$，分母 $\ell$，分子 $o$。来了新的一块，最大值变成 $m'$，就把旧账乘上 $e^{m-m'}$ 再继续加：

$$
\ell \leftarrow \ell\, e^{m-m'} + \sum_{j\in\text{新块}} e^{s_j-m'},\qquad
o \leftarrow o\, e^{m-m'} + \sum_{j\in\text{新块}} e^{s_j-m'}v_j
$$

:::example 两块算完，和一次算完一样
分数 $(2,1\,|\,4)$，值 $(10,20\,|\,30)$，竖线是分块的位置。

- 第一块：$m=2$，$\ell=1+e^{-1}=1.368$，$o=10+0.368\times20=17.358$。
- 第二块：$m'=4$，旧账打折 $e^{-2}=0.1353$。
  $\ell=1.368\times0.1353+1=1.185$，$o=17.358\times0.1353+30=32.349$。
- 结算：$32.349/1.185\approx27.30$。

直接算：$(e^2\cdot10+e^1\cdot20+e^4\cdot30)/(e^2+e^1+e^4)\approx27.30$。一样。
:::

```python
import math

def online_attention(scores, values, block=2):
    m, l, o = -math.inf, 0.0, 0.0
    for i in range(0, len(scores), block):
        s, v = scores[i:i+block], values[i:i+block]
        new_m = max(m, *s)
        k = math.exp(m - new_m)          # 旧账打折；首轮为 0
        w = [math.exp(x - new_m) for x in s]
        l = l * k + sum(w)
        o = o * k + sum(a * b for a, b in zip(w, v))
        m = new_m
    return o / l

print(round(online_attention([2, 1, 4], [10, 20, 30]), 2))  # 27.3
```

反向传播原本也要用到那张表。FlashAttention 选择重算：从 $Q$、$K$ 在片上再算一遍分数，比从显存里读回来还快。

## 多算了，反而快

论文里有一组很有说服力的数字，在 GPT-2 上比较一次训练计算：

| | 标准注意力 | FlashAttention |
|---|---|---|
| 运算量（GFLOP） | 66.6 | 75.2 |
| 显存读写（GB） | 40.3 | 4.4 |
| 耗时（毫秒） | 41.7 | 7.3 |

运算多了 13%，读写少了约 9 倍，时间少了近 6 倍。

更深远的变化在显存。分数表不再落地，占用从随长度平方增长变成线性增长。2022 年时主流模型的上下文多在两千到四千 token，之后几年一路涨到几万、几十万，它是不可少的地基之一。不过它没有减少计算量，$N^2$ 的运算还在。要连运算也省，得改注意力本身，见 [[efficient-attention]]。

:::pitfall “FlashAttention 是一种近似注意力”
它和稀疏注意力、线性注意力不是一类。同样的输入，它与标准实现的结果只差浮点舍入。所以框架可以直接替换，不需要重新训练模型。PyTorch 的 `scaled_dot_product_attention` 就会在条件合适时自动选用这类内核。
:::

## 每换一代芯片，就要重写一次

- **第二版**（2023，A100）：重新安排怎样把活分给几千个线程，再快约一倍。
- **第三版**（2024，H100）：矩阵单元和 softmax 单元可以同时开工，于是排成流水线交替进行，比第二版快 1.5 到 2 倍。
- **第四版**（2026 年 3 月，Blackwell）：新芯片的矩阵算力翻倍，片上带宽和指数运算单元却没跟上。

第四版的处境很有意思。乘法太快了，softmax 里的 $e^x$ 成了新瓶颈。作者的对策是用普通的乘加单元，以多项式来近似计算指数（精度足够，结果仍视为精确），并且只在最大值明显变化时才给旧账打折。论文报告在 B200 上最高达到每秒 1613 万亿次运算，利用率 71%，比英伟达的 cuDNN 9.13 最多快 1.3 倍，比用 Triton 写的版本最多快 2.7 倍。

这是性能优化的常态：打掉一个瓶颈，下一个就露出来。动手之前先**测量**，看时间究竟花在哪。

## 内核、编译器和手艺

在 GPU 上跑的一小段程序叫**内核**（kernel）。PyTorch 默认一个操作一个内核，逐个执行，中间结果都要落地。

编译器能把几个操作**融合**成一个，省掉往返：

```flow
Python 模型代码 -> 计算图 | 抓取操作与依赖 -> 融合与重排 | 少落地，少启动 -> 生成内核 | 针对具体芯片 -> 执行
```

- **torch.compile**：PyTorch 2.0 引入，加一行就能用。
- **XLA**：谷歌的编译器，JAX 和 TPU 的底座。
- **Triton**：2019 年 Philippe Tillet 等人提出，用类似 Python 的语法按“块”写 GPU 程序，不必操心每个线程。torch.compile 的 GPU 后端就会生成 Triton 代码。

编译器擅长把相邻的小操作粘在一起。但“在线 softmax”这种要改写算法本身的主意，至今主要靠人想出来。FlashAttention-4 的论文标题里有“算法与内核流水线协同设计”，说的就是这件事。

:::frontier 截至 2026 年 12 月
手写内核的门槛在降低。FlashAttention-4 全部用嵌在 Python 里的 CuTe DSL 写成，作者称编译比过去的 C++ 模板快 20 到 30 倍。DeepSeek 也在报告里介绍，用领域专用语言 TileLang 开发内核，并把 MoE 的计算、通信和内存访问揉进同一个融合内核。另一条正在被尝试的路，是让编程智能体来写和调内核，验证标准很清楚：结果对不对，跑得快不快。
:::

## 从这里带走什么

看到“算法复杂度更低”的论文，多问一句：在真实机器上更快吗？反过来，某段程序慢，先查数据搬了几趟，再考虑少算几次。

训练里的 [[distributed-training|通信]]、推理里的 [[kv-cache|KV 缓存]]，本质上都是同一个主题：让数据少走路。

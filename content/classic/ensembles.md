---
tagline: '一群平庸的树投票，能打败一位天才；在表格数据上，它们至今是难缠的对手'
takeaways:
  - 'Bagging 并行训练再平均，主要降低方差；Boosting 串行纠错，主要降低偏差。'
  - '平均的收益取决于成员之间的相关性：犯同样的错，人再多也没用。'
  - '梯度提升的每棵新树，拟合的是当前损失的负梯度；平方损失下就是残差。'
  - '表格数据先跑一个调好的 GBDT，再谈深度模型；表格基础模型正在追上来。'
papers:
  - title: 'Random Forests'
    authors: Leo Breiman
    year: 2001
    url: 'https://doi.org/10.1023/A:1010933404324'
    note: 随机森林的定型之作
  - title: 'Greedy Function Approximation: A Gradient Boosting Machine'
    authors: Jerome H. Friedman
    year: 2001
    note: 把提升法解释成函数空间里的梯度下降
  - title: 'XGBoost: A Scalable Tree Boosting System'
    authors: Tianqi Chen, Carlos Guestrin
    year: 2016
    url: 'https://arxiv.org/abs/1603.02754'
    note: 让梯度提升又快又稳的工程与算法
  - title: 'Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data?'
    authors: Grinsztajn, Oyallon, Varoquaux
    year: 2022
    url: 'https://arxiv.org/abs/2207.08815'
    note: 用系统实验回答“树为什么还赢”
  - title: 'TabPFN-2.5: Advancing the State of the Art in Tabular Foundation Models'
    authors: Grinsztajn 等（Prior Labs）
    year: 2025
    url: 'https://arxiv.org/abs/2511.08667'
    note: 向提升树发起挑战的表格基础模型
---
1906 年，英国普利茅斯的牲畜集市上，大约八百人花钱竞猜一头牛屠宰后的净重。猜测有高有低，相差很远。统计学家高尔顿把 787 张有效票收集起来，发现中位数是 1207 磅，与公布的 1198 磅相差不到 1%。

一群人各自出错，合起来却很准。前提是他们别互相抄答案。

把人换成 [[decision-trees|决策树]]，就是**集成学习**（ensemble learning）。

## 投票的数学

:::example 25 个平庸的分类器
假设有 25 个分类器，每个错误率 35%，而且彼此独立。多数表决出错，要求至少 13 个同时错：

$$
\sum_{k=13}^{25}\binom{25}{k}0.35^k\,0.65^{25-k}\approx0.06
$$

错误率从 35% 降到约 6%。
:::

关键词是**独立**。如果 25 个模型一模一样，投票后还是 35%。对数值预测，这件事可以写得更清楚。设每个模型的方差是 $\sigma^2$，两两相关系数是 $\rho$，$B$ 个模型取平均后的方差是：

$$
\rho\,\sigma^2+\frac{1-\rho}{B}\,\sigma^2
$$

取 $\sigma^2=1$，$\rho=0.3$，$B=100$，得 $0.3+0.007=0.307$。再加一万棵树，也降不到 0.3 以下。想继续进步，得让成员**更不一样**。

## 随机森林：故意蒙上一只眼睛

怎样用同一份数据种出不同的树？布雷曼（Leo Breiman）用了两招：

1. **自助采样**（bootstrap）：每棵树从 $n$ 个样本里有放回地抽 $n$ 次。平均有约 36.8% 的样本没被抽中。这样训练再汇总，叫 **bagging**。
2. **随机特征**：每次分裂只准看随机挑出的一小部分特征。否则每棵树的第一刀都会选同一个最强特征，长得太像。

第二招让单棵树变弱，却让整片森林变强，因为 $\rho$ 降下来了。

没被抽中的样本也不浪费，拿来测试那棵树，就得到不必另留验证集的**袋外误差**。

随机森林省心：树的棵数多了不会过拟合，只会更慢，默认参数常常就不错。

## 提升法：接力改错题

另一条路是让模型排队，后一个专攻前一个没做好的地方，这叫**提升法**（boosting）。

它源自一个理论问题。1980 年代末，卡恩斯（Michael Kearns）和瓦利安特（Leslie Valiant）问：只比瞎猜好一点的弱学习器，能否组合成任意准确的强学习器？夏皮尔（Robert Schapire）1990 年证明可以。他和弗罗因德（Yoav Freund）随后做出了实用的 AdaBoost：每一轮把做错的样本加重，逼下一个模型盯着它们。

弗里德曼（Jerome Friedman）给出了更通用的视角：**梯度提升**。模型是许多小树之和，每一步加上一棵新树 $h_m$：

$$
F_m(x)=F_{m-1}(x)+\eta\,h_m(x)
$$

$h_m$ 去拟合损失对当前预测的负梯度，$\eta$ 是学习率。用平方损失时，负梯度就是残差，也就是还差多少。它是 [[optimization|梯度下降]]，只不过每走一步不是改参数，而是添一棵树。

:::example 手算一轮梯度提升
三套房子，真实价格是 10、12、20。

1. 起点用平均值 14，残差是 −4、−2、6，平方和 $16+4+36=56$。
2. 训练一棵只切一刀的树，它把前两套分到一边（均值 −3），第三套单独一边（均值 6）。
3. 取 $\eta=0.5$，更新预测：$14-1.5=12.5$，$12.5$，$14+3=17$。
4. 新残差是 −2.5、−0.5、3，平方和 $6.25+0.25+9=15.5$。

一轮就从 56 降到 15.5。下一棵树继续去追剩下的残差。
:::

代价是它会**过拟合**：只要一直加树，就会去追逐噪声。常规做法是小学习率、浅树，加上早停。

| | 随机森林 | 梯度提升 |
|---|---|---|
| 训练方式 | 并行，各长各的 | 串行，后面修正前面 |
| 单棵树 | 深，偏差低、方差高 | 浅，偏差高、方差低 |
| 主要压低 | 方差 | 偏差 |
| 树太多时 | 只是变慢 | 可能过拟合 |
| 调参 | 省心 | 讲究，上限通常更高 |

## XGBoost、LightGBM、CatBoost

2014 年起，陈天奇的 XGBoost 在数据竞赛里流行开来。它在目标里加入对叶子数和叶子取值的惩罚，用到二阶导数，自动为缺失值选方向，并把工程做到极致。论文统计，2015 年 Kaggle 公布的 29 份冠军方案里，17 份用了它。

微软的 LightGBM 把数值装进直方图，优先生长收益最大的叶子，更快也更省内存。Yandex 的 CatBoost 专门处理类别特征，避免编码时偷看标签。三者的精度差距，往往小于特征做得好不好带来的差距。

```python
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
for model in [DecisionTreeClassifier(random_state=0),
              RandomForestClassifier(300, random_state=0),
              HistGradientBoostingClassifier(random_state=0)]:
    print(type(model).__name__, round(cross_val_score(model, X, y, cv=5).mean(), 3))
```

## 为什么表格数据上树这么强

图像和语言早已被深度网络占领，银行、保险、电商后台的表格却长期由提升树把守。2022 年一项研究在约一万样本规模的数据集上系统比较，发现树仍然领先，并追查了原因：

- **表格里有很多没用的列**。树会直接无视它们，全连接网络更容易受干扰。
- **规律常常是突变的**。年满 18 岁、余额低于 0，这些是台阶，不是斜坡。网络偏爱平滑函数。
- **每一列各有含义**。身高和邮编之间没有像素那样的邻里关系，网络的结构优势用不上。

再加上训练只要几秒到几分钟，不需要 GPU，不用标准化，难怪它是工业界的默认首选。

:::frontier 挑战者来了
表格基础模型换了思路：先在海量人工合成的表格上预训练，遇到新数据时把整张训练表当作提示，一次前向计算直接给出答案。TabPFN 的第二版 2025 年登上《自然》，面向一万行以内的小数据；同年 11 月的 2.5 版宣称在 TabArena 基准上超过调好的树模型，2026 年 5 月的第三版把规模推到百万行。这些结果主要由开发团队自己报告，速度、许可证和真实业务中的稳定性还需自己验证。
:::

## 别被它骗了

- **不会外推**。树的预测是叶子里训练值的平均。训练数据里房价最高 500 万，它几乎不可能预测出 800 万。有增长趋势的时间序列，要先去掉趋势。
- **特征重要性有偏**。按分裂增益算出的重要性偏爱取值多的特征，两个相似特征还会互相分票。更稳妥的是在验证集上打乱某一列，看成绩掉多少。
- **分数太高先查泄漏**。提升树特别擅长榨干任何线索，包括不该有的线索，见 [[generalization]]。

:::pitfall “模型越多越好”
Netflix 大奖的冠军方案混合了几百个模型，公司最终没有整体上线，见 [[recommender]]。多一个模型，就多一份延迟、监控和出错的可能。先问那 0.1% 的提升值多少钱。
:::

同一个原理还在别处反复出现。让大语言模型对一道题作答多次再投票，也是在用多样性压低方差，见 [[search-self-consistency]]。高尔顿的那头牛，至今还在被人称重。

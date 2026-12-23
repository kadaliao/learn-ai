---
tagline: '模型只会写字，但它写下的字可以变成一次搜索、一笔查询、一封邮件'
takeaways:
  - '模型从不亲自执行工具。它写出“调用谁、参数是什么”，由你的程序执行，再把结果作为新文字交还给它。'
  - '工具说明就是提示词：写清做什么、何时用、何时不用、返回什么、有哪些限制。'
  - '报错要写给模型看：错在哪里、怎样改、能不能重试。一句“400”只会引来原样重试。'
  - 'MCP 统一了接工具的插口，Skills 打包做事的方法，A2A 让不同的智能体对话。三者各管一层。'
  - '工具一多，定义会吃掉上下文，选择也会变差。按需加载、合并同类、控制返回长度。'
papers:
  - title: 'Toolformer: Language Models Can Teach Themselves to Use Tools'
    authors: Timo Schick 等
    year: 2023
    url: 'https://arxiv.org/abs/2302.04761'
    note: 让模型自己标注哪里该调用工具，再用这些数据微调
  - title: 'Gorilla: Large Language Model Connected with Massive APIs'
    authors: Shishir G. Patil 等
    year: 2023
    url: 'https://arxiv.org/abs/2305.15334'
    note: 训练模型写出正确的 API 调用，后续发展出函数调用排行榜
  - title: 'Model Context Protocol Specification, 2026-07-28'
    authors: MCP 社区
    year: 2026
    url: 'https://modelcontextprotocol.io/specification/2026-07-28/changelog'
    note: 改为无状态核心后的规范与变更清单
  - title: Writing effective tools for agents
    authors: Anthropic
    year: 2025
    url: 'https://www.anthropic.com/engineering/writing-tools-for-agents'
    note: 工具命名、返回内容、报错写法的实践经验
---
问一个没有工具的模型：“现在几点？”它答不出来。它的世界停在训练结束那天，也没有手表。

给它一行说明：“你可以写 `get_time(timezone)`，我会替你执行并告诉你结果。”它就写下 `get_time("Asia/Shanghai")`。你的程序看到这行字，去查钟，把“14:32”贴回对话。模型接着说：“现在是下午两点三十二分。”

整个智能体时代，就建立在这个小小的约定上。

## 一次调用的完整来回

```flow
用户提问 -> 模型 | 决定用哪个工具，写出参数 -> 你的程序 | 校验、授权、执行 -> 模型 | 读到结果，继续或作答 -> 用户
```

最容易误解的一点：**模型没有执行任何东西**。它输出的是一段结构化文字，动手的是外面的程序。所以校验、权限、审计都该放在程序里，那是你能完全控制的地方。

早期要靠巧妙的提示词，从自由文字里抠出调用。2023 年初的 Toolformer 则让模型自己在文章里试着插入调用，只保留确实有助于预测后文的那些，再拿来微调。同年 6 月，OpenAI 在接口里推出函数调用，各家相继跟进：模型经过专门训练，参数用 JSON 写，格式可以由 [[decoding|受约束解码]] 保证。

## 工具说明是写给模型的文档

先看一个会出事的定义：

```json
{"name": "search", "description": "搜索订单",
 "input_schema": {"type": "object",
   "properties": {"q": {"type": "string"}, "d": {"type": "string"}}}}
```

`q` 填订单号还是姓名？`d` 是日期还是天数？模型只能猜。改一版：

```json
{
  "name": "orders_search",
  "description": "按条件查找订单，返回匹配订单的摘要，最多 20 条，按下单时间倒序。用户询问订单状态、但没给出订单号时使用。已知订单号时改用 orders_get。只能查最近 12 个月；更早的订单会返回空列表，这不代表订单不存在。",
  "input_schema": {
    "type": "object",
    "properties": {
      "customer_phone": {"type": "string", "description": "11 位手机号，不含空格，如 13800001234"},
      "placed_after": {"type": "string", "description": "起始日期（含），格式 YYYY-MM-DD"},
      "status": {"type": "string", "enum": ["pending", "shipped", "delivered", "refunded"]}
    },
    "required": ["customer_phone"],
    "additionalProperties": false
  }
}
```

新版多出来的每句话都在预防一种错误：选错工具、填错格式、误读空结果。能用枚举就别用自由文本，能让错误根本填不进去最好。

:::intuition 给新同事一把陌生的钥匙
你递给新人一把钥匙，只说“开门用的”，他会去试每一扇门。说清楚“这是三楼库房的，机房别用它，拧不动时逆时针半圈”，他一次就能开对。
:::

工具也不该照搬后台接口。人写程序时，`list_users`、`list_events`、`create_event` 三步串起来很自然；模型每多一步就多一次出错机会，也多吞一堆中间数据。直接提供 `schedule_event`，把查空闲时间的活放进工具内部，更稳也更省。

## 报错也是提示词

工具失败是常态。关键在于模型能从失败里读到什么。

:::example 同一个错误，两种写法
坏的：`{"error": "400 Bad Request"}`。模型多半原样再试一次，然后再一次。

好的：

```json
{"is_error": true, "retryable": false,
 "message": "placed_after 不能晚于今天（2026-12-23），收到 2027-01-05。请改用过去的日期，或省略该参数。"}
```

模型读完，下一步就能改对。
:::

几条实用的约定：

- **能不能重试要写明**。超时可以重试，参数错误不行，权限不足应该停下来问人。
- **有副作用的操作要幂等**。付款接口带上唯一的请求号，重复调用只生效一次。网络超时后，模型很可能再点一次“支付”。
- **截断要说明**。“共 3412 条，只显示前 50 条，可用 status 缩小范围”，好过悄悄截断。
- **空结果也要解释**。“没有找到”与“你没有权限查看”是两回事。

## MCP：把插口统一起来

假设有 $M$ 个 AI 应用、$N$ 个外部系统，两两对接要写 $M\times N$ 份代码。若大家约定一个协议，只需 $M+N$ 份。10 个应用、30 个系统，就是 300 份对 40 份。

Anthropic 在 2024 年 11 月公开的模型上下文协议（Model Context Protocol，MCP）做的就是这件事。应用里的**客户端**连接各个**服务器**，服务器可以提供三类东西：工具（模型可以调用）、资源（可供读取的数据）、提示模板。2025 年 12 月，MCP 交给 Linux 基金会旗下新成立的 Agentic AI Foundation 托管，同批捐出的还有 OpenAI 的 AGENTS.md 和 Block 的 goose。

:::frontier 2026-07-28：MCP 不再记得你是谁
2026 年 7 月的新规范动了大手术：取消开场握手和会话编号，每个请求自带协议版本与客户端能力。

```http
POST /mcp HTTP/1.1
MCP-Protocol-Version: 2026-07-28
Mcp-Method: tools/call
Mcp-Name: orders_search
```

无状态之后，请求可以落到任意一台机器，负载均衡与缓存都简单了。服务器需要用户补充信息时，返回一个“还缺输入”的结果，客户端带着答案重新请求。若要跨调用保存状态，就由服务器发一个明确的编号，作为普通参数传回来。原有的 Roots、Sampling、Logging 三项功能被标为弃用，至少保留十二个月。
:::

协议统一了插头，没有保证电是干净的。工具说明本身会进入模型的上下文，恶意服务器可以在里面藏指令。安装第三方服务器，应该像安装能读你文件的软件一样谨慎，见 [[jailbreak-injection]]。

## Skills 与 A2A：工具之外的两层

有了工具，模型知道**能做什么**，却未必知道**你们这里怎么做**。Agent Skills 用一个文件夹解决这个问题：

```text
quarterly-report/
├── SKILL.md        # 名称、何时使用、操作步骤
├── scripts/        # 可直接运行的脚本
└── references/     # 需要时才读的细则
```

启动时只加载每个技能的名称与描述；任务对上了，才读完整的 SKILL.md；步骤里提到某份细则，再去打开它。这叫渐进披露。该格式由 Anthropic 提出，2025 年 12 月作为开放标准发布，如今已有许多编程工具支持。

A2A（Agent2Agent）管的又是另一层：两个由不同公司开发的智能体，怎样发现对方、委托任务、汇报进度。它由 Google 于 2025 年 4 月发起，6 月移交 Linux 基金会，2026 年推出 1.0 版。

| | 回答的问题 | 打个比方 |
|---|---|---|
| MCP | 怎样接上工具和数据 | 插座标准 |
| Skills | 这件事该怎么做 | 操作手册 |
| A2A | 怎样把活交给另一个智能体 | 外包合同 |

## 工具多了反而变笨

:::pitfall 先把能接的都接上
每个工具的定义都要占上下文。Anthropic 的文档给出过一个例子：接上 GitHub、Slack、Sentry、Grafana、Splunk 五个服务器，还没开始干活，定义就占了约 5.5 万 token。可用工具超过三五十个后，它选对工具的能力也会下降。
:::

应对办法有三种。**合并**：把 `create_pr`、`review_pr`、`merge_pr` 合成一个带 `action` 参数的工具。**按需加载**：只常驻三五个最常用的，再给一个搜索工具，用到时才取出其他定义。**让模型写代码**：把多次调用写进一段脚本，在[[coding-agents|沙箱]]里循环、筛选，只把最后结果交回来，中间数据不进上下文。

## 什么时候不需要工具

流程固定时，直接写代码调用接口，别让模型来决定。每次对话都要查当前用户的会员等级？在提示词里预先填好，省一次来回。风险极高又无法撤销的操作，宁可让模型只生成草稿，由人来按下按钮。

一次调用解决一个小问题。让模型看着结果决定下一步，再下一步，直到事情办完，就成了 [[agent-loop|智能体循环]]。

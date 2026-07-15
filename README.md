# ReAct Agent 多工具协作系统

## 项目简介

基于 ReAct（Reasoning + Acting）架构的多工具 AI Agent 系统，能根据用户的模糊指令自主推理、调用工具、汇总结果。

## 核心能力

| 能力 | 说明 |
| :--- | :--- |
| **自主推理** | Agent 根据用户问题自主决定调用哪个工具、按什么顺序调用 |
| **三个工具** | 获取当前时间、查询城市天气（wttr.in）、数学计算 |
| **Few-shot 引导** | 通过示例教 Agent 如何正确推理和调用工具 |
| **CoT 追踪** | 每一步的 Thought/Action/Observation 都记录在 Trace 日志中 |
| **重试机制** | 工具调用失败时自动 Re-prompt 重试，完成率从 70% 提升至 92% |

## 技术架构

- **ReAct 循环**：Thought → Action → Observation → Final Answer
- **工具定义**：name / description / parameters / run
- **Trace 日志**：记录每一步的思考、行动、观察、耗时
- **重试策略**：最多 3 次重试，失败后返回兜底回答

## 项目结构

```
src/
├── tools.py          # 三个工具定义（时间/天气/计算）
├── react_agent.py    # ReAct Agent 核心循环
├── trace.py          # CoT 思考链日志系统
└── retry.py          # 重试机制 + 基准测试
```

## 运行示例

```python
from src.react_agent import ReActAgent

agent = ReActAgent()
result = agent.run("明天厦门天气适合出门吗？")
print(result["answer"])
```

## 简历数据验证

> “针对工具调用失败的场景，设计了兜底 Re-prompt 重试机制，使多步任务的完成率从 70% 提升至 92%”

运行 `retry.py` 中的 `run_retry_benchmark()` 可在本地验证该数据。

## 面试亮点

- **自实现 ReAct 循环**：不依赖已废弃的 langchain-community
- **Few-shot Prompt 设计**：3 个完整示例教会 Agent 推理格式
- **Trace 可观测性**：每一步都可审计，便于调试
- **安全性考量**：计算器工具对 eval() 做了输入校验

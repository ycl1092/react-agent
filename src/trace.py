"""
====================================================================
模块 3：Trace 日志系统 — 记录 Agent 的思考链 (CoT)
====================================================================

【本模块的目标】
实现 Agent 执行过程的完整日志记录，包括：
- 每一步的 Thought（推理过程）
- 每一步的 Action（工具调用）
- 每一步的 Observation（工具返回）
- 完整的时间线和性能数据
- 可视化的 Trace 展示

【面试核心知识点】

1. 为什么需要 Trace？
   - 调试：Agent 的决策过程是黑盒，Trace 让你看到"它在想什么"
   - 审计：当 Agent 给出错误回答时，可以追溯到哪一步出了问题
   - 面试展示：面试官会问"你怎么知道 Agent 有没有正确思考？"
     答：我实现了 Trace 日志系统，可以完整回放 Agent 的思考链

2. Chain-of-Thought (CoT) 的核心价值
   让 LLM 的推理过程可见、可审计、可调试。
   没有 CoT 时：LLM 给出一个答案，你不知道它为什么这么回答。
   有了 CoT：每一步的推理都记录在案，出错时可以精确定位。

3. Trace 结构
   Step 1:
     Thought: 用户想知道天气...
     Action: query_weather(city="厦门", date="明天")
     Observation: 晴转多云，21-27°C...
     Duration: 2.3s
   
   Step 2:
     Thought: 天气很好，可以给出建议...
     Final Answer: 明天厦门天气很好，适合出门！
     Duration: 1.5s
   
   Total: 3.8s, 2 steps
"""

import json
import time
from typing import Optional
from io import StringIO


class Trace:
    """★ 执行追踪器
    
    记录 Agent 每一步的 Thought → Action → Observation → 结果。
    
    设计原则：
    - 不可变性：一旦记录就不能修改（保证审计完整性）
    - 可序列化：可以导出为 JSON 或纯文本
    - 可视化：提供格式化输出，方便阅读
    """
    
    def __init__(self):
        self.steps = []       # 执行步骤列表
        self.start_time = None
        self.end_time = None
        self.user_input = ""
        self.final_answer = ""
        self._current_step = None
    
    def set_user_input(self, user_input: str):
        """记录用户输入"""
        self.user_input = user_input
        self.start_time = time.perf_counter()
    
    def begin_step(self):
        """开始新的一步"""
        self._current_step = {
            "step_number": len(self.steps) + 1,
            "thought": "",
            "action": "",
            "action_params": {},
            "observation": "",
            "start_time": time.perf_counter(),
            "error": None,
            "retry_count": 0,
        }
    
    def set_thought(self, thought: str):
        """记录推理过程"""
        if self._current_step:
            self._current_step["thought"] = thought
    
    def set_action(self, tool_name: str, params: dict):
        """记录工具调用"""
        if self._current_step:
            self._current_step["action"] = tool_name
            self._current_step["action_params"] = params
    
    def set_observation(self, observation: str):
        """记录工具返回结果"""
        if self._current_step:
            self._current_step["observation"] = observation
    
    def set_error(self, error: str):
        """记录错误信息"""
        if self._current_step:
            self._current_step["error"] = error
    
    def increment_retry(self):
        """增加重试计数"""
        if self._current_step:
            self._current_step["retry_count"] += 1
    
    def end_step(self):
        """结束当前步骤"""
        if self._current_step:
            self._current_step["duration"] = time.perf_counter() - self._current_step["start_time"]
            self.steps.append(self._current_step)
            self._current_step = None
    
    def set_final_answer(self, answer: str):
        """记录最终答案"""
        self.final_answer = answer
        self.end_time = time.perf_counter()
    
    # ── 输出方法 ──
    
    def to_dict(self) -> dict:
        """导出为字典（可用于 JSON 序列化）"""
        return {
            "user_input": self.user_input,
            "total_duration": round((self.end_time or time.perf_counter()) - (self.start_time or time.perf_counter()), 3),
            "total_steps": len(self.steps),
            "final_answer": self.final_answer,
            "steps": self.steps,
        }
    
    def to_json(self, indent: int = 2) -> str:
        """导出为 JSON 字符串"""
        def serialize(obj):
            if isinstance(obj, float):
                return round(obj, 3)
            return obj
        
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, default=serialize)
    
    def to_text(self) -> str:
        """★ 格式化为可读的文本 Trace
        
        这是面试中最常展示的 Trace 格式。
        面试官喜欢看到这种清晰、结构化的执行日志。
        """
        lines = []
        lines.append("=" * 60)
        lines.append(f"  Agent 执行追踪")
        lines.append(f"  User: {self.user_input}")
        lines.append("=" * 60)
        
        for i, step in enumerate(self.steps):
            lines.append(f"\n{'─'*60}")
            lines.append(f"  Step {i+1}")
            lines.append(f"{'─'*60}")
            
            if step.get("thought"):
                lines.append(f"\n  Thought:")
                lines.append(f"    {self._wrap_text(step['thought'], prefix='    ')}")
            
            if step.get("action"):
                params_str = ", ".join([f"{k}={v}" for k, v in step["action_params"].items()])
                lines.append(f"\n  Action: {step['action']}({params_str})")
                
                if step.get("retry_count", 0) > 0:
                    lines.append(f"  (重试次数: {step['retry_count']})")
            
            if step.get("observation"):
                obs = step["observation"].replace("\n", " ")
                lines.append(f"\n  Observation:")
                lines.append(f"    {obs[:200]}")
            
            if step.get("error"):
                lines.append(f"\n  ERROR: {step['error']}")
            
            if step.get("duration"):
                lines.append(f"\n  Duration: {step['duration']*1000:.0f}ms")
        
        if self.final_answer:
            lines.append(f"\n{'='*60}")
            lines.append(f"  Final Answer:")
            lines.append(f"    {self.final_answer}")
            lines.append(f"{'='*60}")
        
        total_duration = (self.end_time or time.perf_counter()) - (self.start_time or time.perf_counter())
        lines.append(f"\nTotal: {len(self.steps)} steps, {total_duration*1000:.0f}ms")
        
        return "\n".join(lines)
    
    def _wrap_text(self, text: str, prefix: str = "    ", max_width: int = 80) -> str:
        """对长文本进行换行"""
        # 简单实现：按句子换行
        sentences = text.replace("\n", " ").split("。")
        wrapped = []
        for s in sentences:
            if s.strip():
                wrapped.append(s.strip() + "。")
        return "\n".join([prefix + " ".join(wrapped[i:i+3]) for i in range(0, len(wrapped), 3)])
    
    def print(self):
        """打印 Trace 到控制台"""
        print(self.to_text())


class TracedReActAgent:
    """★ 带 Trace 的 ReAct Agent
    
    包装 ReActAgent，自动添加 Trace 记录功能。
    相比基础的 ReActAgent，多了：
    - 每一步的完整记录
    - 耗时统计
    - 可导出的 JSON/文本 Trace
    
    面试话术：
    "我实现了执行日志（Trace）记录功能，便于观察Agent的思考链（CoT），辅助调试。"
    """
    
    def __init__(self, agent):
        self.agent = agent
        self.last_trace: Optional[Trace] = None
    
    def run(self, user_input: str, **kwargs) -> dict:
        """执行并记录 Trace"""
        trace = Trace()
        trace.set_user_input(user_input)
        
        # 重写 agent 的 _llm_generate 和 _execute_tool 来记录 Trace
        # ★ 这里用了"装饰器模式"的思想——在不修改原始 agent 代码的情况下增加功能
        original_generate = self.agent._llm_generate
        original_execute = self.agent._execute_tool
        
        def traced_generate(messages):
            step_started = False
            response = original_generate(messages)
            
            # 检查是否是新步骤开始
            if "Thought:" in response:
                trace.begin_step()
                step_started = True
                # 提取 Thought
                import re
                thought_match = re.search(r"Thought:\s*(.*?)(?=Action:|Final Answer:|$)", response, re.DOTALL)
                if thought_match:
                    trace.set_thought(thought_match.group(1).strip())
            
            # 提取 Action
            import re
            action_match = re.search(r"Action:\s*(\w+)\s*\(([^)]*)\)", response)
            if action_match:
                if not step_started:
                    trace.begin_step()
                tool_name = action_match.group(1)
                # 简单参数解析
                params = {}
                param_pairs = re.findall(r'(\w+)\s*=\s*"([^"]*)"', action_match.group(2))
                for k, v in param_pairs:
                    params[k] = v
                trace.set_action(tool_name, params)
            
            # 提取 Final Answer
            final_match = re.search(r"Final Answer:\s*(.*)", response, re.DOTALL)
            if final_match:
                trace.set_final_answer(final_match.group(1).strip())
            
            return response
        
        def traced_execute(tool_name, params):
            try:
                result = original_execute(tool_name, params)
                trace.set_observation(str(result))
                trace.end_step()
                return result
            except Exception as e:
                trace.set_error(str(e))
                trace.end_step()
                raise
        
        # 替换方法
        self.agent._llm_generate = traced_generate
        self.agent._execute_tool = traced_execute
        
        # 执行
        result = self.agent.run(user_input, **kwargs)
        
        # 恢复原始方法
        self.agent._llm_generate = original_generate
        self.agent._execute_tool = original_execute
        
        # 确保 final answer 被记录
        if not trace.final_answer and result.get("answer"):
            trace.set_final_answer(result["answer"])
        
        self.last_trace = trace
        return result
    
    def print_trace(self):
        """打印最后执行的 Trace"""
        if self.last_trace:
            self.last_trace.print()
        else:
            print("还没有执行记录。")


if __name__ == "__main__":
    print("=" * 60)
    print("Trace 日志系统测试")
    print("=" * 60)
    
    from react_agent import ReActAgent
    
    agent = ReActAgent()
    traced_agent = TracedReActAgent(agent)
    
    result = traced_agent.run("明天厦门天气适合出门吗？")
    
    print("\n" + "=" * 60)
    print("Trace 输出:")
    traced_agent.print_trace()
    
    print("\n" + "=" * 60)
    print("JSON 格式:")
    print(traced_agent.last_trace.to_json(indent=2))

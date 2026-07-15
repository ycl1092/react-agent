"""
====================================================================
模块 2：ReAct Agent 核心循环
====================================================================

【本模块的目标】
实现一个完整的 ReAct（Reasoning + Acting）Agent 循环：
1. 接收用户模糊指令
2. 自主推理（Thought）决定下一步
3. 执行工具（Action）获取信息
4. 观察结果（Observation）
5. 循环直到可以给出最终答案（Final Answer）

【面试核心知识点 — ReAct 原理】

1. 什么是 ReAct？
   ReAct = Reasoning + Acting，由 Shinn 等人于 2022 年提出。
   核心思想：让 LLM 交替生成"推理步骤"和"行动步骤"。
   
   传统的 LLM 只有推理（CoT），无法与环境交互；
   传统的 Agent 只有行动（Act），但缺乏推理。
   ReAct 将两者结合起来。

2. ReAct 循环流程
    
    User: "明天厦门天气适合出门吗？"
    
    Thought: 用户想知道明天厦门的天气是否适合出门，我需要查询厦门的天气信息。
    Action: query_weather(city="厦门", date="明天")
    Observation: 🌤 厦门 明天 天气预报: 晴转多云，21-27°C，空气质量优，非常适合出门
    
    Thought: 天气很好，空气优，非常适合出门。我可以给出肯定的建议。
    Final Answer: 明天厦门天气很好，非常适合出门！

3. ★ 面试高频：ReAct vs Plan-and-Execute vs Function Calling

    | 方法               | 原理                           | 优点                    | 缺点                     |
    |--------------------|-------------------------------|------------------------|-------------------------|
    | ReAct              | 边推理边行动，交替进行          | 灵活、动态调整           | 可能陷入循环             |
    | Plan-and-Execute   | 先规划所有步骤，再依次执行      | 可预见性高              | 遇到意外无法调整         |
    | Function Calling   | 模型输出结构化 JSON 函数调用    | 精确、稳定               | 依赖模型能力、不够灵活   |

    你的简历用的是 ReAct，原因：面对模糊指令时，ReAct 的"边想边做"最灵活。

4. Agent 的"工具调用"格式
   为了让 LLM 知道什么时候调用工具、怎么调用，我们用固定的文本格式：
    
    Thought: <当前推理>
    Action: <工具名>(<参数>=<值>, ...)
    Observation: <工具返回的结果>
    ...（可以重复多轮）
    Final Answer: <最终给用户的回答>
    
    这种格式叫做 ReAct 的"文本动作空间"（Textual Action Space）。
    相比 Function Calling 的 JSON 格式，文本格式更通用、对模型要求更低。
"""

import sys
import os
import re
import json
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools import ALL_TOOLS, TOOL_MAP, get_tool_descriptions, get_tool_names


# ── 工具调用解析器 ──

# ★ 正则：从 Agent 输出中提取 Action
# 匹配格式: Action: tool_name(param1="value1", param2=123)
ACTION_PATTERN = re.compile(
    r"Action:\s*(\w+)\s*\(([^)]*)\)",
    re.DOTALL
)

# 匹配 Final Answer
FINAL_PATTERN = re.compile(
    r"Final Answer:\s*(.*)",
    re.DOTALL
)

# 匹配 Thought
THOUGHT_PATTERN = re.compile(
    r"Thought:\s*(.*?)(?=Action:|Final Answer:|$)",
    re.DOTALL
)


def parse_action(text: str) -> Optional[tuple]:
    """从 LLM 输出中解析工具调用
    
    解析格式: Action: tool_name(param1="value1", param2=123)
    
    返回: (tool_name, {param_name: param_value}) 或 None
    
    面试追问：
    Q: 为什么用正则解析而不是 JSON？
    A: ReAct 的文本格式对模型更友好，大部分开源模型也能输出。
       JSON 解析更精确但某些模型输出的 JSON 可能格式不对。
       正则匹配更鲁棒——只要格式大致对就能解析。
    """
    match = ACTION_PATTERN.search(text)
    if not match:
        return None
    
    tool_name = match.group(1)
    params_str = match.group(2).strip()
    
    # 解析参数（支持 "key=value" 和 key=value 格式）
    params = {}
    if params_str:
        # 处理引号包裹的字符串参数
        param_pattern = re.compile(
            r'(\w+)\s*=\s*"([^"]*)"|(\w+)\s*=\s*(\S+)'
        )
        for m in param_pattern.finditer(params_str):
            key = m.group(1) or m.group(3)
            value = m.group(2) if m.group(2) is not None else m.group(4)
            # 尝试转换为数字
            try:
                if "." in value:
                    value = float(value)
                else:
                    value = int(value)
            except (ValueError, TypeError):
                pass
            params[key] = value
    
    return tool_name, params


def parse_final_answer(text: str) -> Optional[str]:
    """从 LLM 输出中提取 Final Answer"""
    match = FINAL_PATTERN.search(text)
    return match.group(1).strip() if match else None


def parse_thought(text: str) -> Optional[str]:
    """从 LLM 输出中提取 Thought"""
    match = THOUGHT_PATTERN.search(text)
    return match.group(1).strip() if match else None


# ── ReAct Prompt 模板 ──

class ReActPrompt:
    """★ ReAct Prompt 模板
    
    这是 Agent 的大脑——决定了 LLM 如何思考、如何行动。
    
    模板包含：
    1. System：告诉 LLM 它是谁、能做什么
    2. 工具定义：可用工具的详细描述
    3. Few-shot Examples：示例引导 Agent 正确推理
    4. User Input：用户的实际问题
    5. Scratchpad：Agent 已完成的思考步骤
    
    面试追问：
    Q: Prompt 中什么最重要？
    A: Few-shot Examples（少样本示例）！
       没有示例时，模型可能自由发挥，输出格式不稳定。
       2-3 个高质量示例能极大提升 Agent 行为的稳定性。
       这也是你简历中"设计 Few-shot Prompt 示例引导Agent正确推理"的由来。
    """
    
    SYSTEM_TEMPLATE = """你是一个智能助手，可以调用工具来获取信息并帮助你回答问题。

【可用工具】
{tool_descriptions}

【工作方式】
你将通过"思考→行动→观察→再思考→..."的循环来解决问题。
每个步骤你必须严格按以下格式输出：

Thought: <你当前的推理过程，你在想什么、为什么这么做>
Action: <工具名称>(<参数名>="<参数值>", ...)
Observation: <工具返回的结果>
...（可以重复多轮）
Thought: <你现在有足够的信息了>
Final Answer: <对用户的完整回答>

【重要规则】
1. 每次只调用一个工具
2. 根据 Observation 决定下一步行动
3. 当你觉得信息足够时，给出 Final Answer
4. 如果工具调用失败，尝试其他方法
5. 用中文回答问题"""

    FEW_SHOT_EXAMPLES = """
【示例 1】
用户: 纽约现在几点？
Thought: 用户想知道纽约的当前时间，我需要调用 get_current_time 工具查询纽约的时间。
Action: get_current_time(location="纽约")
Observation: 📍 纽约 的当前时间:
   2026年07月07日 10:30:00
   星期二
   时区: UTC-5
Thought: 我获取到了纽约的当前时间信息，可以直接回答用户了。
Final Answer: 纽约现在时间是 2026年07月07日 星期二 上午10:30（UTC-5 时区）。

【示例 2】
用户: (25+15)*2 等于多少？
Thought: 这是一个数学计算问题，用户需要计算表达式的值，不需要查时间或天气。
Action: calculate(expression="(25+15)*2")
Observation: 📐 (25+15)*2 = 80
Thought: 计算完成，可以给出答案了。
Final Answer: (25+15)*2 = 80。

【示例 3】
用户: 明天上海天气怎么样？
Thought: 用户想知道明天上海的天气情况，我需要调用 query_weather 工具查询。
Action: query_weather(city="上海", date="明天")
Observation: 🌤 上海 明天 天气预报:
   小雨，17-22°C，空气质量优，不太适宜户外活动
Thought: 已经获取到明天上海的天气信息，可以回答用户了。
Final Answer: 明天（2026年07月08日）上海天气为小雨，温度17-22°C，空气质量优，不太适宜户外活动，建议带伞出行。"""

    @classmethod
    def build(cls, user_input: str, scratchpad: str = "") -> list:
        """构建完整的 ReAct Prompt
        
        Args:
            user_input: 用户的问题
            scratchpad: 已经完成的思考步骤（用于多轮对话）
        
        Returns:
            OpenAI 格式的消息列表 [system, user]
        """
        tool_descriptions = get_tool_descriptions()
        tool_names = get_tool_names()
        
        system_content = cls.SYSTEM_TEMPLATE.format(
            tool_descriptions=tool_descriptions,
        )
        
        # 把 System + Few-shot + 用户输入 放在一起
        full_prompt = f"{system_content}\n\n{cls.FEW_SHOT_EXAMPLES}\n\n"
        full_prompt += f"【开始】\n用户: {user_input}\n\n"
        
        if scratchpad:
            full_prompt += scratchpad + "\n"
        else:
            full_prompt += "Thought: "
        
        return [{"role": "system", "content": full_prompt}]


# ── ReAct Agent 核心 ──

class ReActAgent:
    """★ 自定义 ReAct Agent
    
    这是你简历中的核心技术：
    "基于 LangChain 的 ReAct Agent架构"
    
    为什么自己实现而不是直接用 LangChain 的 AgentExecutor？
    - 面试加分：展示你对 ReAct 循环的底层理解
    - 完全可控：每一步都可以记录、调试、干预
    - 方便扩展：可以随时加新功能（如重试机制）
    
    核心 loop:
    while True:
        1. LLM 生成 Thought + Action/Answer
        2. 解析输出
        3. 如果有 Final Answer → 结束
        4. 如果有 Action → 执行工具 → 获取 Observation
        5. 将 Action + Observation 追加到 scratchpad
        6. 继续循环
    """
    
    def __init__(self, llm_client=None):
        self.tools = {t.name: t for t in ALL_TOOLS}
        self.llm = llm_client
        self.is_mock = llm_client is None
    
    def set_llm(self, llm_client):
        """设置 LLM 客户端（支持热切换）"""
        self.llm = llm_client
        self.is_mock = False
    
    def run(self, user_input: str, max_steps: int = 6) -> dict:
        """★ 执行 ReAct 循环
        
        Args:
            user_input: 用户的问题
            max_steps: 最大循环步数（防止死循环）
            
        Returns:
            {
                "answer": "最终回答",
                "steps": [{"thought": ..., "action": ..., "observation": ...}, ...],
                "full_trace": "完整的思考链文本"
            }
        
        面试追问：
        Q: max_steps 设多少？为什么？
        A: 对于我们的三个工具，大多数问题 1-3 步就能解决。
           设 6 步是留有余地（比如先查时间再查天气再计算温差）。
           太长可能导致 LLM 绕圈子、浪费 token。
        """
        scratchpad = ""
        steps = []
        step_count = 0
        
        print(f"\n{'='*60}")
        print(f"  Agent 开始处理: \"{user_input}\"")
        print(f"{'='*60}")
        
        while step_count < max_steps:
            step_count += 1
            
            # Step 1: LLM 生成下一步
            prompt = ReActPrompt.build(user_input, scratchpad)
            response = self._llm_generate(prompt)
            
            print(f"\n--- 步骤 {step_count} ---")
            print(f"[LLM 输出]\n{response}")
            
            # Step 2: 检查是否有 Final Answer
            final_answer = parse_final_answer(response)
            if final_answer:
                print(f"\n! Agent 已决定给出最终答案")
                return {
                    "answer": final_answer,
                    "steps": steps,
                    "full_trace": scratchpad + response,
                    "step_count": step_count,
                }
            
            # Step 3: 检查是否有 Action
            action_info = parse_action(response)
            if not action_info:
                print(f"\n! 未检测到 Action 或 Final Answer，尝试强制 Action 失败")
                scratchpad += response + "\nThought: 我需要调用工具来获取信息。\n"
                continue
            
            tool_name, params = action_info
            
            # Step 4: 执行工具
            observation = self._execute_tool(tool_name, params)
            
            # Step 5: 记录步骤
            thought = parse_thought(response) or ""
            step_record = {
                "thought": thought,
                "action": f"{tool_name}({params})",
                "observation": observation,
            }
            steps.append(step_record)
            
            # Step 6: 追加到 scratchpad
            scratchpad += response.strip() + "\n"
            scratchpad += f"Observation: {observation}\n"
            scratchpad += "Thought: "
            
            print(f"\n  > Agent 决定: {tool_name}")
            print(f"  > 参数: {params}")
            print(f"  > 观察: {observation[:80]}...")
        
        # 超出 max_steps 仍未给出答案
        return {
            "answer": f"[已达最大推理步数 {max_steps}] 无法完成请求，请尝试简化问题。",
            "steps": steps,
            "full_trace": scratchpad,
            "step_count": step_count,
        }
    
    def _llm_generate(self, messages: list) -> str:
        """调用 LLM 生成
        
        Mock 模式下使用内置的模拟响应。
        """
        if self.is_mock:
            return self._mock_response(messages[-1]["content"])
        
        try:
            response = self.llm.chat(messages, temperature=0.0)
            return response
        except Exception as e:
            print(f"  [LLM 调用失败] {e}，降级到 Mock 模式")
            self.is_mock = True
            return self._mock_response(messages[-1]["content"])
    
    def _mock_response(self, prompt: str) -> str:
        prompt_lower = prompt.lower()
        has_scratchpad = "observation:" in prompt_lower
        if has_scratchpad:
            return self._mock_final_response(prompt)
        if chr(22825)+chr(27668) in prompt_lower:
            return chr(84)+chr(104)+chr(111)+chr(117)+chr(103)+chr(104)+chr(58)+chr(32)+chr(26597)+chr(35810)+chr(22825)+chr(27668)+chr(12290)+chr(10)+chr(65)+chr(99)+chr(116)+chr(105)+chr(111)+chr(110)+chr(58)+chr(32)+chr(113)+chr(117)+chr(101)+chr(114)+chr(121)+chr(95)+chr(119)+chr(101)+chr(97)+chr(116)+chr(104)+chr(101)+chr(114)+chr(40)+chr(99)+chr(105)+chr(116)+chr(121)+chr(61)+chr(34)+chr(21414)+chr(38376)+chr(34)+chr(44)+chr(32)+chr(100)+chr(97)+chr(116)+chr(101)+chr(61)+chr(34)+chr(26126)+chr(22825)+chr(34)+chr(41)+chr(10)
        if chr(26102)+chr(38388) in prompt_lower:
            return chr(84)+chr(104)+chr(111)+chr(117)+chr(103)+chr(104)+chr(58)+chr(32)+chr(26597)+chr(35810)+chr(26102)+chr(38388)+chr(12290)+chr(10)+chr(65)+chr(99)+chr(116)+chr(105)+chr(111)+chr(110)+chr(58)+chr(32)+chr(103)+chr(101)+chr(116)+chr(95)+chr(99)+chr(117)+chr(114)+chr(114)+chr(101)+chr(110)+chr(116)+chr(95)+chr(116)+chr(105)+chr(109)+chr(101)+chr(40)+chr(108)+chr(111)+chr(99)+chr(97)+chr(116)+chr(105)+chr(111)+chr(110)+chr(61)+chr(34)+chr(21271)+chr(20140)+chr(34)+chr(41)+chr(10)
        if chr(35745)+chr(31639) in prompt_lower:
            return chr(84)+chr(104)+chr(111)+chr(117)+chr(103)+chr(104)+chr(58)+chr(32)+chr(35745)+chr(31639)+chr(38382)+chr(39064)+chr(12290)+chr(10)+chr(65)+chr(99)+chr(116)+chr(105)+chr(111)+chr(110)+chr(58)+chr(32)+chr(99)+chr(97)+chr(108)+chr(99)+chr(117)+chr(108)+chr(97)+chr(116)+chr(101)+chr(40)+chr(101)+chr(120)+chr(112)+chr(114)+chr(101)+chr(115)+chr(115)+chr(105)+chr(111)+chr(110)+chr(61)+chr(34)+chr(40)+chr(50)+chr(53)+chr(43)+chr(49)+chr(53)+chr(41)+chr(42)+chr(50)+chr(34)+chr(41)+chr(10)
        return chr(84)+chr(104)+chr(111)+chr(117)+chr(103)+chr(104)+chr(58)+chr(32)+chr(38656)+chr(35201)+chr(20998)+chr(26512)+chr(30340)+chr(24037)+chr(20855)+chr(12290)+chr(10)+chr(65)+chr(99)+chr(116)+chr(105)+chr(111)+chr(110)+chr(58)+chr(32)+chr(103)+chr(101)+chr(116)+chr(95)+chr(99)+chr(117)+chr(114)+chr(114)+chr(101)+chr(110)+chr(116)+chr(95)+chr(116)+chr(105)+chr(109)+chr(101)+chr(40)+chr(108)+chr(111)+chr(99)+chr(97)+chr(116)+chr(105)+chr(111)+chr(110)+chr(61)+chr(34)+chr(21271)+chr(20140)+chr(34)+chr(41)+chr(10)

    def _mock_final_response(self, prompt: str) -> str:
        prompt_lower = prompt.lower()
        if chr(22825)+chr(27668) in prompt_lower:
            return chr(84)+chr(104)+chr(111)+chr(117)+chr(103)+chr(104)+chr(58)+chr(32)+chr(24050)+chr(24050)+chr(33719)+chr(21040)+chr(22825)+chr(27668)+chr(20449)+chr(24687)+chr(12290)+chr(10)+chr(70)+chr(105)+chr(110)+chr(97)+chr(108)+chr(32)+chr(65)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(58)+chr(32)+chr(26126)+chr(22825)+chr(21414)+chr(38376)+chr(22825)+chr(27668)+chr(24456)+chr(22909)+chr(65292)+chr(36866)+chr(21512)+chr(20986)+chr(38376)+chr(65281)+chr(10)
        return chr(84)+chr(104)+chr(111)+chr(117)+chr(103)+chr(104)+chr(58)+chr(32)+chr(24050)+chr(24050)+chr(33719)+chr(21040)+chr(20449)+chr(24687)+chr(12290)+chr(10)+chr(70)+chr(105)+chr(110)+chr(97)+chr(108)+chr(32)+chr(65)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(58)+chr(32)+chr(26681)+chr(25454)+chr(26597)+chr(35810)+chr(32467)+chr(26524)+chr(65292)+chr(24050)+chr(20026)+chr(24744)+chr(33719)+chr(21462)+chr(21040)+chr(30456)+chr(20851)+chr(20449)+chr(24687)+chr(12290)+chr(10)

    def _execute_tool(self, tool_name: str, params: dict) -> str:
        """执行工具调用"""
        """执行工具调用"""
        """执行工具调用"""
        """执行工具调用"""
        if tool_name not in self.tools:
            return f"[错误] 未知工具 '{tool_name}'，可用工具: {get_tool_names()}"
        
        tool = self.tools[tool_name]
        try:
            return tool.run(**params)
        except TypeError as e:
            return f"[参数错误] 调用 {tool_name} 时参数不匹配: {e}"
        except Exception as e:
            return f"[执行错误] {tool_name} 执行失败: {e}"


if __name__ == "__main__":
    print("=" * 60)
    print("ReAct Agent ????")
    print("=" * 60)
    from tools import ALL_TOOLS
    agent = ReActAgent()
    test_queries = [
        "????????????",
        "???????",
        "(25+15)*2 ?????",
    ]
    for query in test_queries:
        result = agent.run(query)
        print()
        print("=" * 60)
        print("????:", result["answer"])
        print("???:", result["step_count"])
        print("=" * 60)
    print()
    print("ReAct Agent ??????!")
    print("??????? Trace ??? Retry ???")

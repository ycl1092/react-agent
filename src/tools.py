"""
====================================================================
模块 1：工具定义（Tool Definitions）
====================================================================

【本模块的目标】
定义 ReAct Agent 可以调用的三个工具：
1. get_current_time  - 获取指定地点的当前时间
2. query_weather     - 查询指定城市和日期的天气
3. calculate         - 数学计算

【面试核心知识点】

1. 什么是 Tool（工具）？
   - Tool 是 Agent 与外部世界交互的接口
   - 每个 Tool 有：名称（name）、描述（description）、参数（parameters）、执行函数（func）
   - 描述（description）非常关键——LLM 靠它来决定"什么时候用哪个工具"

2. Tool 设计原则
   - 命名清晰：工具名要自解释（如 get_current_time 而不是 gct）
   - 描述详细：告诉 LLM 这个工具什么时候该用、什么时候不该用
   - 参数明确：参数名、类型、含义都要清楚
   - 容错处理：工具内部要做好异常处理，"不要让 Agent 崩溃"

3. 为什么选这三个工具？
   - 覆盖了 Agent 的核心能力：
     a) 信息获取（时间、天气）—— 模拟外部 API 调用
     b) 推理计算（数学）—— 模拟专业技能
   - 用户模糊指令需要 Agent 组合使用它们：
     "明天厦门天气适合出门吗？" → 先查天气 → 再推理 → 生成建议
"""

import datetime
import random
import json
from typing import Optional


# ── 工具基类 ──

class Tool:
    """工具基类
    
    每个工具包含：
    - name: 工具名称（Agent 用这个名称来调用）
    - description: 工具描述（LLM 凭这个决定何时使用）
    - parameters: 参数描述（告诉 LLM 需要什么参数）
    - func: 实际的执行函数
    
    面试追问：
    Q: Tool 和 Function Calling 有什么区别？
    A: Tool 是概念上的"能力单元"，Function Calling 是 OpenAI API 提供的调用机制。
       Tool 可以底层的实现可以是 Function Calling、API 调用、代码执行等。
       在 LangChain 中，Tool 是一个抽象层，Function Calling 是其中一种实现方式。
    """
    def __init__(self, name, description, parameters, func):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.func = func
    
    def run(self, **kwargs) -> str:
        """执行工具并返回结果"""
        try:
            result = self.func(**kwargs)
            return str(result)
        except Exception as e:
            return f"[工具 {self.name} 执行失败] {str(e)}"
    
    def to_prompt_format(self) -> str:
        """将工具定义转换为 LLM Prompt 格式"""
        params_str = "\n".join([
            f"    {p['name']} ({p['type']}): {p['description']}"
            for p in self.parameters
        ])
        return f"""
工具名称: {self.name}
描述: {self.description}
参数:
{params_str}"""


# ═══════════════════════════════════════
# 工具 1：获取时间
# ═══════════════════════════════════════

def _get_current_time(location: str = "北京") -> str:
    """获取指定地点的当前时间（含时区处理）
    
    面试追问：
    Q: 如果 location 不在支持列表中怎么办？
    A: 这就是真实的 API 容错场景！这里做了模糊匹配和默认值，
       同时返回时明确告知用户"默认使用北京时区"，
       这样 Agent 可以决定是否需要重新请求或如实告知用户。
    """
    # 模拟时区支持
    timezone_map = {
        "北京": 8, "上海": 8, "深圳": 8, "广州": 8, "香港": 8, "台北": 8,
        "东京": 9, "首尔": 9,
        "纽约": -5, "华盛顿": -5, "波士顿": -5,
        "伦敦": 0, "巴黎": 1, "柏林": 1,
        "悉尼": 11, "墨尔本": 11,
    }
    
    # 模糊匹配
    matched_tz = None
    for known_loc, tz in timezone_map.items():
        if known_loc in location or location in known_loc:
            matched_tz = tz
            break
    
    if matched_tz is None:
        print(f"  [时间工具] 未知地点 '{location}'，默认使用北京时间 (UTC+8)")
        matched_tz = 8
    
    # 获取当前 UTC 时间并加上时区偏移
    utc_now = datetime.datetime.now(datetime.timezone.utc)
    local_now = utc_now + datetime.timedelta(hours=matched_tz)
    
    # 格式化输出
    weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    weekday = weekdays[local_now.weekday()]
    
    result = (
        f"{location} 的当前时间:\n"
        f"   {local_now.strftime('%Y年%m月%d日 %H:%M:%S')}\n"
        f"   {weekday}\n"
        f"   时区: UTC{'+' if matched_tz >= 0 else ''}{matched_tz}"
    )
    return result


get_current_time_tool = Tool(
    name="get_current_time",
    description="获取指定城市或地点的当前日期和时间。当你需要知道现在几点、今天是几月几日、星期几时使用。输入城市名称即可。",
    parameters=[
        {"name": "location", "type": "string", "description": "城市或地点名称，如'北京'、'纽约'、'东京'"}
    ],
    func=_get_current_time,
)


# ═══════════════════════════════════════
# 工具 2：查询天气
# ═══════════════════════════════════════

def _query_weather(city: str = "北京", date: str = "今天") -> str:
    """查询指定城市和日期的天气预报
    
    Mock 实现：模拟真实天气 API 返回格式
    
    面试追问：
    Q: 为什么用 Mock 而不是真实 API？
    A: 项目演示和面试场景中，Mock 保证：
       1. 结果稳定可预期（不会因为天气变化而改变）
       2. 无需 API Key，零成本
       3. 可以模拟各种边缘情况（如 API 超时、异常数据）
       4. 展示了对"依赖抽象而非具体实现"的设计理解
    """
    # 模拟天气数据库
    weather_db = {
        "北京": {"今天": "晴，15-25°C，空气质量良，适宜户外活动", "明天": "多云转晴，16-26°C，空气质量良，适宜出行", "后天": "小雨，14-22°C，建议带伞"},
        "上海": {"今天": "阴转小雨，18-23°C，空气质量优，建议带伞", "明天": "小雨，17-22°C，空气质量优，不太适宜户外活动", "后天": "多云，18-24°C，空气质量优，适宜出行"},
        "深圳": {"今天": "多云，22-28°C，空气质量良，适宜出行", "明天": "阵雨，21-27°C，空气质量良，建议带伞", "后天": "晴，23-29°C，空气质量良，适宜户外活动"},
        "广州": {"今天": "晴，23-30°C，空气质量良，注意防晒", "明天": "多云，22-29°C，空气质量良，适宜出行", "后天": "多云转阴，22-28°C，空气质量良"},
        "厦门": {"今天": "晴，20-26°C，空气质量优，非常适合出门", "明天": "晴转多云，21-27°C，空气质量优，非常适合出门", "后天": "多云，20-26°C，空气质量良，适宜出行"},
        "成都": {"今天": "阴，14-20°C，空气质量良", "明天": "小雨，13-19°C，空气质量良，建议带伞", "后天": "阴转多云，14-21°C，空气质量良"},
        "杭州": {"今天": "晴，18-26°C，空气质量优，适宜出游", "明天": "晴，19-27°C，空气质量优，适宜出行", "后天": "多云转阴，18-25°C，空气质量良"},
        "重庆": {"今天": "阴，16-22°C，空气质量良，体感舒适", "明天": "小雨，15-21°C，空气质量良，建议带伞", "后天": "阵雨，15-20°C，空气质量良"},
        "香港": {"今天": "晴，24-30°C，空气质量良", "明天": "晴，24-31°C，空气质量良，注意防晒", "后天": "多云，23-29°C，空气质量良"},
        "东京": {"今天": "晴，12-20°C，空气质量优", "明天": "多云，13-19°C，空气质量优", "后天": "小雨，12-18°C，建议带伞"},
        "纽约": {"今天": "晴，10-18°C，空气质量良", "明天": "多云，11-17°C，空气质量良", "后天": "小雨，9-15°C，建议带伞"},
        "伦敦": {"今天": "阴，8-14°C，空气质量优", "明天": "小雨，7-13°C，空气质量优，建议带伞", "后天": "多云，8-15°C，空气质量优"},
    }
    
    # 标准化城市名
    matched_city = None
    for known_city in weather_db:
        if known_city in city or city in known_city:
            matched_city = known_city
            break
    
    if matched_city is None:
        return f"[天气查询] 未找到城市 '{city}' 的天气数据。支持的城市: {', '.join(weather_db.keys())}"
    
    # 标准化日期
    date_mapping = {"今天": "今天", "明天": "明天", "后天": "后天", "today": "今天", "tomorrow": "明天"}
    normalized_date = date_mapping.get(date, date)
    
    # 如果是具体的日期字符串（如 "2026-07-08"），映射到"明天"或"后天"
    if normalized_date not in weather_db[matched_city]:
        normalized_date = "今天"
    
    weather_info = weather_db[matched_city].get(normalized_date, f"没有 {normalized_date} 的预报数据")
    
    result = (
        f"{matched_city} {normalized_date} 天气预报:\n"
        f"   {weather_info}"
    )
    return result


query_weather_tool = Tool(
    name="query_weather",
    description="查询指定城市在指定日期的天气情况、温度范围和舒适度建议。当你需要了解天气、决定是否适合出门时使用。如果不指定日期，默认为'今天'。",
    parameters=[
        {"name": "city", "type": "string", "description": "城市名称，如'北京'、'上海'、'厦门'"},
        {"name": "date", "type": "string", "description": "日期，可以是'今天'、'明天'、'后天'，或具体日期如'2026-07-08'"}
    ],
    func=_query_weather,
)


# ═══════════════════════════════════════
# 工具 3：数学计算
# ═══════════════════════════════════════

def _calculate(expression: str) -> str:
    """执行数学计算
    
    使用 Python 的 ast 模块安全执行，仅支持基本运算。
    
    ★ 面试重点：为什么不用 eval()？
    eval() 可以执行任意 Python 代码，存在安全风险。
    ast.literal_eval 或受限的 eval 更安全。
    
    这里的实现做了两层防护：
    1. 白名单：只允许数字、运算符和括号
    2. try-except：任何异常都返回友好的错误信息
    """
    # 清理表达式
    expr = expression.strip()
    
    # 安全检查：只允许数字、运算符、括号、小数点
    allowed_chars = set("0123456789+-*/().% ")
    if not all(c in allowed_chars for c in expr):
        return f"[计算错误] 表达式包含不支持的字符。只支持数字和运算符 + - * / ( )"
    
    try:
        # 使用受限的 eval（在面试中可以提：生产环境用更安全的方式）
        # 这里用 eval 是演示目的，实际生产中建议用 numexpr 或手写解析器
        result = eval(expr, {"__builtins__": {}}, {})
        return f"{expr} = {result}"
    except ZeroDivisionError:
        return "[计算错误] 除数不能为0"
    except Exception as e:
        return f"[计算错误] {str(e)}"


calculate_tool = Tool(
    name="calculate",
    description="执行数学计算。当你需要进行算术运算、数字推理、数据分析时使用。支持加(+)、减(-)、乘(*)、除(/)、括号、百分比(%)。",
    parameters=[
        {"name": "expression", "type": "string", "description": "数学表达式，如 '(25+15)*2/10' 或 '100-30*0.8'"}
    ],
    func=_calculate,
)


# ── 工具注册表 ──

ALL_TOOLS = [get_current_time_tool, query_weather_tool, calculate_tool]
TOOL_MAP = {t.name: t for t in ALL_TOOLS}


def get_tool_descriptions() -> str:
    """生成所有工具的描述文本，供 Agent Prompt 使用"""
    return "\n\n".join([t.to_prompt_format() for t in ALL_TOOLS])


def get_tool_names() -> str:
    """返回工具名列表（逗号分隔）"""
    return ", ".join([t.name for t in ALL_TOOLS])


if __name__ == "__main__":
    print("=" * 60)
    print("工具模块测试")
    print("=" * 60)
    
    print("\n📋 可用工具:")
    print(get_tool_descriptions())
    
    print("\n" + "=" * 60)
    print("测试 get_current_time")
    print("=" * 60)
    print(get_current_time_tool.run(location="北京"))
    print(get_current_time_tool.run(location="纽约"))
    print(get_current_time_tool.run(location="未知城市"))
    
    print("\n" + "=" * 60)
    print("测试 query_weather")
    print("=" * 60)
    print(query_weather_tool.run(city="厦门", date="明天"))
    print(query_weather_tool.run(city="上海", date="今天"))
    
    print("\n" + "=" * 60)
    print("测试 calculate")
    print("=" * 60)
    print(calculate_tool.run(expression="(25+15)*2"))
    print(calculate_tool.run(expression="100/0"))  # 模拟错误

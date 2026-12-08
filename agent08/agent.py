# agent.py
# 4.3 自写 ReAct 控制循环（核心）
# 用途: 用 OpenAI 兼容接口写一个最小但完整的 Agent 循环：
#       模型规划 → 请求工具 → 本地执行 → 回填观察 → 再思考 → 最终答案。
# 关键参数:
#   max_steps=6      最大推理步数（防死循环）
#   temperature=0.2  决策任务低随机性
#   max_tokens=600   给推理留足空间
#   tool_choice="auto" 模型自主决定是否调用工具
# 预期输出: 逐条打印 Thought/Action/Observation 轨迹，最后给出采购建议。
# 常见报错与解决:
#   - 达到最大步数仍未给最终答案 -> 检查工具是否太宽松或调大 max_steps;
#   - JSONDecodeError -> 模型返回的参数不是合法 JSON（已容错为空字典）;
#   - 工具执行异常 -> 参数类型/取值有误（已捕获并回填给模型自我修正）。
import os
import json
from openai import OpenAI
from register_tools import TOOL_SPECS, TOOL_FUNCS

# ===== 后端配置（三选一，与 5.1 一致） =====
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY", "ollama"),
    base_url=os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1"),
)
MODEL = os.getenv("OPENAI_MODEL", "qwen2.5:7b")
# 本机已配置 DeepSeek 用户环境变量，因此自动走云端 deepseek-chat。

SYSTEM_PROMPT = """你是一个严谨的"智能采购/投资决策助手"。
请使用 ReAct 风格解决问题：每次先输出 Thought（你的思考，简洁），
再输出 Action（要调用的工具名）与 Action（JSON 参数）。
当信息充足时输出 Final Answer（最终决策及理由）。
可用工具见下方 functions。务必基于工具返回的真实数据做决策，不要编造数字。
若工具报错，请根据 Observation 调整参数重试。"""


def run_agent(userquestion: str, max_steps: int = 6, history=None):
    """运行决策 Agent。history 为可选的对话历史（短期记忆）。"""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": userquestion})

    trajectory = []   # 记录 Thought/Action/Observation，便于实验五分析
    for step in range(1, max_steps + 1):
        # 1) 让模型决策（携带工具定义）
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOL_SPECS,
            tool_choice="auto",
            max_tokens=600,
            temperature=0.2,
        )
        msg = resp.choices[0].message
        thought = (msg.content or "").strip()

        # 2) 若没有调用工具，说明已给出最终答案
        if not msg.tool_calls:
            final = msg.content or "（模型未返回内容）"
            trajectory.append(f"[Step {step}] Thought: {thought}\n"
                              f"Final Answer: {final}")
            return final, trajectory

        # 记录思考与动作，并把 assistant 回复加入历史
        trajectory.append(f"[Step {step}] Thought: {thought or '（请求调用工具）'}")
        messages.append(msg.model_dump(exclude_none=True))

        # 3) 解析并执行每一个工具调用
        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                args = {}
            trajectory.append(f"  Action: {name}({json.dumps(args, ensure_ascii=False)})")

            func = TOOL_FUNCS.get(name)
            if func is None:
                observation = f"错误: 工具 '{name}' 不存在，可用: {list(TOOL_FUNCS.keys())}"
            else:
                try:
                    observation = func(**args)
                except Exception as e:
                    observation = f"工具执行异常: {e}，请检查参数类型/取值后重试。"
            trajectory.append(f"  Observation: {observation}")

            # 4) 把工具结果回传，供模型下一步思考
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": observation})

    return "达到最大步数仍未给出最终答案，请检查工具是否太宽松或放大 max_steps", trajectory


if __name__ == "__main__":
    q = "我们计划采购 50 吨钢材用于生产，年度资本预算 300 万，请推荐最优采购方案并说明理由。"
    answer, trajectory = run_agent(q)
    print("\n".join(trajectory))
    print("\n===== 最终答案 =====")
    print(answer)

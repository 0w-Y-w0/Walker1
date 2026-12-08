# planner_agent.py
# 4.6 加入简单规划（大任务拆子任务）
# 用途: 给 Agent 增加"先规划再执行"的能力，把复杂采购任务拆成子任务，
#       减少漏工具、漏约束的情况，提高复杂任务成功率。
# 关键参数: PLANNER_PROMPT 强制先输出 Plan; max_steps=8 给规划留余量。
# 预期输出: 轨迹中出现 Plan:1)查政策 2)查报价 3)算NPV…，随后逐步执行，
#           最终给出钢材/芯片的采购组合与合规说明。
# 常见报错与解决:
#   - 模型列了计划却不执行 -> 在提示里强调"列出计划后必须逐步调用工具完成";
#   - 或改用 LangGraph 等框架做硬性状态编排。
from agent import run_agent, client, MODEL

PLANNER_PROMPT = """你是决策助手。请把用户问题拆成可执行的子任务，只输出计划，不执行。
格式:
Plan:
1) 子任务一
2) 子任务二
...
不要输出 Action，不要假装调用工具。"""


def run_with_plan(user_question, max_steps=8):
    # 阶段1: 纯文本规划（不携带 tools，避免模型把 Action 写成普通文本）
    plan_resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": PLANNER_PROMPT},
                  {"role": "user", "content": user_question}],
        temperature=0.2, max_tokens=500,
    )
    plan = plan_resp.choices[0].message.content or ""
    # 阶段2: 携带计划进入 ReAct，强调必须使用原生工具调用
    exec_question = (
        f"请严格执行以下计划，必须通过原生工具调用获取真实数据，"
        f"不要把 Action 写成普通文本。\n\n计划:\n{plan}\n\n用户问题: {user_question}"
    )
    answer, trajectory = run_agent(exec_question, max_steps=max_steps)
    trajectory.insert(0, f"=== 规划阶段 ===\n{plan}")
    return answer, trajectory


if __name__ == "__main__":
    q = ("我们有 300 万预算要采购钢材和芯片各一批，用于新产线，"
         "请规划并给出各自最优采购量与供应商，使产能最大化且合规。")
    ans, traj = run_with_plan(q)
    print("\n".join(traj))
    print("\n===== 规划的决策 =====")
    print(ans)

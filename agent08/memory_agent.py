# memory_agent.py
# 4.5 加入记忆（多轮对话连贯）
# 用途: 用 self.history 保存跨轮次对话，让 Agent 支持"基于上一轮结论继续追问"。
# 关键参数: self.history 为短期记忆载体; run_agent 内部已支持 history 参数。
# 预期输出:
#   第一轮: 推荐采购 50 吨钢材的方案;
#   第二轮: 模型引用第一轮推荐, 判断预算降到 200 万后是否仍成立。
# 常见报错与解决:
#   - history 无限增长导致 token 超限 -> 生产环境应做滑动窗口/摘要压缩;
#   - 模型忘记前文 -> 检查 history 是否同时存入 user 与 assistant 消息。
from agent import run_agent, client, MODEL, TOOL_SPECS, SYSTEM_PROMPT

class MemoryAgent:
    def __init__(self):
        self.history = []   # 短期记忆：跨轮次的对话历史

    def chat(self, user_question: str, max_steps: int = 6):
        # 把历史作为上下文传给 run_agent
        answer, traj = run_agent(user_question, max_steps=max_steps,
                                 history=self.history)
        # 把本轮问题与最终答案记入记忆
        self.history.append({"role": "user", "content": user_question})
        self.history.append({"role": "assistant", "content": answer})
        return answer, traj


if __name__ == "__main__":
    agent = MemoryAgent()
    a1, _ = agent.chat("采购 50 吨钢材，推荐方案？")
    print("第一轮:", a1)
    a2, _ = agent.chat("如果预算降到 200 万，刚才的推荐还成立吗？")
    print("\n第二轮(带记忆):", a2)

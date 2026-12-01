# verify_env.py
# 3.5 环境验证脚本
# 用途: 验证 openai SDK 能连上你选的后端(云端 DeepSeek API 或本地 Ollama)。
# 关键参数: base_url、model 来自之前配置的 Windows 用户环境变量;
#           max_tokens=120 控制回复长度。
# 预期输出: 打印一句对"AI Agent"的解释, 无报错即环境就绪。
# 常见报错与解决:
#   - AuthenticationError -> 检查 OPENAI_API_KEY 是否设置正确;
#   - ConnectionError -> 确认网络可访问 api.deepseek.com, base_url 拼写;
#   - ModelNotFound -> 本地 Ollama 时用 ollama list 查模型名。
import os
from openai import OpenAI

api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")
model = os.getenv("OPENAI_MODEL")

if not api_key:
    raise SystemExit("未读取到 OPENAI_API_KEY，请检查环境变量。")

client = OpenAI(api_key=api_key, base_url=base_url)
resp = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "用一句话解释什么是 AI Agent。"}],
    max_tokens=120,
)
print("模型回复:", resp.choices[0].message.content)

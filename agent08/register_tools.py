# register_tools.py
# 4.2 把工具包装成模型可识别的 schema
# 用途: 把 Python 函数包装成模型能理解的工具描述，建立"模型看到的清单"
#       与"真正执行的函数"之间的桥梁。
# 关键参数: description 越准确，模型选对工具的概率越高；
#           parameters 的类型与 required 必须与实际函数一致。
# 预期输出: 打印 3 个工具的名称与函数映射。
# 常见报错与解决:
#   - 模型选错工具 -> description 写清"什么时候用";
#   - 参数校验失败 -> required 与函数签名保持一致;
#   - 工具执行异常 -> 注册阶段核对名称拼写。
import json
from tools import query_material_db, compute_financials, search_policy

# 工具元信息：名称 + 描述 + 参数 JSON Schema
TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "query_material_db",
            "description": "根据物料名称查询候选供应商及其报价(元/吨)、交货期(天)、最小起订量。用户需要比较供应商采购方案时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "material": {"type": "string", "description": "物料中文名，如 '钢材' 或 '芯片'"}
                },
                "required": ["material"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_financials",
            "description": "计算投资/采购的净现值(NPV)与静态投资回收期。已知初始投入、年净现金流、年限、折现率时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "initial": {"type": "number", "description": "初始投入(万元，正数)"},
                    "annual_cashflow": {"type": "number", "description": "每年净现金流入(万元/年)"},
                    "years": {"type": "integer", "description": "项目年限"},
                    "discount_rate": {"type": "number", "description": "年折现率，如 0.08 表示 8%"},
                },
                "required": ["initial", "annual_cashflow", "years", "discount_rate"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_policy",
            "description": "在采购/投资政策知识库中检索相关条款，用于合规约束检查。关键词如 '预算'、'本地化'、'绿色'。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词"}
                },
                "required": ["query"],
            },
        },
    },
]

# 名称 -> 真实函数 的映射，供执行阶段调用
TOOL_FUNCS = {
    "query_material_db": query_material_db,
    "compute_financials": compute_financials,
    "search_policy": search_policy,
}

if __name__ == "__main__":
    print("TOOL_SPECS 中的工具:")
    for spec in TOOL_SPECS:
        fn = spec["function"]
        print(" -", fn["name"], "| 参数:", list(fn["parameters"]["properties"]),
              "| 必填:", fn["parameters"]["required"])
    print("\nTOOL_FUNCS 映射:", list(TOOL_FUNCS.keys()))
    print("\nJSON 序列化检查:", len(json.dumps(TOOL_SPECS, ensure_ascii=False)), "字符")

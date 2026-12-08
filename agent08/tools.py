# tools.py
# 4.1 定义数据底座与 3 个自定义工具
# 用途: 定义 Agent 可用的 3 个工具（纯本地、可复现、无需联网）：
#       查询物料/供应商库、计算财务指标、检索政策。
# 关键参数: 各函数参数见 docstring; discount_rate 用小数（0.08 即 8%）。
# 预期输出:
#   query_material_db("钢材") -> 3 家供应商 JSON
#   compute_financials(100, 40, 3, 0.08) -> NPV 与回收期
#   search_policy("预算") -> 预算约束条款
# 常见报错与解决:
#   - JSON 无法序列化: numpy 类型需转 float/int（本脚本已 round 返回 float）;
#   - 未找到物料/政策: 返回 {"error": ...} 供 Agent 理解失败原因;
#   - 回收期为 inf: annual_cashflow<=0 时无回收期, 属正常边界情况。
# 注: 教程原写法 `if p in query` 判断方向反了（政策整句几乎不可能是 query
#     的子串），会导致永远返回"未检索到"。这里改为关键词命中: 先看 query
#     包含哪些关键词, 再找包含这些关键词的政策条款。
import json
import math

# ---------------- 数据底座: 本地物料/供应商库（模拟数据库） ----------------
MATERIAL_DB = {
    "钢材": [
        {"supplier": "宝山钢铁", "price_per_ton": 4200, "lead_time_days": 7, "min_order": 10},
        {"supplier": "鞍钢股份", "price_per_ton": 4150, "lead_time_days": 10, "min_order": 5},
        {"supplier": "河钢集团", "price_per_ton": 4080, "lead_time_days": 12, "min_order": 20},
    ],
    "芯片": [
        {"supplier": "中芯国际", "price_per_ton": 950000, "lead_time_days": 30, "min_order": 1},
        {"supplier": "台积电", "price_per_ton": 1020000, "lead_time_days": 45, "min_order": 1},
    ],
}

POLICY_KB = [
    "绿色采购政策：优先选择交货期短且单位能耗低的供应商，可获得 5% 采购补贴。",
    "本地化政策：本地供应商（交货期<=10天）在评分中权重提升 10%。",
    "预算硬约束：单笔采购不得超过年度预算的 30%。",
]

# 用于政策检索的本地关键词词表
POLICY_KEYWORDS = ["预算", "补贴", "绿色", "本地化", "交货期", "采购", "能耗"]

# ---------------- 工具 1: 查询物料/供应商数据库 ----------------
def query_material_db(material: str) -> str:
    """根据物料名称查询候选供应商及其报价、交期、最小起订量。
    适用于：用户需要比较不同供应商的采购方案时调用。
    参数: material: 物料中文名，如 '钢材' 或 '芯片'。"""
    rows = MATERIAL_DB.get(material, [])
    if not rows:
        return json.dumps({"error": "未找到物料'%s'的可选供应商" % material},
                          ensure_ascii=False)
    return json.dumps(rows, ensure_ascii=False)

# ---------------- 工具 2: 计算财务指标（NPV、回收期） ----------------
def compute_financials(initial: float, annual_cashflow: float,
                       years: int, discount_rate: float) -> str:
    """计算一项投资/采购的净现值(NPV)与静态投资回收期。
    适用于：已知初始投入、每年净现金流入、年限、折现率，需要量化比较方案时调用。
    参数: initial 初始投入（正数，单位万元）;
          annual_cashflow 每年净现金流入（万元/年）;
          years 项目年限（整数）;
          discount_rate 折现率，如 0.08 表示 8%。"""
    npv = -initial
    for t in range(1, years + 1):
        npv += annual_cashflow / ((1 + discount_rate) ** t)
    payback = initial / annual_cashflow if annual_cashflow > 0 else float('inf')
    return json.dumps({
        "npv": round(npv, 2),
        "payback_years": round(payback, 2) if math.isfinite(payback) else "无回收期",
        "note": "NPV>0 通常说明项目可行；回收期越短风险越低"
    }, ensure_ascii=False)

# ---------------- 工具 3: 政策知识库（可替换为真实搜索 API） ----------------
def search_policy(query: str) -> str:
    """在本地采购/投资政策知识库中做关键词检索，返回相关条款。
    适用于：决策需要参考政策约束（预算上限、补贴、本地化优先）时调用。
    参数: query: 检索关键词，如 '预算'、'本地化' 或 '绿色'。"""
    matched_kw = [k for k in POLICY_KEYWORDS if k in query]
    hits = [p for p in POLICY_KB if any(k in p for k in matched_kw)]
    if not hits:
        return json.dumps({"error": "未检索到相关政策, 可换关键词"},
                          ensure_ascii=False)
    return json.dumps(hits, ensure_ascii=False)


if __name__ == "__main__":
    print("=== 工具1: 钢材供应商 ===")
    print(query_material_db("钢材"))
    print("\n=== 工具2: NPV/回收期 ===")
    print(compute_financials(100, 40, 3, 0.08))
    print("\n=== 工具3: 政策检索 ===")
    print(search_policy("预算"))

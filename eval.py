"""
评估脚本
- Top-K召回准确率：检索结果是否包含期望的手册片段
- 方案可用率：Agent输出是否包含具体步骤和命令
"""
import re
from retriever import HybridRetriever
from agent import ask

# 测试场景（12组典型故障）
TEST_CASES = [
    {
        "query": "S5700交换机CPU占用过高怎么处理？",
        "keywords": ["CPU", "cpu-usage", "占用"],
        "expected_steps": ["查看", "定位", "处理"],
    },
    {
        "query": "Quidway S5000交换机接口灯不亮，网口不通",
        "keywords": ["接口", "网口", "link", "端口"],
        "expected_steps": ["检查", "更换", "确认"],
    },
    {
        "query": "ZXR10 3900E交换机VLAN配置后不同VLAN无法通信",
        "keywords": ["VLAN", "vlan", "接口"],
        "expected_steps": ["配置", "检查", "确认"],
    },
    {
        "query": "华为交换机OSPF邻居无法建立",
        "keywords": ["OSPF", "ospf", "邻居"],
        "expected_steps": ["检查", "确认", "查看"],
    },
    {
        "query": "ZXR10 6900万兆交换机内存使用率过高",
        "keywords": ["内存", "memory", "占用"],
        "expected_steps": ["查看", "定位", "处理"],
    },
    {
        "query": "交换机ACL配置后部分流量被误拦截",
        "keywords": ["ACL", "acl", "访问控制"],
        "expected_steps": ["检查", "修改", "确认"],
    },
    {
        "query": "Quidway S3000交换机STP拓扑频繁变化",
        "keywords": ["STP", "stp", "生成树"],
        "expected_steps": ["检查", "确认", "配置"],
    },
    {
        "query": "华为AR路由器启动后配置丢失",
        "keywords": ["配置", "保存", "启动"],
        "expected_steps": ["保存", "检查", "确认"],
    },
    {
        "query": "ZXR10交换机BGP邻居状态Idle",
        "keywords": ["BGP", "bgp", "邻居"],
        "expected_steps": ["检查", "确认", "查看"],
    },
    {
        "query": "交换机ping对端丢包严重",
        "keywords": ["ping", "丢包", "连通"],
        "expected_steps": ["检查", "定位", "确认"],
    },
    {
        "query": "Quidway S5000P交换机风扇异常告警",
        "keywords": ["风扇", "fan", "告警"],
        "expected_steps": ["检查", "更换", "确认"],
    },
    {
        "query": "ZXR10 2850接入交换机无法通过Telnet登录",
        "keywords": ["Telnet", "telnet", "登录"],
        "expected_steps": ["检查", "配置", "确认"],
    },
]


def eval_retrieval(retriever: HybridRetriever, top_k: int = 3):
    """评估Top-K召回准确率"""
    hits = 0
    total = len(TEST_CASES)
    for case in TEST_CASES:
        chunks = retriever.retrieve(case["query"], top_k=top_k)
        context = " ".join(c.content for c in chunks).lower()
        hit = any(kw.lower() in context for kw in case["keywords"])
        if hit:
            hits += 1
        status = "✓" if hit else "✗"
        print(f"  {status} {case['query'][:40]}...")
    acc = hits / total * 100
    print(f"\nTop-{top_k}召回准确率: {hits}/{total} = {acc:.1f}%")
    return acc


def eval_solution_quality(answers: list):
    """评估方案可用率"""
    usable = 0
    total = len(answers)
    for i, answer in enumerate(answers):
        has_steps = bool(re.search(r"(步骤|1\.|2\.|3\.|第一步|执行)", answer))
        has_cmds = bool(re.search(r"(display|show|system-view|ping|interface|vlan|undo)", answer, re.I))
        has_verify = bool(re.search(r"(验证|确认|检查|查看)", answer))
        score = sum([has_steps, has_cmds, has_verify])
        is_usable = score >= 2
        if is_usable:
            usable += 1
        status = "✓" if is_usable else "✗"
        print(f"  {status} 场景{i+1}: 步骤={has_steps} 命令={has_cmds} 验证={has_verify}")
    rate = usable / total * 100
    print(f"\n方案直接可用率: {usable}/{total} = {rate:.1f}%")
    return rate


def main():
    print("=" * 60)
    print("通信设备排障Agent评估")
    print("=" * 60)

    # 1. 检索评估
    print("\n[1] 检索召回评估")
    retriever = HybridRetriever()
    eval_retrieval(retriever, top_k=3)

    # 2. Agent方案质量评估
    print("\n[2] Agent方案质量评估")
    answers = []
    for i, case in enumerate(TEST_CASES, 1):
        print(f"  场景{i}/{len(TEST_CASES)}: {case['query'][:40]}...")
        try:
            answer = ask(case["query"])
            answers.append(answer)
        except Exception as e:
            print(f"    失败: {e}")
            answers.append("")
    eval_solution_quality(answers)


if __name__ == "__main__":
    main()

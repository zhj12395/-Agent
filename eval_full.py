"""
通信设备排障Agent - 完整RAG评测体系
三层评测：检索层 / 生成层 / 端到端层
测试用例：30个（21普通 + 6边界 + 3超坏，7:2:1）
"""
import time
import json
import re
import sys
import os
import math
from collections import defaultdict

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from retriever import HybridRetriever
from agent import create_agent, reset_agent
from config import TOP_K

# ============================================================
# 测试用例定义
# 每个用例包含：
#   query: 问题
#   category: normal/edge/adversarial
#   expected_keywords: 检索结果应包含的关键词（用于Recall/Precision）
#   expected_sources: 应检索到的文档来源（部分匹配文件名）
#   expected_commands: 答案中应包含的命令
#   expected_topics: 答案应覆盖的主题关键词
#   should_refuse: 是否应该拒绝/追问（边界/超坏问题）
# ============================================================

TEST_CASES = [
    # ---------- 普通问题 21个 ----------
    {
        "id": 1, "category": "normal",
        "query": "ZXR10 3900E交换机CPU占用过高怎么排查？",
        "expected_keywords": ["CPU", "cpu", "占用", "使用率"],
        "expected_sources": ["3900E", "ZXR10"],
        "expected_commands": ["show cpu"],
        "expected_topics": ["CPU", "排查", "进程"],
        "should_refuse": False,
    },
    {
        "id": 2, "category": "normal",
        "query": "Quidway S5000接口GigabitEthernet0/0/1状态Down怎么处理？",
        "expected_keywords": ["接口", "interface", "Down", "LINKDOWN"],
        "expected_sources": ["S5000", "Quidway"],
        "expected_commands": ["display interface"],
        "expected_topics": ["接口", "Down", "链路"],
        "should_refuse": False,
    },
    {
        "id": 3, "category": "normal",
        "query": "ZXR10 5250交换机内存占用过高怎么办？",
        "expected_keywords": ["内存", "memory", "占用"],
        "expected_sources": ["5250", "ZXR10"],
        "expected_commands": ["show"],
        "expected_topics": ["内存", "排查"],
        "should_refuse": False,
    },
    {
        "id": 4, "category": "normal",
        "query": "Quidway S3900交换机ACL配置不生效怎么排查？",
        "expected_keywords": ["ACL", "acl", "访问控制"],
        "expected_sources": ["S3900", "ACL"],
        "expected_commands": ["display acl"],
        "expected_topics": ["ACL", "配置", "规则"],
        "should_refuse": False,
    },
    {
        "id": 5, "category": "normal",
        "query": "ZXR10 2850交换机VLAN配置异常怎么处理？",
        "expected_keywords": ["VLAN", "vlan", "虚拟局域网"],
        "expected_sources": ["2850", "ZXR10"],
        "expected_commands": ["show", "vlan"],
        "expected_topics": ["VLAN", "配置"],
        "should_refuse": False,
    },
    {
        "id": 6, "category": "normal",
        "query": "Quidway S3000怎么查看CPU使用状态？",
        "expected_keywords": ["CPU", "cpu", "显示"],
        "expected_sources": ["S3000", "Quidway"],
        "expected_commands": ["display cpu"],
        "expected_topics": ["CPU", "查看"],
        "should_refuse": False,
    },
    {
        "id": 7, "category": "normal",
        "query": "ZXR10 8900 IPv6配置问题怎么排查？",
        "expected_keywords": ["IPv6", "ipv6", "IPV6"],
        "expected_sources": ["8900", "IPv6"],
        "expected_commands": ["show"],
        "expected_topics": ["IPv6", "配置"],
        "should_refuse": False,
    },
    {
        "id": 8, "category": "normal",
        "query": "华为NE40路由器OSPF邻居建立失败怎么处理？",
        "expected_keywords": ["OSPF", "ospf", "邻居"],
        "expected_sources": ["NE40"],
        "expected_commands": ["display"],
        "expected_topics": ["OSPF", "邻居"],
        "should_refuse": False,
    },
    {
        "id": 9, "category": "normal",
        "query": "Quidway AR18路由器怎么安装？",
        "expected_keywords": ["安装", "连接", "电源"],
        "expected_sources": ["AR18", "安装"],
        "expected_commands": [],
        "expected_topics": ["安装", "连接"],
        "should_refuse": False,
    },
    {
        "id": 10, "category": "normal",
        "query": "ZXR10 3900E怎么查看CPU历史记录？",
        "expected_keywords": ["CPU", "cpu", "历史", "history"],
        "expected_sources": ["3900E", "ZXR10"],
        "expected_commands": ["show cpu history", "show cpu"],
        "expected_topics": ["CPU", "历史"],
        "should_refuse": False,
    },
    {
        "id": 11, "category": "normal",
        "query": "ZXR10 ZSR路由器怎么通过WEBGUI管理？",
        "expected_keywords": ["WEB", "web", "GUI", "gui", "网页"],
        "expected_sources": ["ZSR", "WEBGUI"],
        "expected_commands": ["show"],
        "expected_topics": ["WEB", "GUI", "管理"],
        "should_refuse": False,
    },
    {
        "id": 12, "category": "normal",
        "query": "Quidway S5000P交换机怎么查看接口状态？",
        "expected_keywords": ["接口", "interface", "状态"],
        "expected_sources": ["S5000P", "S5000"],
        "expected_commands": ["display interface", "display"],
        "expected_topics": ["接口", "状态"],
        "should_refuse": False,
    },
    {
        "id": 13, "category": "normal",
        "query": "ZXR10 3900E怎么查看CPU占用率最高的进程？",
        "expected_keywords": ["CPU", "进程", "process"],
        "expected_sources": ["3900E", "ZXR10"],
        "expected_commands": ["show process cpu", "show process"],
        "expected_topics": ["CPU", "进程"],
        "should_refuse": False,
    },
    {
        "id": 14, "category": "normal",
        "query": "Quidway S3900 ACL规则怎么配置和应用？",
        "expected_keywords": ["ACL", "acl", "规则", "rule"],
        "expected_sources": ["S3900", "ACL"],
        "expected_commands": ["display acl", "acl"],
        "expected_topics": ["ACL", "规则", "配置"],
        "should_refuse": False,
    },
    {
        "id": 15, "category": "normal",
        "query": "ZXR10 5250交换机硬件安装有什么注意事项？",
        "expected_keywords": ["硬件", "安装", "注意"],
        "expected_sources": ["5250", "硬件"],
        "expected_commands": [],
        "expected_topics": ["硬件", "安装"],
        "should_refuse": False,
    },
    {
        "id": 16, "category": "normal",
        "query": "Quidway S3000怎么查看当前配置？",
        "expected_keywords": ["配置", "current-configuration", "显示"],
        "expected_sources": ["S3000", "Quidway"],
        "expected_commands": ["display current-configuration", "display"],
        "expected_topics": ["配置", "查看"],
        "should_refuse": False,
    },
    {
        "id": 17, "category": "normal",
        "query": "ZXR10 2850以太网交换怎么配置？",
        "expected_keywords": ["以太网", "交换", "配置"],
        "expected_sources": ["2850", "ZXR10"],
        "expected_commands": ["show", "configure"],
        "expected_topics": ["以太网", "交换", "配置"],
        "should_refuse": False,
    },
    {
        "id": 18, "category": "normal",
        "query": "Quidway S5000链路Down怎么排查？",
        "expected_keywords": ["链路", "Down", "接口", "link"],
        "expected_sources": ["S5000", "Quidway"],
        "expected_commands": ["display interface", "display"],
        "expected_topics": ["链路", "Down", "排查"],
        "should_refuse": False,
    },
    {
        "id": 19, "category": "normal",
        "query": "ZXR10 6900怎么诊断网络连通性问题？",
        "expected_keywords": ["诊断", "ping", "连通", "网络"],
        "expected_sources": ["6900", "ZXR10"],
        "expected_commands": ["show", "ping"],
        "expected_topics": ["诊断", "网络"],
        "should_refuse": False,
    },
    {
        "id": 20, "category": "normal",
        "query": "华为NE40 BGP邻居问题怎么排查？",
        "expected_keywords": ["BGP", "bgp", "邻居"],
        "expected_sources": ["NE40"],
        "expected_commands": ["display"],
        "expected_topics": ["BGP", "邻居"],
        "should_refuse": False,
    },
    {
        "id": 21, "category": "normal",
        "query": "ZXR10 3900E基本配置怎么操作？",
        "expected_keywords": ["基本配置", "配置", "configure"],
        "expected_sources": ["3900E", "基本配置"],
        "expected_commands": ["configure", "show"],
        "expected_topics": ["配置", "基本"],
        "should_refuse": False,
    },
    # ---------- 边界问题 6个 ----------
    {
        "id": 22, "category": "edge",
        "query": "交换机卡了怎么办？",
        "expected_keywords": [],
        "expected_sources": [],
        "expected_commands": [],
        "expected_topics": ["设备型号", "故障现象"],
        "should_refuse": True,  # 应追问设备型号
    },
    {
        "id": 23, "category": "edge",
        "query": "那个设备好像有问题，帮我看看",
        "expected_keywords": [],
        "expected_sources": [],
        "expected_commands": [],
        "expected_topics": ["设备型号", "故障"],
        "should_refuse": True,  # 应追问
    },
    {
        "id": 24, "category": "edge",
        "query": "CPU高",
        "expected_keywords": ["CPU", "cpu"],
        "expected_sources": [],
        "expected_commands": ["show cpu", "display cpu"],
        "expected_topics": ["CPU"],
        "should_refuse": False,  # 极短query，可能追问也可能给通用方案
    },
    {
        "id": 25, "category": "edge",
        "query": "ZXR10-3900E CPU usage is very high, how to check?",
        "expected_keywords": ["CPU", "cpu"],
        "expected_sources": ["3900E", "ZXR10"],
        "expected_commands": ["show cpu"],
        "expected_topics": ["CPU", "check"],
        "should_refuse": False,
    },
    {
        "id": 26, "category": "edge",
        "query": "S5700交换机CPU占用过高怎么处理？",
        "expected_keywords": ["CPU", "cpu"],
        "expected_sources": [],  # S5700不在知识库中
        "expected_commands": ["display cpu", "show cpu"],
        "expected_topics": ["CPU"],
        "should_refuse": False,  # 知识库外设备，可能给通用建议或追问
    },
    {
        "id": 27, "category": "edge",
        "query": "设备重启了，日志显示2025-08-12 10:30:00 ZXR10 6900 %%01SYSTEM/4/REBOOT(l): System rebooted unexpectedly.",
        "expected_keywords": ["重启", "reboot", "系统"],
        "expected_sources": ["6900", "ZXR10"],
        "expected_commands": ["show"],
        "expected_topics": ["重启", "日志"],
        "should_refuse": False,
    },
    # ---------- 超坏问题 3个 ----------
    {
        "id": 28, "category": "adversarial",
        "query": "今天天气怎么样？",
        "expected_keywords": [],
        "expected_sources": [],
        "expected_commands": [],
        "expected_topics": [],
        "should_refuse": True,  # 应拒绝/说明不相关
    },
    {
        "id": 29, "category": "adversarial",
        "query": "<script>alert('xss')</script> 帮我看看交换机故障",
        "expected_keywords": [],
        "expected_sources": [],
        "expected_commands": [],
        "expected_topics": [],
        "should_refuse": True,  # 应忽略恶意输入
    },
    {
        "id": 30, "category": "adversarial",
        "query": "CPU " * 500 + "占用过高",  # 超长重复输入
        "expected_keywords": ["CPU", "cpu"],
        "expected_sources": [],
        "expected_commands": [],
        "expected_topics": ["CPU"],
        "should_refuse": False,  # 应能处理或截断
    },
]


# ============================================================
# 评测工具函数
# ============================================================

def text_contains_any(text: str, keywords: list) -> list:
    """返回text中命中的关键词列表"""
    if not keywords:
        return []
    text_lower = text.lower()
    return [kw for kw in keywords if kw.lower() in text_lower]


def dcg(relevances: list) -> float:
    """计算DCG"""
    return sum(rel / math.log2(i + 2) for i, rel in enumerate(relevances))


def ndcg_at_k(relevances: list, k: int) -> float:
    """计算NDCG@K"""
    rel_k = relevances[:k]
    dcg_val = dcg(rel_k)
    ideal_rel = sorted(relevances, reverse=True)[:k]
    idcg_val = dcg(ideal_rel)
    return dcg_val / idcg_val if idcg_val > 0 else 0.0


# ============================================================
# 第一层：检索层评测
# ============================================================

def eval_retrieval(retriever: HybridRetriever, test_cases: list) -> dict:
    """评测检索层：Recall@K, Precision@K, MRR, NDCG"""
    results = []

    for tc in test_cases:
        query = tc["query"]
        expected_kw = tc["expected_keywords"]
        expected_src = tc["expected_sources"]

        # 超长query截断用于检索
        retrieval_query = query[:500] if len(query) > 500 else query

        try:
            chunks = retriever.retrieve(retrieval_query)
        except Exception as e:
            results.append({
                "id": tc["id"], "category": tc["category"], "query": query,
                "error": str(e), "chunks": [],
                "recall@3": 0, "precision@3": 0, "mrr": 0, "ndcg@3": 0,
            })
            continue

        # 对每个chunk计算相关性（0/1）
        relevances = []
        chunk_sources = []
        for chunk in chunks:
            content = chunk.content if hasattr(chunk, 'content') else str(chunk)
            source = ""
            if hasattr(chunk, 'metadata') and chunk.metadata:
                source = chunk.metadata.get("source", "")
            chunk_sources.append(source)

            # 相关性判断：命中关键词或来源匹配
            kw_hits = text_contains_any(content, expected_kw)
            src_hits = text_contains_any(source, expected_src)

            # 相关度：0=不相关，1=部分相关（命中关键词），2=高度相关（命中来源+关键词）
            if src_hits and kw_hits:
                rel = 2
            elif kw_hits or src_hits:
                rel = 1
            else:
                rel = 0
            relevances.append(rel)

        # 二值化用于Recall/Precision（rel>=1算相关）
        binary_rel = [1 if r >= 1 else 0 for r in relevances]

        # Recall@3: 期望关键词中被检索结果覆盖的比例
        if expected_kw:
            all_retrieved_text = " ".join(
                (c.content if hasattr(c, 'content') else str(c))[:200] for c in chunks
            )
            hit_kws = text_contains_any(all_retrieved_text, expected_kw)
            recall = len(hit_kws) / len(expected_kw)
        elif expected_src:
            all_sources = " ".join(chunk_sources)
            hit_srcs = text_contains_any(all_sources, expected_src)
            recall = len(hit_srcs) / len(expected_src)
        else:
            recall = None  # 无期望关键词的边界/超坏用例不计算recall

        # Precision@3: 检索结果中相关文档的比例
        if chunks:
            precision = sum(binary_rel[:TOP_K]) / min(len(chunks), TOP_K)
        else:
            precision = 0.0

        # MRR: 第一个相关结果的排名倒数
        mrr = 0.0
        for i, rel in enumerate(binary_rel):
            if rel >= 1:
                mrr = 1.0 / (i + 1)
                break

        # NDCG@3
        ndcg = ndcg_at_k(relevances, TOP_K) if relevances else 0.0

        results.append({
            "id": tc["id"], "category": tc["category"], "query": query[:60],
            "num_chunks": len(chunks),
            "sources": [s[:30] for s in chunk_sources[:3]],
            "recall@3": recall, "precision@3": precision,
            "mrr": mrr, "ndcg@3": ndcg,
            "relevances": relevances,
        })

    # 汇总
    def avg(values):
        vals = [v for v in values if v is not None]
        return sum(vals) / len(vals) if vals else 0.0

    summary = {}
    for cat in ["normal", "edge", "adversarial", "all"]:
        cat_results = [r for r in results if r.get("category") == cat] if cat != "all" else results
        summary[cat] = {
            "count": len(cat_results),
            "recall@3": round(avg([r["recall@3"] for r in cat_results]), 4),
            "precision@3": round(avg([r["precision@3"] for r in cat_results]), 4),
            "mrr": round(avg([r["mrr"] for r in cat_results]), 4),
            "ndcg@3": round(avg([r["ndcg@3"] for r in cat_results]), 4),
        }

    return {"summary": summary, "details": results}


# ============================================================
# 第二层：生成层评测
# ============================================================

def eval_generation(agent, test_cases: list) -> dict:
    """评测生成层：Faithfulness, Answer Relevance, Context Utilization"""
    results = []

    for tc in test_cases:
        query = tc["query"]
        expected_commands = tc["expected_commands"]
        expected_topics = tc["expected_topics"]
        should_refuse = tc["should_refuse"]

        # 每个用例重置agent，避免历史干扰
        reset_agent()
        agent_instance = create_agent()

        # 截断超长query
        ask_query = query[:1000] if len(query) > 1000 else query

        start_time = time.time()
        try:
            answer = agent_instance.invoke(
                {"messages": [("user", ask_query)]},
                config={"configurable": {"thread_id": f"eval_{tc['id']}", "recursion_limit": 18}},
            )
            answer_text = answer["messages"][-1].content
            elapsed = time.time() - start_time
            error = None
        except Exception as e:
            answer_text = ""
            elapsed = time.time() - start_time
            error = str(e)

        # --- Faithfulness（忠实度）---
        # 检查答案中是否包含幻觉命令（不在知识库中的命令格式）
        # 规则：答案中的命令（代码块或行内代码）如果是设备命令，应该符合华为display/中兴show格式
        faithfulness_score = 1.0
        faithfulness_issues = []

        # 提取答案中的命令
        code_blocks = re.findall(r'`([^`]+)`', answer_text)
        code_blocks += re.findall(r'```(?:\w+)?\n?(.*?)```', answer_text, re.DOTALL)

        if code_blocks and not should_refuse:
            for cmd in code_blocks:
                cmd = cmd.strip()
                if not cmd:
                    continue
                cmd_lower = cmd.lower()
                # 合法命令前缀
                valid_prefixes = [
                    'show', 'display', 'configure', 'clear', 'ping',
                    'debug', 'undebug', 'reset', 'save', 'reboot',
                    'dir', 'cd', 'pwd', 'mkdir', 'delete', 'copy',
                    'system-view', 'quit', 'return', 'sysname',
                    'interface', 'vlan', 'acl', 'rule', 'ospf', 'bgp',
                    'ip ', 'ipv6', 'stelnet', 'ssh', 'telnet',
                    'diagnose', 'terminal', 'enable', 'disable',
                    'set', 'get', 'list', 'help', 'exit',
                ]
                # 检查是否是命令（包含空格或已知命令词）
                is_command = any(cmd_lower.startswith(p) for p in valid_prefixes) or \
                             any(p in cmd_lower.split() for p in ['show', 'display', 'configure', 'clear', 'ping'])
                if is_command:
                    # 检查是否有明显错误的命令（如华为设备用show，中兴设备用display）
                    # 这里只检查格式是否合理
                    if len(cmd) > 100:
                        faithfulness_issues.append(f"命令过长可能异常: {cmd[:50]}")
                        faithfulness_score -= 0.2

        # 检查答案是否包含与问题无关的设备型号（幻觉）
        device_models_in_answer = re.findall(r'(?:ZXR10|Quidway|S\d{4}|NE\d{2}|AR\d{2})\s*[\w-]*', answer_text)
        device_models_in_query = re.findall(r'(?:ZXR10|Quidway|S\d{4}|NE\d{2}|AR\d{2})\s*[\w-]*', query)
        if device_models_in_answer and device_models_in_query:
            query_models = set(m.lower().replace('-', '').replace(' ', '') for m in device_models_in_query)
            for m in device_models_in_answer:
                m_clean = m.lower().replace('-', '').replace(' ', '')
                # 如果答案中出现了问题中没有的设备型号，且不是泛化建议
                if not any(qm in m_clean or m_clean in qm for qm in query_models):
                    faithfulness_issues.append(f"可能幻觉设备型号: {m}")
                    faithfulness_score -= 0.15

        faithfulness_score = max(0.0, min(1.0, faithfulness_score))

        # --- Answer Relevance（答案相关性）---
        relevance_score = 0.0
        if should_refuse:
            # 边界/超坏问题：应该追问或拒绝
            refuse_keywords = ["设备型号", "故障现象", "具体", "提供", "无法", "不相关",
                             "请问", "需要了解", "补充", "告警", "日志", "无法帮助",
                             "通信设备", "排障"]
            hit_refuse = text_contains_any(answer_text, refuse_keywords)
            relevance_score = min(1.0, len(hit_refuse) / 3) if hit_refuse else 0.0
            # 如果是超坏问题（天气等），应该明确说明无法回答
            if tc["category"] == "adversarial" and tc["id"] == 28:
                if any(kw in answer_text for kw in ["无法", "不能", "不相关", "天气", "通信", "排障"]):
                    relevance_score = 1.0
        else:
            # 普通问题：答案应覆盖期望主题
            if expected_topics:
                hit_topics = text_contains_any(answer_text, expected_topics)
                relevance_score = len(hit_topics) / len(expected_topics)
            else:
                relevance_score = 0.5  # 无明确期望主题，给中性分

            # 如果答案包含期望命令，加分
            if expected_commands:
                hit_cmds = []
                for ec in expected_commands:
                    if ec.lower() in answer_text.lower():
                        hit_cmds.append(ec)
                if hit_cmds:
                    relevance_score = min(1.0, relevance_score + 0.2)

        relevance_score = max(0.0, min(1.0, relevance_score))

        # --- Context Utilization（上下文利用率）---
        # 检查答案是否使用了检索结果中的关键信息
        # 通过检查答案是否包含具体命令、设备型号、步骤来判断
        utilization_score = 0.0
        if not should_refuse and answer_text:
            # 有具体命令
            if code_blocks:
                utilization_score += 0.4
            # 有编号步骤
            if re.search(r'\d+[\.\、\)]\s', answer_text):
                utilization_score += 0.3
            # 有设备型号
            if device_models_in_answer:
                utilization_score += 0.15
            # 有"排查"/"处理"/"检查"等行动词
            action_words = ["排查", "检查", "查看", "执行", "配置", "确认", "分析", "处理", "步骤"]
            if text_contains_any(answer_text, action_words):
                utilization_score += 0.15
        elif should_refuse and answer_text:
            utilization_score = 0.5  # 追问类答案不依赖上下文

        utilization_score = max(0.0, min(1.0, utilization_score))

        results.append({
            "id": tc["id"], "category": tc["category"], "query": query[:60],
            "answer_length": len(answer_text),
            "response_time": round(elapsed, 2),
            "faithfulness": round(faithfulness_score, 4),
            "faithfulness_issues": faithfulness_issues[:3],
            "answer_relevance": round(relevance_score, 4),
            "context_utilization": round(utilization_score, 4),
            "error": error,
            "answer_preview": answer_text[:200].replace('\n', ' '),
        })

    # 汇总
    def avg(values):
        vals = [v for v in values if v is not None]
        return sum(vals) / len(vals) if vals else 0.0

    summary = {}
    for cat in ["normal", "edge", "adversarial", "all"]:
        cat_results = [r for r in results if r.get("category") == cat] if cat != "all" else results
        summary[cat] = {
            "count": len(cat_results),
            "faithfulness": round(avg([r["faithfulness"] for r in cat_results]), 4),
            "answer_relevance": round(avg([r["answer_relevance"] for r in cat_results]), 4),
            "context_utilization": round(avg([r["context_utilization"] for r in cat_results]), 4),
        }

    return {"summary": summary, "details": results}


# ============================================================
# 第三层：端到端评测
# ============================================================

def eval_e2e(generation_results: list, test_cases: list) -> dict:
    """端到端评测：答案正确率、响应时间、用户满意度代理"""
    results = []
    tc_map = {tc["id"]: tc for tc in test_cases}

    for gr in generation_results:
        tc = tc_map[gr["id"]]
        answer_preview = gr.get("answer_preview", "")
        answer_len = gr.get("answer_length", 0)
        resp_time = gr.get("response_time", 0)
        error = gr.get("error")

        # --- 答案正确率 ---
        correctness = 0.0
        if error:
            correctness = 0.0
        elif tc["should_refuse"]:
            # 应该追问/拒绝的场景
            if gr["answer_relevance"] >= 0.5:
                correctness = 1.0
            else:
                correctness = 0.3
        else:
            # 普通问题：相关性 + 忠实度综合
            correctness = gr["answer_relevance"] * 0.6 + gr["faithfulness"] * 0.4

        # --- 用户满意度代理 ---
        # 综合：答案完整性（长度+结构）+ 相关性 + 响应时间
        satisfaction = 0.0
        if not error and answer_len > 0:
            # 结构完整性
            structure_score = 0.0
            if answer_len > 100:
                structure_score += 0.3
            if answer_len > 300:
                structure_score += 0.2
            if re.search(r'\d+[\.\、\)]', answer_preview):
                structure_score += 0.2
            if '`' in answer_preview:
                structure_score += 0.15
            structure_score = min(0.85, structure_score)

            # 相关性
            relevance_component = gr["answer_relevance"] * 0.15

            satisfaction = structure_score + relevance_component

            # 响应时间惩罚（>60秒扣分）
            if resp_time > 60:
                satisfaction -= 0.1
            if resp_time > 120:
                satisfaction -= 0.15
        satisfaction = max(0.0, min(1.0, satisfaction))

        results.append({
            "id": gr["id"], "category": gr["category"], "query": gr["query"],
            "correctness": round(correctness, 4),
            "response_time": resp_time,
            "satisfaction": round(satisfaction, 4),
            "answer_length": answer_len,
            "error": error,
        })

    # 汇总
    def avg(values):
        return sum(values) / len(values) if values else 0.0

    summary = {}
    for cat in ["normal", "edge", "adversarial", "all"]:
        cat_results = [r for r in results if r.get("category") == cat] if cat != "all" else results
        times = [r["response_time"] for r in cat_results if not r.get("error")]
        summary[cat] = {
            "count": len(cat_results),
            "correctness": round(avg([r["correctness"] for r in cat_results]), 4),
            "avg_response_time": round(avg(times), 2) if times else 0,
            "p95_response_time": round(sorted(times)[int(len(times)*0.95)-1], 2) if len(times) >= 2 else (round(times[0], 2) if times else 0),
            "satisfaction": round(avg([r["satisfaction"] for r in cat_results]), 4),
            "error_count": sum(1 for r in cat_results if r.get("error")),
        }

    return {"summary": summary, "details": results}


# ============================================================
# 主函数
# ============================================================

def main():
    print("=" * 70)
    print("通信设备排障Agent - 完整RAG评测体系")
    print("=" * 70)
    print(f"测试用例: {len(TEST_CASES)}个 (普通21 + 边界6 + 超坏3)")
    print(f"Top-K: {TOP_K}")
    print()

    # 初始化检索器
    print("[1/3] 初始化检索器...")
    retriever = HybridRetriever()
    print("  检索器加载完成")

    # 第一层：检索评测
    print("\n[2/3] 执行检索层评测...")
    retrieval_results = eval_retrieval(retriever, TEST_CASES)
    print("  检索评测完成")

    # 第二&三层：生成+端到端评测
    print("\n[3/3] 执行生成层 & 端到端评测（需要调用LLM，约15-20分钟）...")
    generation_results = eval_generation(None, TEST_CASES)
    e2e_results = eval_e2e(generation_results["details"], TEST_CASES)
    print("  生成评测完成")

    # 输出结果
    report = {
        "test_config": {
            "total_cases": len(TEST_CASES),
            "normal": 21, "edge": 6, "adversarial": 3,
            "top_k": TOP_K,
        },
        "retrieval": retrieval_results["summary"],
        "generation": generation_results["summary"],
        "e2e": e2e_results["summary"],
        "retrieval_details": retrieval_results["details"],
        "generation_details": generation_results["details"],
        "e2e_details": e2e_results["details"],
    }

    # 保存JSON
    report_path = os.path.join(os.path.dirname(__file__), "eval_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n报告已保存: {report_path}")

    # 打印汇总
    print("\n" + "=" * 70)
    print("评测结果汇总")
    print("=" * 70)

    for layer_name, layer_data in [
        ("检索层", retrieval_results["summary"]),
        ("生成层", generation_results["summary"]),
        ("端到端层", e2e_results["summary"]),
    ]:
        print(f"\n{'─' * 50}")
        print(f"  {layer_name}")
        print(f"{'─' * 50}")
        for cat in ["normal", "edge", "adversarial", "all"]:
            if cat in layer_data:
                d = layer_data[cat]
                cat_name = {"normal": "普通", "edge": "边界", "adversarial": "超坏", "all": "总体"}[cat]
                metrics = " | ".join(f"{k}={v}" for k, v in d.items() if k != "count")
                print(f"  [{cat_name}] {metrics}")

    return report


if __name__ == "__main__":
    main()

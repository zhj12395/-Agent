"""
ReAct排障Agent (langgraph版本)
- 核心：Agent自主决策工具调用顺序，不是固定pipeline
- 工具：search_knowledge_base（检索）、parse_log、validate_params、generate_command
- 信息不足时主动追问，不臆测
- 多轮对话基于checkpointer记忆，自动截断防止超长
"""
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

from config import (
    LLM_BASE, LLM_MODEL, LLM_API_KEY, LLM_TEMPERATURE,
    MEMORY_K, MAX_ITERATIONS, AGENT_VERBOSE,
)
from retriever import HybridRetriever
from tools import TOOL_LIST

SYSTEM_PROMPT = """你是一名通信设备运维排障专家。用户描述故障后，你需要检索知识库、解析日志、生成命令，给出可执行的处置方案。

## 核心原则：先检索，后判断
- 用户消息中**只要包含设备型号或故障现象**，第一步就调用 search_knowledge_base 检索，**不要先追问**。
- 检索结果能支撑回答时，直接给出方案；检索结果不相关时，换关键词再检索一次（最多2次）。
- 只有在以下情况才追问用户：(1) 完全没有设备型号且无法从描述推断；(2) 用户描述模糊到无法确定故障类型（如只说"设备坏了"）。
- 追问最多一次，不要反复追问。

## 工作流程
1. **检索**：用设备型号+故障关键词检索知识库（如"ZXR10 3900E CPU"）。
2. **解析**：用户提供了日志时，用 parse_log 提取型号/告警码/症状。
3. **生成命令**：用 generate_command 生成查看/诊断命令，**不要自己编造命令格式**。华为设备用 display，中兴设备用 show。
4. **输出**：给出结构化方案——故障定位、可能原因、处置步骤（编号+具体命令）、验证方法。

## 规则
- 命令只生成建议，不实际执行。
- 回答用中文，步骤编号，命令用代码块。
- 知识库中没有的内容，明确说明"知识库未覆盖"，不要编造。
- 用户追问已有方案的细节时，基于上下文直接回答，不需要重新检索。"""

# token预算：max-model-len=4096，留512给输出
MAX_INPUT_TOKENS = 3500
# 粗略估算：中文1字≈1.5token，英文1词≈1token
# 工具返回结果截断长度（字符）
MAX_TOOL_RESULT_CHARS = 800
# 保留最近几轮对话（每轮=user+assistant+tool messages）
KEEP_RECENT_TURNS = 3


def _estimate_tokens(messages: list) -> int:
    """粗略估算消息列表的token数"""
    total = 0
    for msg in messages:
        content = getattr(msg, 'content', '') or ''
        if isinstance(content, list):
            content = ' '.join(str(c) for c in content)
        # 中文约1.5token/字，英文约1token/词，取平均1.3
        total += int(len(str(content)) * 1.3) + 10  # 每条消息开销
    return total


def _trim_messages(messages: list) -> list:
    """截断消息历史，防止超过上下文长度限制"""
    if not messages:
        return messages

    # 第一条是SystemMessage，始终保留
    system_msg = messages[0] if isinstance(messages[0], SystemMessage) else None
    other_msgs = messages[1:] if system_msg else messages

    # 1. 截断过长的工具返回结果
    trimmed = []
    for msg in other_msgs:
        content = getattr(msg, 'content', '') or ''
        if isinstance(content, str) and len(content) > MAX_TOOL_RESULT_CHARS:
            # ToolMessage的content截断
            msg.content = content[:MAX_TOOL_RESULT_CHARS] + "\n...(内容已截断)"
        trimmed.append(msg)

    # 2. 从后往前保留最近的消息，直到token预算
    result = []
    token_count = _estimate_tokens([system_msg]) if system_msg else 0
    for msg in reversed(trimmed):
        msg_tokens = int(len(str(getattr(msg, 'content', '') or '')) * 1.3) + 10
        if token_count + msg_tokens > MAX_INPUT_TOKENS:
            break
        result.insert(0, msg)
        token_count += msg_tokens

    if system_msg:
        result.insert(0, system_msg)
    return result


def create_agent():
    """创建ReAct Agent (langgraph)"""
    retriever = HybridRetriever()

    @tool
    def search_knowledge_base(query: str) -> str:
        """检索通信设备知识库，获取与故障相关的手册内容。
        输入：故障描述、设备型号、告警码等关键词。
        输出：相关手册片段，包含故障现象、根因分析和处置方案。
        """
        chunks = retriever.retrieve(query)
        if not chunks:
            return "未检索到相关内容，请尝试换一个关键词（如设备型号+故障现象）。"
        result = retriever.format_context(chunks)
        # 截断检索结果，防止单次工具返回过长
        if len(result) > MAX_TOOL_RESULT_CHARS:
            result = result[:MAX_TOOL_RESULT_CHARS] + "\n...(更多内容已截断)"
        return result

    all_tools = [search_knowledge_base] + TOOL_LIST

    llm = ChatOpenAI(
        model=LLM_MODEL,
        base_url=LLM_BASE,
        api_key=LLM_API_KEY,
        temperature=LLM_TEMPERATURE,
        max_tokens=512,
    )

    memory = MemorySaver()

    agent = create_react_agent(
        model=llm,
        tools=all_tools,
        prompt=SYSTEM_PROMPT,
        checkpointer=memory,
        debug=AGENT_VERBOSE,
    )
    return agent


_agent_instance = None


def get_agent():
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = create_agent()
    return _agent_instance


def reset_agent():
    """重置Agent（清空对话历史）"""
    global _agent_instance
    _agent_instance = None


def ask(question: str) -> str:
    """对外接口：提问并获取回答"""
    agent = get_agent()

    # 获取当前历史，截断后更新state
    state = agent.get_state(config={"configurable": {"thread_id": "default"}})
    if state.values and "messages" in state.values:
        old_messages = state.values["messages"]
        trimmed = _trim_messages(old_messages)
        if len(trimmed) < len(old_messages):
            # 更新state为截断后的消息
            agent.update_state(
                config={"configurable": {"thread_id": "default"}},
                values={"messages": trimmed},
            )

    result = agent.invoke(
        {"messages": [HumanMessage(content=question)]},
        config={"configurable": {"thread_id": "default", "recursion_limit": MAX_ITERATIONS * 3}},
    )
    return result["messages"][-1].content


if __name__ == "__main__":
    print("Agent初始化中...")
    answer = ask("S5700交换机CPU占用过高怎么处理？")
    print("\n=== 回答 ===")
    print(answer)

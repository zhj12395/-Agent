"""
Streamlit前端 - 通信设备排障Agent对话界面
启动: streamlit run app.py --server.port 6006 --server.address 0.0.0.0
"""
import requests
import streamlit as st
from config import API_PORT

API_URL = f"http://localhost:{API_PORT}"

st.set_page_config(
    page_title="通信设备排障Agent",
    page_icon="🔧",
    layout="wide",
)

st.title("🔧 通信设备运维排障Agent")
st.caption("基于华为/中兴设备手册知识库 · RAG + ReAct Agent · 私有部署")

# 初始化
if "messages" not in st.session_state:
    st.session_state.messages = []

# 侧边栏
with st.sidebar:
    st.header("使用说明")
    st.markdown("""
    **支持的排障场景：**
    - 设备CPU/内存过高
    - 接口/链路Down
    - VLAN/ACL配置异常
    - OSPF/BGP邻居问题
    - 设备异常重启
    - 硬件/环境告警

    **提问建议：**
    - 说明设备型号（如S5700、ZXR10 3900E）
    - 描述故障现象
    - 提供告警码或日志片段
    """)
    if st.button("清空对话"):
        st.session_state.messages = []
        try:
            requests.post(f"{API_URL}/reset", timeout=10)
        except Exception:
            pass
        st.rerun()

# 显示历史消息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 输入框
if prompt := st.chat_input("请描述故障现象，例如：S5700交换机CPU占用过高，有ALM_0x0001告警"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Agent正在分析..."):
            try:
                resp = requests.post(
                    f"{API_URL}/chat",
                    json={"message": prompt},
                    timeout=180,
                )
                if resp.status_code == 200:
                    answer = resp.json().get("answer", "（无回复）")
                else:
                    answer = f"API错误: {resp.status_code}"
            except requests.exceptions.ConnectionError:
                answer = "❌ 无法连接后端服务，请确认FastAPI已启动（端口8001）"
            except Exception as e:
                answer = f"❌ 请求失败: {e}"
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})

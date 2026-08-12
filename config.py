"""全局配置 - 支持环境变量覆盖，方便本地/AutoDL切换"""
import os
from pathlib import Path

# ============ 路径配置 ============
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MANUAL_DIR = DATA_DIR / "manuals"
CHROMA_DIR = DATA_DIR / "chroma"
BM25_PATH = DATA_DIR / "bm25_index.pkl"

# ============ 模型配置 ============
# Embedding 模型（本地CPU跑，不抢vLLM显存）
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-large-zh-v1.5")
EMBED_DEVICE = os.getenv("EMBED_DEVICE", "cpu")

# LLM 配置（vLLM OpenAI兼容接口）
LLM_BASE = os.getenv("LLM_BASE", "http://localhost:8000/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen2.5-14B")
LLM_API_KEY = os.getenv("LLM_API_KEY", "EMPTY")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))

# ============ 分块配置 ============
MAX_CHUNK_CHARS = 450       # 子块最大字符数（BGE 512 token留余量）
CHUNK_OVERLAP = 50         # 段落间重叠字符
TABLE_MAX_CHARS = 2000     # 表格整体保留上限

# ============ 检索配置 ============
TOP_K = 3                  # 最终返回给LLM的块数
RETRIEVE_CANDIDATES = 9    # 每路检索候选数
RRF_K = 60                 # RRF融合常数
W_BM25_DEFAULT = 0.3       # 无实体时BM25权重
W_SEM_DEFAULT = 0.7        # 无实体时语义权重
W_BM25_ENTITY = 0.6        # 命中实体时BM25权重
W_SEM_ENTITY = 0.4         # 命中实体时语义权重

# ============ Agent配置 ============
MEMORY_K = 5               # 对话记忆窗口
MAX_ITERATIONS = 6         # ReAct最大迭代次数
AGENT_VERBOSE = False

# ============ 服务配置 ============
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8001"))
STREAMLIT_PORT = int(os.getenv("STREAMLIT_PORT", "8501"))


# ============ 设备型号标准化 ============
# 严格的设备型号正则（仅ASCII，不匹配中文）
STRICT_MODEL_RE = (
    r"(?:ZXR10[\s_-]?\d{3,4}[A-Za-z]*"
    r"|Quidway[\s_-]?[A-Z]?\d{3,4}[A-Za-z-]*"
    r"|S\d{4}[A-Za-z-]*"
    r"|NE\d{2,4}[A-Za-z]*"
    r"|AR\d{2,4}[A-Za-z-]*"
    r"|ZXG10[\s_-]?[A-Za-z0-9-]+)"
)


def normalize_model(name: str) -> str:
    """统一设备型号格式：大写 + 去空格/连字符/下划线"""
    return name.upper().replace(" ", "").replace("-", "").replace("_", "")

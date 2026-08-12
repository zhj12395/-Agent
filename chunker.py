"""
通信设备手册语义分块器
- pypdf提取PDF文本，按行分类（标题/表格/正文）
- 标题栈维护"产品型号→故障分类→故障现象→根因→处置"层级
- 表格整体保留
- 故障案例按"现象-根因-方案"三元组切分
- 父子块：超过MAX_CHUNK_CHARS的块拆为子块用于embedding，父块完整内容给LLM
- related_ids做context expansion
"""
import re
import hashlib
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from pathlib import Path

from pypdf import PdfReader
import jieba

from config import MAX_CHUNK_CHARS, CHUNK_OVERLAP, TABLE_MAX_CHARS, STRICT_MODEL_RE, normalize_model


def tokenize(text: str) -> list:
    """jieba分词，用于BM25"""
    return [w for w in jieba.lcut(text) if w.strip()]

# 故障案例字段关键词
CASE_FIELDS = {
    "symptom": ["故障现象", "现象描述", "故障描述", "问题描述", "故障表现"],
    "cause":   ["根因分析", "原因分析", "故障原因", "可能原因", "原因"],
    "solution": ["处置方案", "处理方案", "解决方法", "处理步骤", "故障处理", "操作步骤", "解决办法"],
}

# 标题编号正则：第1章 / 1.1 / 1.1.1 / 一、
TITLE_NUM_RE = re.compile(
    r"^(第[一二三四五六七八九十百\d]+[章节]|"
    r"\d+(?:\.\d+){0,3}[、.\s]|"
    r"[一二三四五六七八九十]+、)"
)

# 表格行特征：多个连续空格、|分隔、或者以短横线/等号开头
TABLE_LINE_RE = re.compile(r"(\|.{3,}\||\s{3,}\S+\s{3,}|^[-=]{3,}|^\s*\S+\s{2,}\S+\s{2,})")


@dataclass
class Chunk:
    id: str
    content: str
    chunk_type: str          # title / narrative / table / case_triplet / parent
    title_path: List[Tuple[int, str]]
    metadata: dict = field(default_factory=dict)
    parent_id: Optional[str] = None
    is_parent: bool = False
    related_ids: List[str] = field(default_factory=list)

    def to_dict(self):
        return {
            "id": self.id,
            "content": self.content,
            "chunk_type": self.chunk_type,
            "title_path": self.title_path,
            "metadata": self.metadata,
            "parent_id": self.parent_id,
            "is_parent": self.is_parent,
            "related_ids": self.related_ids,
        }


def _gen_id(content: str, prefix: str = "", extra: str = "") -> str:
    raw = (extra + content[:500]).encode("utf-8")
    h = hashlib.md5(raw).hexdigest()[:12]
    return f"{prefix}{h}"


def _title_level(title: str) -> int:
    """根据编号判断标题层级：第1章=1, 1.1=2, 1.1.1=3..."""
    m = TITLE_NUM_RE.match(title.strip())
    if not m:
        return 1
    t = m.group(1)
    if t.startswith("第"):
        return 1
    dots = t.count(".")
    return dots + 2 if dots > 0 else 2


def _detect_case_field(text: str) -> Optional[str]:
    """检测文本是否以故障案例字段开头"""
    for field_name, keywords in CASE_FIELDS.items():
        for kw in keywords:
            if text.strip().startswith(kw):
                return field_name
    return None


def _is_title_line(line: str) -> bool:
    """判断一行是否为标题"""
    stripped = line.strip()
    if not stripped or len(stripped) > 60:
        return False
    if TITLE_NUM_RE.match(stripped):
        return True
    # 短行且不以标点结尾，可能是标题
    if len(stripped) < 30 and not stripped.endswith(("。", "，", "；", "：", ":", ".", ",", ";")):
        # 排除纯数字/命令行
        if not re.match(r"^[\d\s\-\.]+$", stripped) and not stripped.startswith(("<", ">", "[")):
            return True
    return False


def _is_table_line(line: str) -> bool:
    """判断一行是否为表格内容"""
    if "|" in line and line.count("|") >= 2:
        return True
    if TABLE_LINE_RE.search(line):
        return True
    return False


def _pack_paragraphs(paragraphs: List[str], max_chars: int, overlap: int) -> List[str]:
    """将段落打包成不超过max_chars的块，带overlap"""
    chunks = []
    buf = ""
    for p in paragraphs:
        if not p.strip():
            continue
        if len(buf) + len(p) + 1 <= max_chars:
            buf = f"{buf}\n{p}" if buf else p
        else:
            if buf:
                chunks.append(buf.strip())
            if len(p) > max_chars:
                for i in range(0, len(p), max_chars - overlap):
                    chunks.append(p[i:i + max_chars])
                buf = ""
            else:
                buf = p
    if buf.strip():
        chunks.append(buf.strip())
    return chunks


class TelecomChunker:
    """通信设备手册语义分块器"""

    def chunk_document(self, file_path: str) -> List[Chunk]:
        """解析单个文档，返回Chunk列表（含父子块）"""
        lines = self._extract_lines(file_path)
        raw_chunks = self._build_raw_chunks(lines, file_path)
        all_chunks = self._split_oversized(raw_chunks)
        self._link_related(all_chunks)
        return all_chunks

    def _extract_lines(self, file_path: str) -> List[Tuple[str, str]]:
        """用pypdf提取文本，返回[(line, type), ...]，type为title/table/narrative"""
        reader = PdfReader(file_path)
        result = []
        for page in reader.pages:
            text = page.extract_text()
            if not text:
                continue
            for raw_line in text.split("\n"):
                line = raw_line.strip()
                if not line:
                    continue
                if _is_title_line(line):
                    result.append((line, "title"))
                elif _is_table_line(line):
                    result.append((line, "table"))
                else:
                    result.append((line, "narrative"))
        return result

    def _build_raw_chunks(self, lines: List[Tuple[str, str]], file_path: str) -> List[Chunk]:
        """从分类行构建原始块"""
        chunks = []
        title_stack = []          # [(level, title)]
        table_buf = []
        case_buf = {}
        narrative_buf = []
        source_name = Path(file_path).name

        def flush_narrative():
            nonlocal narrative_buf
            if narrative_buf:
                text = "\n".join(narrative_buf).strip()
                if text:
                    chunks.append(self._make_chunk(
                        content=text,
                        chunk_type="narrative",
                        title_path=list(title_stack),
                        source=source_name,
                    ))
                narrative_buf = []

        def flush_table():
            nonlocal table_buf
            if table_buf:
                text = "\n".join(table_buf).strip()
                if text and len(text) <= TABLE_MAX_CHARS:
                    chunks.append(self._make_chunk(
                        content=text,
                        chunk_type="table",
                        title_path=list(title_stack),
                        source=source_name,
                    ))
                table_buf = []

        def flush_case():
            nonlocal case_buf
            if case_buf:
                parts = []
                for key in ["symptom", "cause", "solution"]:
                    if key in case_buf:
                        label = {"symptom": "【故障现象】", "cause": "【根因分析】", "solution": "【处置方案】"}[key]
                        parts.append(f"{label}\n{case_buf[key]}")
                if parts:
                    chunks.append(self._make_chunk(
                        content="\n\n".join(parts),
                        chunk_type="case_triplet",
                        title_path=list(title_stack),
                        source=source_name,
                    ))
                case_buf = {}

        for text, line_type in lines:
            if line_type == "title":
                flush_narrative()
                flush_table()
                flush_case()
                level = _title_level(text)
                while title_stack and title_stack[-1][0] >= level:
                    title_stack.pop()
                title_stack.append((level, text))

            elif line_type == "table":
                flush_narrative()
                flush_case()
                table_buf.append(text)

            else:  # narrative
                flush_table()
                case_field = _detect_case_field(text)
                if case_field:
                    flush_narrative()
                    if case_field in case_buf:
                        flush_case()
                    case_buf[case_field] = text
                elif case_buf:
                    last_key = list(case_buf.keys())[-1]
                    case_buf[last_key] += "\n" + text
                else:
                    narrative_buf.append(text)

        flush_narrative()
        flush_table()
        flush_case()
        return chunks

    def _split_oversized(self, chunks: List[Chunk]) -> List[Chunk]:
        """对超过MAX_CHUNK_CHARS的块做父子切分"""
        result = []
        for chunk in chunks:
            if len(chunk.content) <= MAX_CHUNK_CHARS:
                result.append(chunk)
                continue
            parent_id = chunk.id
            chunk.is_parent = True
            chunk.chunk_type = "parent"
            chunk.parent_id = parent_id
            result.append(chunk)
            paragraphs = chunk.content.split("\n")
            sub_texts = _pack_paragraphs(paragraphs, MAX_CHUNK_CHARS, CHUNK_OVERLAP)
            for i, sub in enumerate(sub_texts):
                child_id = f"{parent_id}_c{i}"
                child_meta = dict(chunk.metadata)
                child_meta["parent_id"] = parent_id
                child_meta["is_child"] = True
                child_meta["child_index"] = i
                result.append(Chunk(
                    id=child_id,
                    content=sub,
                    chunk_type="narrative",
                    title_path=list(chunk.title_path),
                    metadata=child_meta,
                    parent_id=parent_id,
                ))
        return result

    def _link_related(self, chunks: List[Chunk]):
        """同一title_path下的非父块互相关联"""
        groups = {}
        for c in chunks:
            if c.is_parent:
                continue
            key = " > ".join(t[1] for t in c.title_path)
            groups.setdefault(key, []).append(c)
        for group in groups.values():
            ids = [c.id for c in group]
            for c in group:
                c.related_ids = [i for i in ids if i != c.id]

    def _make_chunk(self, content: str, chunk_type: str,
                    title_path: List[Tuple[int, str]], source: str) -> Chunk:
        extra = source + "|" + " > ".join(t[1] for t in title_path) + "|"
        chunk_id = _gen_id(content, f"{chunk_type}_", extra)

        # 优先从文件名提取设备型号（最可靠），再从标题路径用严格正则提取
        product_model = "unknown"
        # 1) 从文件名提取
        fname_match = re.search(STRICT_MODEL_RE, source, re.IGNORECASE)
        if fname_match:
            product_model = normalize_model(fname_match.group(0))
        elif "ZXR10" in source.upper() and "中兴" in source:
            product_model = "ZXR10"  # ZXR10通用手册
        elif "QUIDWAY" in source.upper() and "华为" in source:
            product_model = "QUIDWAY"  # Quidway通用手册
        else:
            # 2) 从标题路径提取（严格ASCII正则，不匹配中文）
            for _, title in reversed(title_path):
                m = re.search(STRICT_MODEL_RE, title, re.IGNORECASE)
                if m:
                    product_model = normalize_model(m.group(0))
                    break

        metadata = {
            "source": source,
            "product_model": product_model,
            "title_path": " > ".join(t[1] for t in title_path),
            "chunk_type": chunk_type,
        }
        return Chunk(
            id=chunk_id,
            content=content,
            chunk_type=chunk_type,
            title_path=list(title_path),
            metadata=metadata,
        )

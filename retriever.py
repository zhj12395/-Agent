"""
混合检索器
- BM25 + 语义双路检索，RRF融合
- 正则实体识别（设备型号/告警码）触发元数据过滤+动态权重
- 串行执行（数据量小不需要并行）
- 子块命中映射到父块，related_ids做context expansion
"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import re
import pickle
from typing import List, Optional

import chromadb
from chromadb.utils import embedding_functions

from config import (
    CHROMA_DIR, BM25_PATH, EMBED_MODEL, EMBED_DEVICE,
    TOP_K, RETRIEVE_CANDIDATES, RRF_K,
    W_BM25_DEFAULT, W_SEM_DEFAULT, W_BM25_ENTITY, W_SEM_ENTITY,
    STRICT_MODEL_RE, normalize_model,
)
from chunker import Chunk, tokenize


# 设备型号正则（与chunker一致，严格ASCII）
MODEL_RE = re.compile(STRICT_MODEL_RE, re.IGNORECASE)
# 告警码正则：ERR_0x1A2B, ALM-0x0001, ALARM_0x3F
ALARM_RE = re.compile(r"(?:ERR|ALM|ALARM)[-_]?0x[0-9A-Fa-f]+", re.IGNORECASE)


class HybridRetriever:
    def __init__(self):
        self._load()

    def _load(self):
        """加载Chroma和BM25索引"""
        # Chroma
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBED_MODEL,
            device=EMBED_DEVICE,
        )
        self.collection = self.client.get_collection(
            name="manuals",
            embedding_function=self.embedding_fn,
        )
        # BM25
        with open(BM25_PATH, "rb") as f:
            payload = pickle.load(f)
        self.bm25 = payload["bm25"]
        self.indexable: List[Chunk] = payload["indexable"]
        self.chunk_map: dict = payload["chunk_map"]
        self.parent_map: dict = payload["parent_map"]
        print(f"检索器加载完成: {len(self.indexable)} 个索引块, {len(self.parent_map)} 个父块")

        # 构建 product_model → BM25索引列表 的映射（用于BM25元数据过滤）
        self.model_indices: dict = {}
        for idx, chunk in enumerate(self.indexable):
            pm = normalize_model(chunk.metadata.get("product_model", "unknown"))
            self.model_indices.setdefault(pm, []).append(idx)

    def _filter_bm25_by_model(self, ranked, models):
        """BM25结果按设备型号过滤；如果过滤后为空则放宽返回原结果"""
        allowed = set()
        for m in models:
            allowed.update(self.model_indices.get(m, []))
        if not allowed:
            return ranked  # 型号不在索引中，不过滤
        filtered = [(idx, score) for idx, score in ranked if idx in allowed]
        return filtered if filtered else ranked

    def _extract_entities(self, query: str) -> dict:
        """正则提取设备型号和告警码，统一规范化"""
        models = [normalize_model(m) for m in MODEL_RE.findall(query)]
        alarms = ALARM_RE.findall(query)
        return {"models": models, "alarms": alarms}

    def retrieve(self, query: str, top_k: int = TOP_K) -> List[Chunk]:
        """混合检索入口"""
        entities = self._extract_entities(query)
        has_entity = bool(entities["models"] or entities["alarms"])

        # 动态权重
        w_bm25 = W_BM25_ENTITY if has_entity else W_BM25_DEFAULT
        w_sem = W_SEM_ENTITY if has_entity else W_SEM_DEFAULT

        # 元数据过滤（命中设备型号时）
        # 特定型号查询同时包含通用块（ZXR10通用手册/完全通用手册）
        where_filter = None
        filter_models = list(entities["models"])
        if entities["models"]:
            # 加入品牌通用块和完全通用块
            for m in entities["models"]:
                if m.startswith("ZXR10"):
                    filter_models.extend(["ZXR10", "unknown"])
                elif m.startswith("QUIDWAY") or m.startswith("S"):
                    filter_models.extend(["QUIDWAY", "unknown"])
                else:
                    filter_models.append("unknown")
            filter_models = list(set(filter_models))
            where_filter = {"product_model": {"$in": filter_models}}
            # 如果精确过滤没结果，放宽
            if self.collection.count() > 0:
                check = self.collection.get(where=where_filter, limit=1)
                if not check["ids"]:
                    where_filter = None

        # === 路1：BM25检索（串行） ===
        tokenized_query = tokenize(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_ranked = sorted(
            enumerate(bm25_scores), key=lambda x: x[1], reverse=True
        )[:RETRIEVE_CANDIDATES * 3]  # 多取一些，过滤后再截断
        # BM25也按设备型号过滤（含通用块）
        if entities["models"]:
            bm25_ranked = self._filter_bm25_by_model(bm25_ranked, filter_models)
        bm25_ranked = bm25_ranked[:RETRIEVE_CANDIDATES]

        # === 路2：语义检索（串行） ===
        sem_results = self.collection.query(
            query_texts=[query],
            n_results=RETRIEVE_CANDIDATES,
            where=where_filter,
        )
        sem_ids = sem_results["ids"][0] if sem_results["ids"] else []

        # === RRF融合 ===
        rrf_scores = {}
        # BM25排名
        for rank, (idx, score) in enumerate(bm25_ranked):
            if score <= 0:
                continue
            cid = self.indexable[idx].id
            rrf_scores[cid] = rrf_scores.get(cid, 0) + w_bm25 / (RRF_K + rank + 1)
        # 语义排名
        for rank, cid in enumerate(sem_ids):
            rrf_scores[cid] = rrf_scores.get(cid, 0) + w_sem / (RRF_K + rank + 1)

        # 排序
        ranked_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

        # === Context Expansion + 父子映射 ===
        result_chunks = []
        seen_ids = set()
        for cid in ranked_ids:
            chunk = self.chunk_map.get(cid)
            if not chunk or cid in seen_ids:
                continue
            # 子块命中 → 映射到父块
            if chunk.parent_id and chunk.parent_id in self.parent_map:
                parent = self.parent_map[chunk.parent_id]
                if parent.id not in seen_ids:
                    result_chunks.append(parent)
                    seen_ids.add(parent.id)
            else:
                result_chunks.append(chunk)
                seen_ids.add(cid)
            # related_ids扩展
            for rid in chunk.related_ids[:2]:
                if rid not in seen_ids and rid in self.chunk_map:
                    result_chunks.append(self.chunk_map[rid])
                    seen_ids.add(rid)
            if len(result_chunks) >= top_k + 2:
                break

        return result_chunks[:top_k]

    def format_context(self, chunks: List[Chunk]) -> str:
        """将检索结果格式化为LLM上下文"""
        parts = []
        for i, c in enumerate(chunks, 1):
            source = c.metadata.get("source", "unknown")
            title = c.metadata.get("title_path", "")
            parts.append(f"[参考{i}] 来源: {source} | 路径: {title}\n{c.content}")
        return "\n\n---\n\n".join(parts)

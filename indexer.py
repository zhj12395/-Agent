"""
知识库索引构建
- 解析data/manuals/下所有PDF
- 父子块分离：子块入Chroma（embedding检索），父块存pkl（命中后给LLM）
- BM25索引（jieba分词）
- 持久化到data/chroma/和data/bm25_index.pkl
"""
import os
import pickle
from pathlib import Path
from typing import List

import jieba
from rank_bm25 import BM25Okapi
import chromadb
from chromadb.utils import embedding_functions

from config import (
    MANUAL_DIR, CHROMA_DIR, BM25_PATH,
    EMBED_MODEL, EMBED_DEVICE,
)
from chunker import TelecomChunker, Chunk


def tokenize(text: str) -> List[str]:
    """jieba分词，用于BM25"""
    return [w for w in jieba.lcut(text) if w.strip()]


class IndexBuilder:
    def __init__(self):
        self.chunker = TelecomChunker()
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBED_MODEL,
            device=EMBED_DEVICE,
        )

    def build(self, rebuild: bool = True):
        """构建全量索引"""
        # 1. 解析所有文档
        all_chunks = []
        pdf_files = sorted(Path(MANUAL_DIR).glob("*.pdf"))
        if not pdf_files:
            raise FileNotFoundError(f"未在 {MANUAL_DIR} 找到PDF文件")

        print(f"找到 {len(pdf_files)} 个PDF文件，开始解析...")
        for i, pdf_path in enumerate(pdf_files, 1):
            print(f"  [{i}/{len(pdf_files)}] {pdf_path.name}")
            try:
                chunks = self.chunker.chunk_document(str(pdf_path))
                all_chunks.extend(chunks)
                print(f"    -> {len(chunks)} 个块")
            except Exception as e:
                print(f"    -> 解析失败: {e}")

        print(f"\n共生成 {len(all_chunks)} 个块")

        # 2. 分离父块和可索引块
        parent_map = {}       # parent_id -> Chunk
        indexable = []        # 子块 + 独立块
        for c in all_chunks:
            if c.is_parent:
                parent_map[c.id] = c
            else:
                indexable.append(c)

        print(f"父块: {len(parent_map)}, 可索引块: {len(indexable)}")

        # 3. 构建Chroma向量库
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        if rebuild:
            try:
                client.delete_collection("manuals")
            except Exception:
                pass
        collection = client.create_collection(
            name="manuals",
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

        # 去重：按ID和内容双重去重
        seen_ids = set()
        seen_content = set()
        unique_indexable = []
        for c in indexable:
            if c.id in seen_ids:
                continue
            key = c.content.strip()
            if key in seen_content:
                continue
            seen_ids.add(c.id)
            seen_content.add(key)
            unique_indexable.append(c)
        indexable = unique_indexable
        print(f"去重后可索引块: {len(indexable)}")

        # 批量加入Chroma
        BATCH = 100
        for i in range(0, len(indexable), BATCH):
            batch = indexable[i:i + BATCH]
            collection.add(
                ids=[c.id for c in batch],
                documents=[c.content for c in batch],
                metadatas=[c.metadata for c in batch],
            )
        print(f"Chroma向量库已构建: {len(indexable)} 条")

        # 4. 构建BM25索引
        corpus = [tokenize(c.content) for c in indexable]
        bm25 = BM25Okapi(corpus)
        print("BM25索引已构建")

        # 5. 持久化BM25和块映射
        chunk_map = {c.id: c for c in indexable}
        payload = {
            "bm25": bm25,
            "indexable": indexable,
            "chunk_map": chunk_map,
            "parent_map": parent_map,
        }
        with open(BM25_PATH, "wb") as f:
            pickle.dump(payload, f)
        print(f"BM25索引已保存到 {BM25_PATH}")

        # 统计
        total_chars = sum(len(c.content) for c in all_chunks)
        print(f"\n=== 索引构建完成 ===")
        print(f"文档数: {len(pdf_files)}")
        print(f"总块数: {len(all_chunks)} (父块{len(parent_map)} + 索引块{len(indexable)})")
        print(f"总字符数: {total_chars} (~{total_chars // 10000}万字)")


if __name__ == "__main__":
    builder = IndexBuilder()
    builder.build(rebuild=True)

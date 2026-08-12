#!/bin/bash
# ============================================================
# AutoDL RTX 5090 32GB 一键部署脚本
# 使用方法: bash setup.sh
# ============================================================
set -e

PROJECT_DIR="/root/autodl-tmp/troubleshoot_agent"
MODEL_DIR="/root/autodl-tmp/models"

echo "===== [1/6] 安装系统依赖 ====="
apt-get update -y
apt-get install -y poppler-utils fonts-wqy-zenhei libgl1-mesa-glx libglib2.0-0

echo "===== [2/6] 安装Python依赖 ====="
pip install --upgrade pip
pip install -r requirements.txt
pip install vllm  # AutoDL Linux环境

echo "===== [3/6] 下载模型（modelscope） ====="
mkdir -p $MODEL_DIR
pip install modelscope

# Qwen2.5-14B-Instruct (约28GB)
if [ ! -d "$MODEL_DIR/Qwen2.5-14B-Instruct" ]; then
    echo "下载 Qwen2.5-14B-Instruct ..."
    modelscope download --model Qwen/Qwen2.5-14B-Instruct --local_dir $MODEL_DIR/Qwen2.5-14B-Instruct
else
    echo "Qwen2.5-14B-Instruct 已存在，跳过"
fi

# BGE-Large-ZH (约1.3GB)
if [ ! -d "$MODEL_DIR/bge-large-zh-v1.5" ]; then
    echo "下载 bge-large-zh-v1.5 ..."
    modelscope download --model BAAI/bge-large-zh-v1.5 --local_dir $MODEL_DIR/bge-large-zh-v1.5
else
    echo "bge-large-zh-v1.5 已存在，跳过"
fi

echo "===== [4/6] 启动vLLM服务（后台） ====="
# 检查是否已启动
if ! curl -s http://localhost:8000/health > /dev/null 2>&1; then
    nohup vllm serve $MODEL_DIR/Qwen2.5-14B-Instruct \
        --served-model-name Qwen2.5-14B \
        --dtype bfloat16 \
        --max-model-len 8192 \
        --gpu-memory-utilization 0.90 \
        --port 8000 \
        > /root/autodl-tmp/vllm.log 2>&1 &
    echo "vLLM启动中，等待模型加载..."
    # 等待vLLM就绪
    for i in $(seq 1 120); do
        if curl -s http://localhost:8000/health > /dev/null 2>&1; then
            echo "vLLM就绪！"
            break
        fi
        sleep 5
        echo "  等待中... ${i}x5s"
    done
else
    echo "vLLM已在运行"
fi

echo "===== [5/6] 构建知识库索引 ====="
cd $PROJECT_DIR
# 修改config.py中的模型路径为本地路径
export EMBED_MODEL="$MODEL_DIR/bge-large-zh-v1.5"
export LLM_MODEL="Qwen2.5-14B"
export LLM_BASE="http://localhost:8000/v1"
python indexer.py

echo "===== [6/6] 启动后端和前端 ====="
# FastAPI后端
nohup python api.py > /root/autodl-tmp/api.log 2>&1 &
echo "FastAPI启动在 :8001"

# Streamlit前端
nohup streamlit run app.py \
    --server.port 8501 \
    --server.address 0.0.0.0 \
    > /root/autodl-tmp/streamlit.log 2>&1 &
echo "Streamlit启动在 :8501"

echo ""
echo "===== 部署完成 ====="
echo "vLLM API:  http://localhost:8000"
echo "FastAPI:   http://localhost:8001"
echo "Streamlit: http://localhost:8501"
echo ""
echo "AutoDL自定义服务中暴露8501端口即可访问"
echo "查看日志: tail -f /root/autodl-tmp/vllm.log"

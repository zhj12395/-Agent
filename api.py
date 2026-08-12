"""
FastAPI后端
- POST /chat: 与排障Agent对话
- POST /reset: 重置对话历史
- GET /health: 健康检查
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from agent import ask, reset_agent
from config import API_HOST, API_PORT

app = FastAPI(title="通信设备排障Agent", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    status: str = "ok"


@app.get("/health")
def health():
    return {"status": "healthy", "service": "troubleshoot-agent"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        answer = ask(req.message)
        return ChatResponse(answer=answer)
    except Exception as e:
        return ChatResponse(answer=f"处理出错: {e}", status="error")


@app.post("/reset")
def reset():
    """重置Agent对话历史"""
    reset_agent()
    return {"status": "ok", "message": "对话历史已清空"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=API_HOST, port=API_PORT)

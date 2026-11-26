"""FastAPI app for the local chat workspace."""

import json
import logging
import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .dialogue import MAX_MESSAGE_CHARS, LocalModel, State
from .storage import ConversationChanged, Store, context

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = Path(__file__).with_name("frontend")
EVAL_REPORT = ROOT / "reports" / "agent_multiturn_v1" / "latest.json"
logger = logging.getLogger(__name__)


class NewSession(BaseModel):
    variant: Literal["dpo", "sft"] = "dpo"


class UserMessage(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


def create_app(db_path=None, model=None):
    app = FastAPI(title="电商客服工作台")
    store = Store(db_path or os.environ.get("SUPPORT_AGENT_DB") or ROOT / ".cache" / "support_agent.sqlite3")
    model = model if model is not None else LocalModel()

    def find_session(session_id):
        session = store.get(session_id)
        if session is None:
            raise HTTPException(404, "会话不存在")
        return session

    @app.get("/")
    def index():
        return FileResponse(FRONTEND / "index.html")

    @app.get("/api/sessions")
    def list_sessions():
        return store.list()

    @app.post("/api/sessions", status_code=201)
    def new_session(body: NewSession):
        return store.create(body.variant)

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: str):
        return find_session(session_id)

    @app.post("/api/sessions/{session_id}/messages")
    def send_message(session_id: str, body: UserMessage):
        message = body.message.strip()
        if not message:
            raise HTTPException(422, "请输入问题")
        session = find_session(session_id)
        turns = session["turns"]
        previous = State(**turns[-1]["state"]) if turns else State()
        try:
            result = model.reply(session["variant"], context(turns), previous, message)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except Exception as error:
            logger.exception("Local inference failed")
            raise HTTPException(503, "本地模型推理失败，请检查服务日志后重试。") from error
        try:
            store.append(session, message, result)
        except ConversationChanged as error:
            raise HTTPException(409, "会话已在其他页面更新，请刷新后重试。") from error
        return find_session(session_id)

    @app.get("/api/evaluation")
    def evaluation():
        try:
            return json.loads(EVAL_REPORT.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    app.mount("/assets", StaticFiles(directory=FRONTEND), name="assets")
    return app

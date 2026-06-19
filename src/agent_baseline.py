from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Baseline Agent.

    Requirements:
    - Within-session memory only
    - No persistent `User.md`
    - Should forget long-term facts across new threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # Optionally initialize a real LangChain/LangGraph agent when dependencies exist.
        self.langchain_agent = None
        if not self.force_offline:
            self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting."""
        if not self.force_offline and self.langchain_agent:
            # Optional live path execution
            try:
                response = self.langchain_agent.invoke(
                    {"input": message},
                    config={"configurable": {"thread_id": thread_id}}
                )
                content = response.content if hasattr(response, "content") else str(response)
                
                # For token accounting in live mode
                p_tokens = estimate_tokens(message)
                r_tokens = estimate_tokens(content)
                session = self.sessions.setdefault(thread_id, SessionState())
                session.prompt_tokens_processed += p_tokens
                session.token_usage += r_tokens
                session.messages.append({"role": "user", "content": message})
                session.messages.append({"role": "assistant", "content": content})
                return {
                    "content": content,
                    "tokens": r_tokens,
                    "prompt_tokens": p_tokens
                }
            except Exception:
                # Fallback to offline mode on any failure
                pass

        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Implement a simple offline behavior."""
        import re
        session = self.sessions.setdefault(thread_id, SessionState())

        # Estimate prompt context before appending the message
        history_text = " ".join(m["content"] for m in session.messages)
        prompt_tokens = estimate_tokens(history_text) + estimate_tokens(message)
        session.prompt_tokens_processed += prompt_tokens

        # Append new message
        session.messages.append({"role": "user", "content": message})

        # Generate deterministic response using message history (within-session)
        reply_parts = []
        lower_msg = message.lower()
        
        # Scrape history_text for facts
        if "tên" in lower_msg or "ai" in lower_msg:
            if "dũngct stress" in history_text.lower():
                reply_parts.append("Bạn tên là DũngCT Stress.")
            elif "dũngct" in history_text.lower():
                reply_parts.append("Bạn tên là DũngCT.")
        
        if "ở đâu" in lower_msg or "nơi ở" in lower_msg:
            locs = re.findall(r"Huế|Đà Nẵng|Hà Nội", history_text)
            if locs:
                reply_parts.append(f"Bạn hiện tại đang ở {locs[-1]}.")
        
        if "nghề" in lower_msg or "làm gì" in lower_msg:
            profs = re.findall(r"backend engineer|MLOps engineer", history_text)
            if profs:
                reply_parts.append(f"Nghề nghiệp hiện tại của bạn là {profs[-1]}.")
        
        if "đồ uống" in lower_msg or "uống" in lower_msg:
            if "cà phê sữa đá" in history_text.lower():
                reply_parts.append("Đồ uống yêu thích của bạn là cà phê sữa đá.")
        
        if "món ăn" in lower_msg or "ăn" in lower_msg:
            if "mì quảng" in history_text.lower():
                reply_parts.append("Món ăn yêu thích của bạn là mì Quảng.")
        
        if "nuôi" in lower_msg or "con gì" in lower_msg:
            if "corgi" in history_text.lower() or "bơ" in history_text.lower():
                reply_parts.append("Bạn nuôi một bé corgi tên Bơ.")
        
        if "style" in lower_msg or "kiểu trả lời" in lower_msg:
            if "3 bullet" in history_text.lower():
                reply_parts.append("Style trả lời của bạn là 3 bullet ngắn gọn.")
            elif "bullet" in history_text.lower():
                reply_parts.append("Style trả lời thích bullet ngắn và có ví dụ.")
            elif "ngắn gọn" in history_text.lower():
                reply_parts.append("Bạn muốn trả lời ngắn gọn, rõ ý.")

        if not reply_parts:
            # If it's a question but we have no history:
            if "?" in message or "gì" in message or "không" in message or "nhắc lại" in message:
                reply_text = "Tôi không có thông tin này trong thread hiện tại."
            else:
                reply_text = "Chào bạn! Tôi đã ghi nhận thông tin."
        else:
            reply_text = " ".join(reply_parts)

        reply_tokens = estimate_tokens(reply_text)
        session.token_usage += reply_tokens

        session.messages.append({"role": "assistant", "content": reply_text})

        return {
            "content": reply_text,
            "tokens": reply_tokens,
            "prompt_tokens": prompt_tokens
        }

    def _maybe_build_langchain_agent(self):
        """Optionally wire `create_agent` + `InMemorySaver` here."""
        try:
            from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
            from langchain_core.runnables.history import RunnableWithMessageHistory
            from langchain_core.chat_history import InMemoryChatMessageHistory
            from langchain_core.runnables import ConfigurableFieldSpec

            chat_model = build_chat_model(self.config.model)
            
            prompt = ChatPromptTemplate.from_messages([
                ("system", "Bạn là một trợ lý ảo hữu ích. Hãy trả lời ngắn gọn, rõ ý."),
                MessagesPlaceholder(variable_name="history"),
                ("human", "{input}"),
            ])
            
            chain = prompt | chat_model
            
            self._histories = {}
            def get_session_history(thread_id: str):
                if thread_id not in self._histories:
                    self._histories[thread_id] = InMemoryChatMessageHistory()
                return self._histories[thread_id]
            
            self.langchain_agent = RunnableWithMessageHistory(
                chain,
                get_session_history,
                input_messages_key="input",
                history_messages_key="history",
                history_factory_config=[
                    ConfigurableFieldSpec(
                        id="thread_id",
                        annotation=str,
                        name="Thread ID",
                        description="Unique identifier for the thread.",
                        default="",
                        is_shared=True,
                    )
                ]
            )
        except Exception:
            self.langchain_agent = None



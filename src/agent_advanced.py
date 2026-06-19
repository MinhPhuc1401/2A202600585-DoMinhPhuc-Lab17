from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Advanced Agent.

    Required memory layers:
    1. within-session memory
    2. persistent `User.md`
    3. compact memory for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}

        # Optionally initialize a real LangChain/LangGraph agent.
        self.langchain_agent = None
        if not self.force_offline:
            self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and live mode."""
        if not self.force_offline and self.langchain_agent:
            try:
                # Live mode execution
                # Retrieve profile text and inject into input
                profile_text = self.profile_store.read_text(user_id)
                # In live mode we can also update profile using an LLM tool/chain
                # For simplicity, let's keep the live mode using langchain_agent if setup
                response = self.langchain_agent.invoke(
                    {"input": f"User Profile:\n{profile_text}\n\nUser Input: {message}"},
                    config={"configurable": {"thread_id": thread_id}}
                )
                content = response.get("output", str(response))
                
                # Update profile store with any updates (fallback to extract_profile_updates offline helper)
                updates = extract_profile_updates(message)
                if updates:
                    profile = self.profile_store.read_profile(user_id)
                    profile.update(updates)
                    self.profile_store.write_profile(user_id, profile)

                p_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
                r_tokens = estimate_tokens(content)
                self.compact_memory.append(thread_id, "user", message)
                self.compact_memory.append(thread_id, "assistant", content)
                self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + r_tokens
                self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + p_tokens

                return {
                    "content": content,
                    "tokens": r_tokens,
                    "prompt_tokens": p_tokens
                }
            except Exception:
                pass

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Implement the deterministic advanced path."""
        # 1. Extract stable profile facts from message.
        updates = extract_profile_updates(message)
        
        # 2. Persist those facts into User.md.
        profile = self.profile_store.read_profile(user_id)
        profile.update(updates)
        self.profile_store.write_profile(user_id, profile)

        # 3. Append the message into compact memory.
        self.compact_memory.append(thread_id, "user", message)

        # 4. Estimate prompt-context load from User.md + summary + recent messages.
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        # 5. Generate response using profile and session history.
        reply_text = self._offline_response(user_id, thread_id, message)

        # 6. Append the assistant reply.
        self.compact_memory.append(thread_id, "assistant", reply_text)

        # 7. Update token counters.
        reply_tokens = estimate_tokens(reply_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + reply_tokens

        return {
            "content": reply_text,
            "tokens": reply_tokens,
            "prompt_tokens": prompt_tokens
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate the context carried into one turn."""
        user_md_text = self.profile_store.read_text(user_id)
        user_md_tokens = estimate_tokens(user_md_text)

        context = self.compact_memory.context(thread_id)
        summary_text = context.get("summary", "")
        summary_tokens = estimate_tokens(summary_text)

        messages = context.get("messages", [])
        messages_tokens = sum(estimate_tokens(msg.get("content", "")) for msg in messages)

        return user_md_tokens + summary_tokens + messages_tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Return a deterministic answer using persisted memory."""
        import re
        profile = self.profile_store.read_profile(user_id)
        reply_parts = []
        lower_msg = message.lower()

        if "tên" in lower_msg or "ai" in lower_msg:
            if "name" in profile:
                reply_parts.append(f"Bạn tên là {profile['name']}.")

        if "ở đâu" in lower_msg or "nơi ở" in lower_msg:
            if "location" in profile:
                reply_parts.append(f"Nơi ở hiện tại của bạn là {profile['location']}.")

        if "nghề" in lower_msg or "làm gì" in lower_msg or "manager" in lower_msg:
            if "profession" in profile:
                reply_parts.append(f"Nghề nghiệp hiện tại của bạn là {profile['profession']}.")

        if "đồ uống" in lower_msg or "uống" in lower_msg:
            if "drink" in profile:
                reply_parts.append(f"Đồ uống yêu thích của bạn là {profile['drink']}.")

        if "món ăn" in lower_msg or "ăn" in lower_msg:
            if "food" in profile:
                reply_parts.append(f"Món ăn yêu thích của bạn là {profile['food']}.")

        if "nuôi" in lower_msg or "con gì" in lower_msg:
            if "pet" in profile:
                reply_parts.append(f"Bạn nuôi một {profile['pet']}.")

        if "style" in lower_msg or "kiểu trả lời" in lower_msg:
            if "style" in profile:
                reply_parts.append(f"Style trả lời bạn thích là {profile['style']}.")

        if not reply_parts:
            if "?" in message or "gì" in message or "không" in message or "nhắc lại" in message:
                summary_text = self.compact_memory.context(thread_id).get("summary", "")
                if summary_text:
                    reply_text = f"Tóm tắt lịch sử hội thoại: {summary_text}"
                else:
                    reply_text = "Tôi không tìm thấy thông tin này trong bộ nhớ."
            else:
                reply_text = "Chào bạn! Tôi đã ghi nhận thông tin."
        else:
            style = profile.get("style", "").lower()
            if "3 bullet" in style or "bullet" in style:
                reply_text = "\n".join(f"- {part}" for part in reply_parts)
            else:
                reply_text = " ".join(reply_parts)

        return reply_text

    def _maybe_build_langchain_agent(self):
        """Wire a live agent with tools and compact middleware."""
        try:
            from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
            from langchain_core.tools import tool
            from langchain.agents import AgentExecutor, create_tool_calling_agent

            chat_model = build_chat_model(self.config.model)

            @tool
            def read_profile_tool(uid: str) -> str:
                """Đọc thông tin hồ sơ User.md của người dùng."""
                return self.profile_store.read_text(uid)

            @tool
            def update_profile_tool(uid: str, fact_key: str, fact_value: str) -> str:
                """Ghi nhận hoặc cập nhật một thông tin mới vào User.md."""
                profile = self.profile_store.read_profile(uid)
                profile[fact_key] = fact_value
                self.profile_store.write_profile(uid, profile)
                return f"Đã lưu: {fact_key} = {fact_value}."

            tools = [read_profile_tool, update_profile_tool]

            prompt = ChatPromptTemplate.from_messages([
                ("system", "Bạn là một trợ lý ảo thông minh có bộ nhớ dài hạn lưu trữ trong User.md. "
                           "Khi người dùng giới thiệu thông tin mới về tên, nghề nghiệp, nơi ở, sở thích... "
                           "hãy dùng update_profile_tool để lưu vào profile ngay lập tức. "
                           "Khi người dùng hỏi lại thông tin chéo phiên (ví dụ: tên mình là gì, mình sống ở đâu...), "
                           "hãy dùng read_profile_tool để lấy thông tin mới nhất và trả lời chính xác. "
                           "ID người dùng hiện tại là: {user_id}"),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ])

            agent = create_tool_calling_agent(chat_model, tools, prompt)
            self.langchain_agent = AgentExecutor(agent=agent, tools=tools, verbose=False)
        except Exception:
            self.langchain_agent = None



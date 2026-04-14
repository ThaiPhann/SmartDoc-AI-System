import streamlit as st
from citation_tracker import CitationTracker


class ChatHistoryManager:
    def __init__(self):
        if "messages" not in st.session_state:
            st.session_state.messages = []

    def add_message(self, role: str, content: str, citations=None):
        """Q2: Lưu message + citations vào session_state."""
        st.session_state.messages.append(
            {"role": role, "content": content, "citations": citations}
        )

    def display_sidebar(self):
        """Q2: Hiển thị lịch sử các câu hỏi trong sidebar."""
        st.divider()
        st.subheader("📜 Lịch sử hỏi đáp")

        user_msgs = [m for m in st.session_state.messages if m["role"] == "user"]
        if not user_msgs:
            st.caption("Chưa có câu hỏi nào.")
            return

        for i, msg in enumerate(user_msgs, start=1):
            question = msg["content"]
            label = question if len(question) <= 55 else question[:52] + "..."
            st.info(f"❓ Câu {i}: {label}")

    def display_chat_interface(self):
        """Render lại toàn bộ lịch sử hội thoại kèm citations."""
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                # Q5: Hiển thị lại citation nếu có (không bị mất sau rerun)
                if msg.get("citations"):
                    CitationTracker.display_with_highlight(msg["citations"])
import streamlit as st
import re


class CitationTracker:
    @staticmethod
    def extract_sources(docs) -> list[dict]:
        """Q5: Trích xuất page number, source, context từ retrieved docs."""
        citations = []
        seen_content: set[str] = set()

        for doc in docs:
            content = doc.page_content.strip()
            if not content or content in seen_content:
                continue
            seen_content.add(content)

            page = doc.metadata.get("page", 0) + 1        # PyPDFLoader dùng 0-index
            source = doc.metadata.get("source", "Unknown")
            upload_date = doc.metadata.get("upload_date", "N/A")

            citations.append(
                {
                    "page": page,
                    "file": source.split("/")[-1].split("\\")[-1],
                    "upload_date": upload_date,
                    "context": content,
                }
            )
        return citations

    # ------------------------------------------------------------------
    # Internal: clean text bị PDF extract sai (mỗi ký tự 1 dòng)
    # ------------------------------------------------------------------
    @staticmethod
    def _clean_text(text: str) -> str:
        """
        Fix lỗi PDF extract ra từng ký tự mỗi dòng.

        Logic:
        - Nếu 1 dòng chỉ có <= 2 ký tự (single char hoặc 2 char) → đây là
          ký tự bị tách ra, join lại thành từ liên tục.
        - Nếu dòng dài hơn → là câu bình thường, giữ nguyên (thêm space).
        - Nhiều khoảng trắng liên tiếp → thu gọn thành 1 space.
        """
        lines = text.splitlines()
        result = []
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if not line:
                # Dòng trống → giữ làm paragraph break
                if result and result[-1] != "\n":
                    result.append("\n")
                i += 1
                continue

            if len(line) <= 2:
                # Thu thập các dòng ngắn liên tiếp → ghép lại thành từ
                word_chars = [line]
                while i + 1 < len(lines) and len(lines[i + 1].strip()) <= 2 and lines[i + 1].strip():
                    i += 1
                    word_chars.append(lines[i].strip())
                result.append("".join(word_chars) + " ")
            else:
                result.append(line + " ")
            i += 1

        cleaned = "".join(result)
        # Thu gọn nhiều space liên tiếp
        cleaned = re.sub(r" {2,}", " ", cleaned)
        # Thu gọn nhiều newline liên tiếp
        cleaned = re.sub(r"\n{2,}", "\n\n", cleaned)
        return cleaned.strip()

    # ------------------------------------------------------------------
    # Internal: escape HTML, giữ nguyên text (không highlight từng từ)
    # ------------------------------------------------------------------
    @staticmethod
    def _escape_html(text: str) -> str:
        return (
            text.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
        )

    # ------------------------------------------------------------------
    # Public: render citations — highlight TOÀN BỘ đoạn context
    # ------------------------------------------------------------------
    @staticmethod
    def display_with_highlight(citations: list[dict], query: str = ""):
        """
        Q5: Hiển thị nguồn trích dẫn.
        - Expander để click xem context gốc (collapsed mặc định)
        - Toàn bộ đoạn context được highlight màu vàng nhạt
          → thể hiện "đây là đoạn văn được dùng để trả lời"
        - Clean PDF extract lỗi (ký tự xuống hàng từng chữ)
        """
        if not citations:
            return

        st.markdown("---")
        st.markdown("**📎 Nguồn trích dẫn & Context gốc:**")

        for i, cite in enumerate(citations, start=1):
            header = f"📄 Nguồn {i}: **{cite['file']}** — Trang {cite['page']}"
            with st.expander(header, expanded=False):
                st.caption(
                    f"📁 File: `{cite['file']}`  |  "
                    f"📅 Upload: {cite['upload_date']}  |  "
                    f"📃 Trang: {cite['page']}"
                )
                st.markdown("**Đoạn văn được sử dụng để trả lời** *(được highlight)*:")

                # 1. Clean text (fix PDF ký tự xuống hàng)
                cleaned = CitationTracker._clean_text(cite["context"])
                # 2. Escape HTML
                safe_text = CitationTracker._escape_html(cleaned)
                # 3. Render — toàn bộ đoạn có nền vàng nhạt = "đang được highlight"
                st.markdown(
                    f'<div style="'
                    f'background:#FFFDE7;'        # vàng nhạt
                    f'color:#1a1a1a;'
                    f'border-left:4px solid #F9A825;'   # vàng đậm hơn
                    f'padding:14px 18px;'
                    f'border-radius:4px;'
                    f'font-size:0.9em;'
                    f'line-height:1.8;'
                    f'">{safe_text}</div>',
                    unsafe_allow_html=True,
                )
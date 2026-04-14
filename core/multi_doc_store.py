import datetime
from langchain_community.vectorstores import FAISS


class MultiDocStore:
    def __init__(self, embedding_model):
        self.embeddings = embedding_model
        self.vector_db = None

    def add_documents(self, new_docs: list, filename: str):
        """Q8: Thêm docs + gắn metadata đầy đủ (source, upload_date, upload_date_day, file_type)."""
        now = datetime.datetime.now()
        upload_time = now.strftime("%d/%m/%Y %H:%M")   # để hiển thị
        upload_day  = now.strftime("%d/%m/%Y")          # để filter (bỏ phần giờ)
        basename = filename.split("/")[-1].split("\\")[-1]

        for doc in new_docs:
            doc.metadata["source"]          = basename
            doc.metadata["upload_date"]     = upload_time
            doc.metadata["upload_date_day"] = upload_day
            doc.metadata["file_type"]       = "PDF"

        if self.vector_db is None:
            self.vector_db = FAISS.from_documents(new_docs, self.embeddings)
        else:
            self.vector_db.add_documents(new_docs)

    def search(
        self,
        query: str,
        filter_file: str | None = None,
        filter_date: str | None = None,
    ) -> list:
        """Q8: Tìm kiếm với metadata filtering theo tên file và/hoặc ngày upload."""
        if not self.vector_db:
            return []

        meta_filter: dict = {}
        if filter_file and filter_file != "Tất cả":
            meta_filter["source"] = filter_file
        if filter_date and filter_date != "Tất cả":
            meta_filter["upload_date_day"] = filter_date

        if meta_filter:
            return self.vector_db.similarity_search(query, k=4, filter=meta_filter)
        return self.vector_db.similarity_search(query, k=4)

    def list_files(self) -> list[str]:
        """Liệt kê tên file đã nạp (không trùng)."""
        if not self.vector_db:
            return []
        docs = self.vector_db.docstore._dict.values()
        return sorted(set(d.metadata.get("source", "?") for d in docs))

    def list_upload_dates(self) -> list[str]:
        """Q8: Liệt kê các ngày upload duy nhất (dd/mm/yyyy), mới nhất lên đầu."""
        if not self.vector_db:
            return []
        docs = self.vector_db.docstore._dict.values()
        return sorted(
            set(d.metadata.get("upload_date_day", "?") for d in docs),
            reverse=True,
        )

    def list_documents_metadata(self) -> list[dict]:
        """Q8: Trả về metadata đầy đủ của từng file (1 entry/file, không trùng)."""
        if not self.vector_db:
            return []
        seen: set[str] = set()
        result = []
        for doc in self.vector_db.docstore._dict.values():
            name = doc.metadata.get("source", "?")
            if name in seen:
                continue
            seen.add(name)
            result.append({
                "source":      name,
                "upload_date": doc.metadata.get("upload_date", "N/A"),
                "file_type":   doc.metadata.get("file_type", "N/A"),
            })
        return sorted(result, key=lambda x: x["source"])
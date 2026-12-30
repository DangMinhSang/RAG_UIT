# RAG_UIT

## Bước 5: Retrieval Engine

`app/retriever.py` chuẩn hóa câu hỏi bằng từ điển `app/uit_synonyms.json`, tìm song song Top-20 bằng Chroma và BM25, rồi gộp theo `chunk_id` bằng RRF (`k=60`). Chunk `superseded` không được đưa vào reranker. Câu hỏi có dấu hiệu thời gian mới được cộng nhẹ điểm theo `published_date`; ngày xuất bản không thay thế ngày hiệu lực.

### Dùng với index local

Bước này **đọc** index, không tạo embedding cho corpus hay lập chỉ mục dữ liệu crawl. Trước khi gọi, cần có collection Chroma hoàn chỉnh (mặc định `data/chroma`, `uit_chunks`). Mỗi record có ID chunk ổn định, trường `document` chứa văn bản, và metadata tùy chọn: `status`, `published_date` (`YYYY-MM-DD`), `source_url`, v.v. Cả hai nhánh tìm cùng một snapshot; mở lại `Retriever` nếu đổi snapshot.

```python
from app.retriever import Retriever
from shared.schema import IndexNotReadyError

# embed_query: callable nhận str, trả vector, dùng đúng model và cách
# tiền xử lý query tương thích với embedding trong index đã tạo.
try:
    retriever = Retriever.from_chroma(embed_query, min_score=0.0)
except IndexNotReadyError:
    print("Index chưa sẵn sàng")
else:
    hits = retriever.retrieve("HP năm nay là bao nhiêu?")
    for hit in hits:
        print(hit.chunk.chunk_id, hit.rerank_score, hit.chunk.metadata.get("source_url"))
```

Retriever chấm tối đa 20 cặp bằng `BAAI/bge-reranker-v2-m3` local, trả tối đa 5 chunk có raw logit **lớn hơn** `min_score`. Có thể truyền `reranker_model` là đường dẫn model đã tải. Retriever không tự tải model. `0.0` là ngưỡng khởi điểm, chưa hiệu chỉnh trên câu hỏi UIT; `[]` nghĩa là không có kết quả vượt ngưỡng hoặc câu hỏi rỗng, khác với lỗi index chưa sẵn sàng.

Kiểm thử offline với dữ liệu giả:

```sh
python -m unittest discover -s tests -v
```

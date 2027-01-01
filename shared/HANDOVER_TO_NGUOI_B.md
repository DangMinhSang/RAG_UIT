# Bàn giao Index cho Người B (Backend / Retrieval / API)

> Đối tượng đọc: Người B — người viết tầng truy vấn/API. Tài liệu này mô tả **những gì đã có sẵn để dùng** sau khi Phần A (offline data pipeline) chạy xong, cách đọc từng index, và cách cập nhật khi có dữ liệu mới. Không chứa code truy vấn/API (phần của Người B).

Ngày bàn giao: 2027-01-01 (bản cập nhật sau khi merge bộ dữ liệu mới `data_ms` vào `data_main`)

---

## 1. Sản phẩm bàn giao

| Thành phần | Đường dẫn | Mô tả |
|---|---|---|
| Dense vector store (ChromaDB persistent) | `data/vector_store/chroma/` | Collection `uit_rag`, cosine space, 240 477 vector (1024 chiều) |
| BM25 sparse index | `data/bm25_index.pkl` | Pickle dict `{"bm25", "chunk_ids", "tokenizer", "n_docs", "avg_doc_len"}` |
| Schema dùng chung | `shared/schema.py` | Pydantic v2 model `Chunk` + hằng `COLLECTION_NAME_DEFAULT = "uit_rag"` |
| Bản gốc chunk (nguồn chân lý) | `data/processed/chunks.jsonl` | 240 477 dòng JSON (mỗi dòng 1 `Chunk`), ~510 MB, thứ tự ổn định |
| Bản gói sẵn để copy | `deliverables/nguoi_b_bundle.zip` | Gồm `data/vector_store/`, `data/bm25_index.pkl`, `shared/schema.py`, `shared/config.py`, `shared/HANDOVER_TO_NGUOI_B.md` |

Ngoài ra (tham khảo, không cần cho truy vấn): `data/interim/` (output Bước 2), `data/interim/manifest_interim.jsonl` (34 657 tài liệu: 3 473 PDF, 30 671 web, 296 Facebook, 217 social — trong đó 81 file diễn đàn UIT), `data/interim/ocr_review.log` (2 193 PDF đã OCR để hậu kiểm số liệu — gồm 1 648 PDF scan mới). Nguồn gốc dữ liệu là bộ đã merge `../data_main` (bộ cũ `data/` + phần mới chọn lọc từ `data_ms/`).

---

## 2. Dense index — ChromaDB

- **Thư viện:** `chromadb` 1.5.9, `PersistentClient(path="data/vector_store/chroma")`.
- **Collection:** `uit_rag` (đọc từ `COLLECTION_NAME`, mặc định `uit_rag`).
- **Metric:** cosine (`metadata={"hnsw:space": "cosine"}`); vector đã **L2-normalize** (sentence-transformers `normalize_embeddings=True`), float32, **dim = 1024**.
- **Model sinh vector:** `BAAI/bge-m3` (cấu hình `EMBEDDING_MODEL` trong `.env`; trên máy Người A là thư mục local `E:/hf_models/bge-m3`, `EMBEDDING_MAX_SEQ_LENGTH=1024`, fp16 trên CUDA).
  - Khi truy vấn, Người B **phải embed câu hỏi bằng đúng model này** (cùng `max_seq_length`, cùng chuẩn hoá). Nếu máy Người B dùng model ID `BAAI/bge-m3` từ HuggingFace thì kết quả tương đương (cùng trọng số), miễn là cùng cách normalize.
- **Mỗi record gồm:** `id` = `chunk_id`; `document` = `text` (đã có Context Injection); `embedding` = vector; `metadata` = metadata **phẳng** (scalar) gồm:

| metadata key | Kiểu | Ghi chú |
|---|---|---|
| `chunk_id` | str | trùng `id` |
| `source_type` | `"pdf" \| "web" \| "facebook"` | theo schema |
| `source_url` | str | URL gốc, dùng để trích dẫn nguồn |
| `title` | str | tiêu đề tài liệu / bài đăng / video |
| `published_date` | str | `YYYY-MM-DD` hoặc `""` nếu không rõ |
| `category` | str | nhóm chủ đề (vd `Quy chế - Văn bản`, `Mạng xã hội - Facebook`) |
| `doc_id` | str | id tài liệu trong `manifest_interim.jsonl` (1 tài liệu → nhiều chunk) |
| `chunk_index` | int | thứ tự chunk trong section (tài liệu 1 section thì = thứ tự trong tài liệu) |
| `so_quyet_dinh` | str | số hiệu văn bản nếu nhận diện được (vd `790/QĐ-ĐHCNTT`) |
| `chuong`, `dieu`, `khoan` | str | mốc cấu trúc quy chế (vd `Chương I`, `Điều 5`, `2`) |
| `has_table` | bool | chunk có bảng Markdown nguyên vẹn |
| `token_count` | int | token ước lượng (heuristic của pipeline) |
| `section_kind` | str | `document` \| `post` \| `video` \| `video_transcript` \| `video_description` |
| `author` | str | tác giả/page/kênh (social) |
| `platform` | str | `facebook` \| `youtube` \| `tiktok` \| `threads` \| `instagram` \| `web` |
| `post_id`, `video_id` | str | id bài đăng/video (nếu có, social) |
| `raw_kind` | str | `pdf` \| `web` \| `facebook` \| `social` |
| `social_group` | str | nhóm nguồn social (vd `youtube_transcript`, `tiktok`, `threads_posts_md`) |
| `source_file` | str | file interim gốc (vd `pdfs/xxx.pdf`, `social/youtube/13ax_...md`) |
| `content_hash` | str | sha1[:16] của `text` – dùng cho incremental update |

*Các khoá không phải lúc nào cũng có (tuỳ loại chunk):* `author`/`platform`/`social_group` (chỉ social: 126 206 chunk), `video_id` (57 146), `post_id` (551); `so_quyet_dinh`/`chuong`/`dieu`/`khoan` luôn có mặt nhưng có thể là chuỗi rỗng (`so_quyet_dinh` khác rỗng ở 38 141 chunk, `dieu` 20 194, `khoan` 10 534, `chuong` 3 790). `source_file` có ở 240 008/240 477 chunk (thiếu ở vài tài liệu social tổng hợp).

Truy vấn gợi ý: `col.query(query_embeddings=[q_vec], n_results=10, include=["documents", "metadatas", "distances"])` — với cosine, `distance = 1 - cosine_similarity`. Có thể lọc theo `where={"source_type": "pdf"}` / `{"category": ...}` / `{"dieu": ...}`.
⚠️ Không ghi/xoá vào thư mục `data/vector_store/` từ code của Người B; nếu cần rebuild/cập nhật, chạy lại pipeline (mục 5).

---

## 3. BM25 index — `data/bm25_index.pkl`

```python
import pickle
payload = pickle.load(open("data/bm25_index.pkl", "rb"))
bm25 = payload["bm25"]            # rank_bm25.BM25Okapi (thư viện rank-bm25 0.2.2)
chunk_ids = payload["chunk_ids"]  # list[str], cùng độ dài với corpus đã index
payload["tokenizer"]              # "uit_vn_regex_v2"
payload["n_docs"]                 # 240477
payload["avg_doc_len"]            # số token trung bình / chunk (xem log build_index)
```

- **Tokenize câu hỏi bắt buộc dùng cùng tokenizer** với lúc build. Cài `data_pipeline/build_index.py` hiện có hàm `tokenize_vi(text) -> list[str]` (chỉ là hàm thuần regex, không kéo theo model/DB); hoặc copy nguyên regex `_BM25_TOKEN_RE` + `_norm_token` từ đó sang phía Người B để **không import chéo** (khuyên dùng: copy định nghĩa, giữ nguyên `_BM25_TOKENIZER_VERSION`).
- Quy tắc tokenizer: lowercase + NFC; **giữ nguyên** mã môn học (`it007`, `cs116`, `se104`, `ma006`), số hiệu văn bản (`123/qđ-đhcntt`, `123/2025/nđ-cp`), và gộp dạng có tiền tố (`QĐ 123/QD` → `qd123/qd`); số (`8.000.000`) giữ 1 token; còn lại là từ tiếng Việt.
- Cách dùng: `scores = bm25.get_scores(tokenize_vi(query))` → lấy top-k index → `chunk_ids[i]` → tra text/metadata từ `chunks.jsonl` (hoặc Chroma `get(ids=...)`).
- Thứ tự `chunk_ids[i]` khớp đúng thứ tự dòng trong `data/processed/chunks.jsonl` tại thời điểm build. BM25 **được rebuild toàn bộ từ `chunks.jsonl` mỗi lần chạy `build_index`** (không incremental).

---

## 4. Dữ liệu chunk — `data/processed/chunks.jsonl` và `shared/schema.py`

- 240 477 chunk (đã validate 100% bằng Pydantic, 0 lỗi schema, 0 trùng `chunk_id`, 0 NFD):
  - theo `source_type`: `web` 196 919 (gồm cả 217 tài liệu social nguồn web: 81 file diễn đàn UIT 68 060 chunk, thread/instagram/tiktok/youtube/linkedin), `pdf` 43 089, `facebook` 469
  - theo `section_kind`: `document` 182 121, `video_transcript` 56 756, `video` 690, `post` 551, `video_description` 359
  - theo category (lớn nhất): Thông báo - Sự kiện 68 369, Mạng xã hội - Diễn đàn UIT 68 060, Mạng xã hội - YouTube 57 288, Thông báo 24 228, Quy chế - Văn bản 20 750, TikTok 732, Facebook 502
  - token ước lượng: p50 = 416, p95 = 579, p99 = 873 (mục tiêu 300–600; 189 627 chunk trong 300–600); 10 728 chunk có `has_table=true` – 3 650 chunk bảng lớn hơn 600 token (1 738 bảng >1024 token) được giữ nguyên trọn bảng theo quy chuẩn không cắt bảng; 29 chunk văn bản/transcript vượt 1024 token do nội dung một khối liền mạch (không có bảng).
- Một dòng = một JSON khớp `shared.schema.Chunk`:
  `chunk_id` (sha1(`f"{source_url}|{chunk_index}"`)[:24]), `text`, `source_type`, `source_url`, `title`, `published_date`, `category`, `metadata` (dict — các khoá như mục 2).
- `text` **đã có Context Injection** ở đầu, ví dụ:
  - Quy chế: `[Văn bản: {title} | {so_quyet_dinh} | {published_date}] Chương I – Điều 5 | Khoản 2\n…` (phần số hiệu/ngày tự lược bỏ nếu rỗng)
  - Bài đăng: `[Bài đăng: {page} | {date}] {title}\n…`
  - Video/transcript: `[Video: {title} | {date}]\n…` hoặc `[Video: {title}]\n…` khi nguồn không có ngày đăng
  - Thông báo/sự kiện web, diễn đàn UIT (section `document`, tiêu đề là tiêu đề mục): `[Văn bản: {title} | {date}] {heading}\n…` (chủ đề diễn đàn: title `Chủ đề #<id> — <tiêu đề>`, date = ngày đăng chủ đề)
  → Hiển thị nguyên `text` cho LLM là dùng được ngay; không cần ghép thêm tiêu đề.
- Bảng trong `text` là Markdown (`| cột |` + dòng `|---|`), luôn nguyên vẹn trong 1 chunk.
- `shared/schema.py` có class `Chunk`, `SourceType`, hằng `COLLECTION_NAME_DEFAULT`, và các helper `is_nfc`, `is_valid_iso_date` — dùng để parse lại dòng JSON nếu cần.

---

## 5. Cập nhật dữ liệu về sau (incremental)

Người A chạy lại (từ thư mục gốc dự án, Python 3.14, `python -X utf8`):

```bash
python -X utf8 -m data_pipeline.parsers.run_all        # Bước 2 (tuỳ chọn --skip-pdf nếu PDF không đổi)
python -X utf8 -m data_pipeline.chunking               # Bước 3 → chunks.jsonl
python -X utf8 -m data_pipeline.validate_chunks        # validate 100% + in 5 mẫu
python -X utf8 -m data_pipeline.build_index            # Bước 4: chỉ embed chunk MỚI, cập nhật chunk đổi nội dung, xoá chunk stale; rebuild BM25
```

- `build_index` so sánh `chunk_id` + `metadata.content_hash` với Chroma: lần chạy thứ hai không có gì mới sẽ in/log đúng dòng `0 new chunks to embed (N chunks already indexed, 0 changed)` và không nạp model.
- `chunk_id` ổn định theo `(source_url, chunk_index)` → thêm bài mới không làm đổi id của chunk cũ.
- ⚠️ Nếu Người B giữ bản copy index riêng: sau mỗi lần Người A rebuild, cần copy lại `data/vector_store/` + `data/bm25_index.pkl` (đơn giản nhất: dùng trực tiếp thư mục chung, hoặc xin bundle mới trong `deliverables/`).
- ⚠️ Nếu đổi `EMBEDDING_MODEL` (model hoặc số chiều) → vector cũ không còn tương thích: phải chạy `python -X utf8 -m data_pipeline.build_index --recreate` (xoá collection, embed lại toàn bộ) và báo Người B đổi model truy vấn tương ứng.

---

## 6. Cấu hình `.env` liên quan (không nằm trong bundle/git)

| Biến | Giá trị đang dùng | Ý nghĩa |
|---|---|---|
| `EMBEDDING_MODEL` | `E:/hf_models/bge-m3` (máy A) | model dense — Người B dùng `BAAI/bge-m3` hoặc trỏ cùng thư mục local |
| `EMBEDDING_MAX_SEQ_LENGTH` | `1024` | độ dài tối đa khi embed (p99 token thực ~873; 1 767 chunk > 1024 chủ yếu là bảng lớn sẽ bị cắt ở 1024 khi embed, nhưng `text` lưu trong Chroma/`chunks.jsonl` vẫn đầy đủ) |
| `SOURCE_DATA_DIR` | `../data_main` (mặc định nếu thư mục tồn tại; nếu không có thì `../data`) | thư mục dữ liệu thu thập (chỉ đọc) để `stage_raw` dựng `data/raw/` |
| `EMBEDDING_DEVICE` / `EMBEDDING_DTYPE` | `auto` | cuda nếu có, fp16 |
| `VECTOR_DB_TYPE` | `chroma` | `chroma` \| `qdrant` (hỗ trợ sẵn cả hai trong `build_index.py`) |
| `COLLECTION_NAME` | `uit_rag` | tên collection |
| `BATCH_SIZE` | `32` | batch embed/upsert |

Version đã kiểm chứng: `chromadb 1.5.9`, `sentence-transformers 6.3.0`, `transformers 5.27.1`, `torch 2.11.0+cu128`, `rank-bm25 0.2.2`, `pydantic 2.14.4`; Python 3.14.7.

---

## 7. Lưu ý chất lượng đã biết (để Người B đặt kỳ vọng đúng)

- 1 920/3 473 PDF là bản scan → OCR Tesseract `vie`: có thể sai số/mã môn; danh sách nằm ở `data/interim/ocr_review.log` (2 193 dòng PDF đã OCR: 545 cũ + 1 648 mới trong đợt merge) để hậu kiểm.
- `chunk_id` = `sha1(f"{source_url}|{chunk_index}")[:24]`; riêng 415 chunk cũ thuộc 36 tài liệu social (YouTube/TikTok/Facebook/LinkedIn) dùng chung 1 URL cho nhiều section nên dùng fallback thêm `section_id` để không trùng id – id vẫn ổn định miễn là tài liệu nguồn không đổi. Chunk diễn đàn UIT sau sửa đều có URL riêng từng chủ đề (0 chunk fallback).
- Diễn đàn UIT (68 060 chunk / 26 906 chủ đề, `category = Mạng xã hội - Diễn đàn UIT`, `platform = khac`): mỗi chủ đề 1 `source_url` (`https://forum.uit.edu.vn/t/<slug>/<id>`), `published_date` lấy từ dòng `**Ngày:**` của chủ đề (50 chủ đề ngày nguồn `1970-01-01` → rỗng); 1 058 chủ đề có URL dạng `https://forum.uit.edu.vn/t//<id>` (nguồn thiếu slug — Discourse vẫn mở đúng chủ đề). Nội dung là các bài viết trên diễn đàn (chủ yếu trao đổi/hỏi đáp sinh viên) → hữu ích cho tìm kiếm ngữ nghĩa, nên trích dẫn ở mức chủ đề.
- Chunk `video_transcript` (56 756, phần lớn từ kênh YouTube của trường/khoa/giảng viên; 1 870/2 261 transcript không có ngày đăng trong nguồn → `published_date=""` và prefix là `[Video: {title}]` không kèm `|` ngày) là lời nói tự động/nửa tự động → nhiễu ngôn ngữ nói, phù hợp tìm theo ngữ nghĩa hơn là trích dẫn nguyên văn.
- Cảnh báo bảng khi validate (không fail schema): chủ yếu do OCR sinh dòng có 1 ký tự `|` hoặc bảng OCR lệch cột trong vài PDF scan — bảng do PDF text-layer sinh thì nguyên vẹn; các khối bảng được giữ nguyên khi cắt chunk (không cắt ngang dòng bảng).
- Một số tài liệu (`category = Quy chế - Văn bản`, …) trùng nội dung ở cả nguồn web và PDF (source_url khác nhau) → kết quả truy vấn có thể có nhiều chunk gần trùng; Người B có thể dedupe theo `content_hash` hoặc `source_url` khi hiển thị.
- **Tokenizer BM25 (`uit_vn_regex_v2`, không phân biệt hoa/thường)**: `QĐ 123/QD` / `qđ 123/qd` đều → `qđ123/qd`; mã môn `IT007`, `MMT12012`, `IT007.L01` giữ nguyên 1 token; số hiệu `123/QĐ-ĐHCNTT`, `238/2025/NĐ-CP` giữ nguyên. Nếu Người B tự viết lại tokenizer, phải giữ đúng các quy tắc này và dùng cùng version `uit_vn_regex_v2` (lưu trong `data/bm25_index.pkl` key `tokenizer`).

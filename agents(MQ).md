# AGENTS.md — UIT RAG Offline Data Pipeline (Phần A)

## 1. Bối cảnh & Mục tiêu
Dự án xây dựng hệ thống **RAG (Retrieval-Augmented Generation)** hỗ trợ sinh viên, học sinh và phụ huynh tra cứu thông tin chính xác về **Trường Đại học Công nghệ Thông tin – ĐHQG-HCM (UIT)**.

Tài liệu này là **quy chuẩn bắt buộc** dành cho AI Agents thực thi các bước xử lý dữ liệu **ngay sau khi Bước 1 (Thu thập dữ liệu / Scraping) hoàn tất**. Mục tiêu cuối cùng là tạo ra **Dense Vector Store** và **BM25 Sparse Index** sạch, chuẩn hóa, có hỗ trợ cập nhật tăng dần (incremental) để bàn giao cho Người B (Backend/RAG Pipeline).

---

## 2. Cấu trúc thư mục quy chuẩn
AI Agent **phải tuân thủ tuyệt đối** cấu trúc thư mục sau khi tạo script và lưu output:

```text
.
├── shared/
│   └── schema.py                 # Pydantic schema dùng chung giữa Người A và Người B
├── data_pipeline/
│   ├── scrapers/                 # (Bước 1 - Đã hoàn thành trước khi chạy pipeline này)
│   ├── parsers/                  # (Bước 2) Parse PDF, HTML, Facebook & Normalize
│   │   ├── parse_pdf.py
│   │   ├── parse_web.py
│   │   ├── parse_facebook.py
│   │   └── normalize.py
│   ├── chunking.py               # (Bước 3) Semantic/Structure Chunking & Metadata
│   ├── validate_chunks.py        # (Bước 3) Script validate Pydantic + in mẫu kiểm tra
│   └── build_index.py            # (Bước 4) Build Dense Vector DB + BM25 Index
└── data/
    ├── raw/                      # Input từ Bước 1 (KHÔNG chỉnh sửa hoặc xóa file gốc)
    │   ├── pdfs/
    │   ├── web/
    │   ├── facebook/
    │   │   └── posts.jsonl
    │   └── manifest.csv
    ├── interim/                  # Output của Bước 2 (.md / .json đã làm sạch)
    ├── processed/                # Output của Bước 3
    │   └── chunks.jsonl
    ├── vector_store/             # Output của Bước 4 (ChromaDB hoặc Qdrant local)
    └── bm25_index.pkl            # Output của Bước 4 (BM25Okapi + chunk_ids)
```

---

## 3. Pre-flight Check (Kiểm tra đầu vào sau Bước 1)
Trước khi chạy Bước 2, Agent **phải** chạy kiểm tra nhanh trên `data/raw/`:
1. Xác nhận `data/raw/manifest.csv` tồn tại và có đủ các cột: `file_name`, `source_url`, `published_date`, `category`.
2. Kiểm tra không có `source_url` hoặc `post_id` (trong `data/raw/facebook/posts.jsonl`) bị trùng lặp. Nếu trùng, log cảnh báo và thực hiện deduplicate (giữ bản mới nhất).
3. Đảm bảo mọi dòng trong `data/raw/facebook/posts.jsonl` đều có đủ các trường: `url`, `date`, `text`, `author`.
4. **Tuyệt đối không sửa đổi trực tiếp** bất kỳ file nào trong `data/raw/`.

---

## 4. Quy trình thực thi chi tiết

### Bước 2: Parse & Làm sạch (`data_pipeline/parsers/`)
- **Input:** Toàn bộ file trong `data/raw/` kết hợp metadata từ `data/raw/manifest.csv`.
- **Output:** Lưu file sạch dạng `.md` hoặc `.json` vào `data/interim/` (giữ nguyên cấu trúc tên file hoặc map 1-1 với `manifest.csv`).

#### Quy tắc xử lý theo từng nguồn:
1. **PDF văn bản thường (Text-based PDF):**
   - Sử dụng `PyMuPDF` (`fitz` / `pymupdf4llm`) hoặc `Docling` để chuyển sang Markdown.
   - **Ưu tiên hàng đầu:** Giữ nguyên cấu trúc bảng biểu Markdown (`| col1 | col2 |`) vì quy định điểm rèn luyện, học phí, chuẩn đầu ra ngoại ngữ thường nằm trong bảng.
2. **PDF scan (Image-based PDF):**
   - Tự động phát hiện PDF không có text layer (ví dụ: tổng ký tự trích xuất < 50 ký tự/trang).
   - Chạy OCR bằng `PaddleOCR` hoặc `Tesseract` (bắt buộc cấu hình ngôn ngữ tiếng Việt `vie`).
   - Ghi log danh sách các file đã chạy OCR vào `data/interim/ocr_review.log` để con người hậu kiểm các con số, học phí và mã môn (ví dụ: `IT007`, `CS116`, `NT106`).
3. **HTML Web (`data/raw/web/`):**
   - Dùng `BeautifulSoup4` loại bỏ thẻ nhiễu (`<nav>`, `<footer>`, `<script>`, `<style>`, sidebar, breadcrumb).
   - Giữ lại nội dung chính, tiêu đề, danh sách và bảng biểu; xuất sang Markdown.
4. **Bài đăng Facebook (`data/raw/facebook/posts.jsonl`):**
   - Dùng Regex loại bỏ: emoji thừa, chuỗi hashtag rác (`#UIT`, `#sinhvien`, `#tuyensinh`...), chuỗi `"Xem thêm"` / `"See more"`.
   - Loại bỏ toàn bộ bình luận không phải từ admin/page chính thức.
5. **Chuẩn hóa văn bản chung (`normalize.py`):**
   - Chuẩn hóa toàn bộ text về **Unicode NFC** (`unicodedata.normalize("NFC", text)`) để thống nhất bộ gõ tiếng Việt.
   - Xóa khoảng trắng thừa, dòng trống liên tiếp (tối đa giữ `\n\n`).
   - Chuẩn hóa toàn bộ ngày tháng (`published_date`, `date`) về định dạng ISO `YYYY-MM-DD`.

---

### Bước 3: Chunking & Gắn Metadata (`data_pipeline/chunking.py`)
- **Input:** Dữ liệu sạch trong `data/interim/`.
- **Output:** `data/processed/chunks.jsonl` (mỗi dòng là một JSON hợp lệ, khớp 100% với Pydantic model trong `shared/schema.py`).

#### Hợp đồng dữ liệu (`shared/schema.py`):
Nếu `shared/schema.py` chưa tồn tại, Agent cần kiểm tra lại với người dùng hoặc tạm khởi tạo theo cấu trúc chuẩn gồm các trường tối thiểu:
- `chunk_id` (str — hash ổn định từ `source_url` + `chunk_index` để hỗ trợ incremental update)
- `text` (str — đã bao gồm Context Injection)
- `source_type` (Literal: `"pdf"`, `"web"`, `"facebook"`)
- `source_url` (str)
- `title` (str)
- `published_date` (str, `YYYY-MM-DD`)
- `category` (str)
- `metadata` (dict — chứa `so_quyet_dinh`, `chuong`, `dieu`, `author`, v.v. nếu có)

#### Chiến lược Chunking:
1. **Quy chế / Quy định (PDF & Web):**
   - Cắt theo Regex cấu trúc văn bản hành chính Việt Nam: `Chương [IVXLCDM\d]+`, `Điều \d+\.`, `Khoản \d+` (hoặc `^\d+\.\s`).
   - **Kích thước mục tiêu:** ~300–600 tokens/chunk.
   - **Overlap:** ~1 khoản hoặc 50–80 tokens nếu 1 Điều quá dài phải tách nhỏ.
   - **Bảo vệ bảng biểu:** Không bao giờ cắt ngang giữa một bảng Markdown. Nếu bảng lớn, giữ nguyên bảng trong 1 chunk kèm dòng tiêu đề bảng.
   - **Context Injection (Bắt buộc):** Luôn nối tiền tố vào đầu trường `text`:
     ```text
     [Văn bản: {title} | {so_quyet_dinh} | {published_date}] {chương/điều}
     {nội_dung}
     ```
2. **Bài đăng Facebook:**
   - Nếu bài viết $\le 500$ tokens: giữ nguyên `1 bài = 1 chunk`.
   - Nếu bài viết $> 500$ tokens: cắt theo đoạn `\n\n`, luôn giữ lại dòng tiêu đề (hoặc dòng đầu tiên) + ngày đăng + tên Page ở đầu mỗi chunk.

#### Kiểm thử bắt buộc sau Bước 3 (`validate_chunks.py`):
- Validate 100% các dòng trong `data/processed/chunks.jsonl` bằng Pydantic (`shared/schema.py`). Fail ngay nếu có bất kỳ dòng nào sai schema.
- In ngẫu nhiên 5 chunk (bao gồm cả PDF có bảng, quy chế theo Điều/Khoản và bài Facebook) ra terminal để kiểm tra không bị cắt ngang câu hoặc vỡ bảng.

---

### Bước 4: Xây dựng Index kép (`data_pipeline/build_index.py`)
- **Input:** `data/processed/chunks.jsonl`.
- **Output:** `data/vector_store/` và `data/bm25_index.pkl`.

#### 1. Dense Vector DB (ChromaDB hoặc Qdrant Local):
- Đọc biến môi trường `EMBEDDING_MODEL` (mặc định đọc từ `.env`, ví dụ `BAAI/bge-m3` hoặc model tiếng Việt được cấu hình).
- Embed theo batch (`batch_size=16` hoặc `32`), bắt buộc hiển thị tiến trình bằng `tqdm`.
- Upsert vào collection tên `uit_rag` kèm đầy đủ metadata.
- **Incremental Update (Bắt buộc):**
  - Trước khi embed, truy vấn danh sách `chunk_id` đã tồn tại trong collection `uit_rag`.
  - Chỉ embed và upsert những `chunk_id` mới chưa có trong DB (tránh tốn thời gian và tài nguyên build lại từ đầu khi có bài Facebook mới).

#### 2. Sparse / BM25 Index (`rank_bm25`):
- Tokenize tiếng Việt (có thể dùng `underthesea` hoặc custom regex tokenizer).
- **Quy tắc bảo toàn mã đặc thù UIT:** Regex tokenizer **bắt buộc giữ nguyên** các token viết liền dạng mã môn học (`IT007`, `CS116`, `SE104`, `MA006`...) và số hiệu văn bản (`123/QD-DHCNTT`, `QĐ 123/QD`...), không tách rời chữ và số.
- Khởi tạo `BM25Okapi` trên toàn bộ corpus hiện tại (vì BM25 build rất nhanh, có thể rebuild từ toàn bộ `chunks.jsonl` mỗi khi có dữ liệu mới).
- Lưu vào `data/bm25_index.pkl` dưới dạng dict gồm: `{"bm25": bm25_obj, "chunk_ids": list_of_chunk_ids}`.

---

## 5. Quy tắc Code & Vận hành cho AI Agent
1. **Idempotent (Chạy lại an toàn):** Mọi script phải chạy lại được nhiều lần mà không tạo dữ liệu trùng lặp hoặc làm hỏng index cũ.
2. **Logging rõ ràng:** Dùng thư viện `logging` (không chỉ `print`), ghi rõ số lượng file thành công, thất bại, và lý do lỗi (ví dụ: file PDF hỏng, encoding lỗi).
3. **Không hardcode đường dẫn tuyệt đối:** Luôn dùng `pathlib.Path` tương đối từ thư mục gốc dự án.
4. **Cấu hình qua `.env`:** Các tham số như `EMBEDDING_MODEL`, `VECTOR_DB_TYPE` (`chroma` | `qdrant`), `BATCH_SIZE` phải đọc từ biến môi trường và có giá trị mặc định an toàn.
5. **Tách biệt trách nhiệm:** Không viết code phục vụ truy vấn/API của Người B vào thư mục `data_pipeline/`.

---

## 6. Definition of Done (Checklist nghiệm thu)
Agent chỉ được báo cáo hoàn thành khi tất cả các lệnh sau chạy thành công (exit code = 0):
- [ ] `python -m data_pipeline.parsers.run_all` (hoặc chạy từng parser) -> sinh đầy đủ file sạch trong `data/interim/`, không còn lỗi font/Unicode NFD.
- [ ] `python -m data_pipeline.chunking` -> sinh `data/processed/chunks.jsonl`.
- [ ] `python -m data_pipeline.validate_chunks` -> 100% pass Pydantic validation, 5 mẫu in ra rõ ràng, không vỡ bảng.
- [ ] `python -m data_pipeline.build_index` -> sinh `data/vector_store/` và `data/bm25_index.pkl`.
- [ ] Test chạy lại `python -m data_pipeline.build_index` lần 2 -> log xác nhận `0 new chunks to embed` (chứng minh Incremental Update hoạt động đúng).
- [ ] Nén hoặc chuẩn bị sẵn `data/vector_store/` + `data/bm25_index.pkl` + `shared/schema.py` để bàn giao cho Người B.
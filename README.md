# RAG_UIT

Hệ thống **RAG (Retrieval-Augmented Generation)** hỗ trợ sinh viên, học sinh và phụ huynh tra cứu thông tin chính xác về **Trường Đại học Công nghệ Thông tin – ĐHQG-HCM (UIT)**.

Kho chứa này gồm 2 phần tách biệt trách nhiệm:

- **Phần A – Offline Data Pipeline** (`data_pipeline/`, `shared/`, `scripts/`): parse & làm sạch → chunking → validate → build index kép (dense + BM25). Tài liệu quy chuẩn: [`agents(MQ).md`](agents(MQ).md).
- **Phần B – App / Retrieval / API** (`app/`): tầng truy vấn & giao diện (Người B). Định dạng đầu vào Phần A bàn giao: [`shared/HANDOVER_TO_NGUOI_B.md`](shared/HANDOVER_TO_NGUOI_B.md).

## Cấu trúc

```text
shared/
  schema.py                  # Pydantic v2 model Chunk (dùng chung A & B)
  config.py                  # đọc cấu hình từ .env, đường dẫn tương đối từ project root
  HANDOVER_TO_NGUOI_B.md     # mô tả index bàn giao cho Người B
data_pipeline/
  stage_raw.py               # dựng data/raw/ (chỉ đọc nguồn thu thập) – manifest.csv
  parsers/
    parse_pdf.py             # PyMuPDF/pymupdf4llm + OCR Tesseract vie cho PDF scan
    parse_web.py             # BeautifulSoup4 → Markdown (bỏ nav/footer/script/sidebar/breadcrumb)
    parse_facebook.py        # posts.jsonl → làm sạch emoji/hashtag/"Xem thêm"
    parse_social.py          # YouTube/TikTok/Instagram/Threads/Facebook md → interim
    normalize.py             # NFC, whitespace, ngày ISO, helpers dùng chung
    interim_io.py            # hợp đồng ghi data/interim/ (xem INTERIM_CONTRACT.md)
    run_all.py               # chạy toàn bộ Bước 2
  chunking.py                # Bước 3: chunks.jsonl (Context Injection, bảng nguyên vẹn)
  validate_chunks.py         # validate 100% Pydantic + in mẫu kiểm tra
  build_index.py             # Bước 4: ChromaDB/Qdrant + BM25 (incremental)
  INTERIM_CONTRACT.md        # hợp đồng dữ liệu data/interim/
scripts/
  package_bundle.py          # đóng gói deliverables/nguoi_b_bundle.zip
data/                        # (gitignored – dữ liệu nặng, sinh lại bằng pipeline)
  raw/ interim/ processed/ vector_store/ bm25_index.pkl
deliverables/                # bàn giao cho Người B (zip + meta)
```

## Quy trình chạy (từ thư mục gốc dự án)

Yêu cầu: Python 3.12+ (đã chạy với 3.14), `pip install -r requirements.txt`, Tesseract OCR có `vie` (cấu hình `TESSERACT_CMD`, `TESSDATA_PREFIX` trong `.env`), model embedding khai báo qua `EMBEDDING_MODEL`.

Nguồn dữ liệu thu thập (chỉ đọc) chọn qua `SOURCE_DATA_DIR` (mặc định `../data_main` nếu tồn tại, nếu không thì `../data`; xem `.env.example`); `data_pipeline.stage_raw` dựng `data/raw/` từ đó.

```bash
python -X utf8 -m data_pipeline.parsers.run_all      # Bước 2 → data/interim/ (+ manifest_interim.jsonl)
python -X utf8 -m data_pipeline.chunking             # Bước 3 → data/processed/chunks.jsonl
python -X utf8 -m data_pipeline.validate_chunks      # validate 100% + in 5 mẫu
python -X utf8 -m data_pipeline.build_index          # Bước 4 → data/vector_store/ + data/bm25_index.pkl
python -X utf8 -m data_pipeline.build_index          # chạy lại: log "0 new chunks to embed"
python -X utf8 scripts/package_bundle.py             # deliverables/nguoi_b_bundle.zip
```

- `run_all.py` chạy `stage_raw` nếu thiếu `data/raw/manifest.csv`, rồi parse PDF (tuỳ chọn `--skip-pdf` – PDF OCR rất lâu), web, social, facebook, gộp manifest và sửa NFD. Mọi bước đều idempotent.
- `build_index.py`: cờ `--no-dense`, `--no-bm25`, `--limit N`, `--recreate`, `--batch-size N`, `--test-tokenizer`. Cấu hình qua `.env` (xem `.env.example`): `EMBEDDING_MODEL`, `VECTOR_DB_TYPE=chroma|qdrant`, `COLLECTION_NAME=uit_rag`, `BATCH_SIZE=32`, `EMBEDDING_MAX_SEQ_LENGTH=1024`.
- **Không bao giờ sửa `data/raw/`**; không commit `.env` (đã gitignored).

## Trạng thái corpus hiện tại (sau merge `data_ms` → `data_main`, 2027-01-01)

- Nguồn: `../data_main` (bộ cũ `../data` + phần mới chọn lọc từ `../data_ms/raw`; báo cáo merge ở `../_work_dedup/MERGE_REPORT.md`).
- `data/interim/manifest_interim.jsonl`: 34 657 tài liệu — 3 473 PDF (1 920 scan/OCR), 30 671 web, 296 Facebook, 217 social (136 cũ + 81 file diễn đàn UIT 26 906 chủ đề).
- `data/processed/chunks.jsonl`: 240 477 chunk (~510 MB), validate PASS 100%; p50 = 416 token, p95 = 579, p99 = 873; 10 728 chunk có bảng.
- `data/vector_store/chroma` (collection `uit_rag`) + `data/bm25_index.pkl` (BM25Okapi, tokenizer `uit_vn_regex_v2`): 240 477 vector/chunk id; chạy lại `build_index` in `0 new chunks to embed`.
- Bàn giao Người B: `shared/HANDOVER_TO_NGUOI_B.md` + `deliverables/nguoi_b_bundle.zip`.

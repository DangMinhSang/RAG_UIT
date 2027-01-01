# Hợp đồng dữ liệu trung gian (`data/interim/`) — Bước 2 → Bước 3

Mọi parser trong `data_pipeline/parsers/` ghi output vào `data/interim/` theo đúng hợp đồng
này; `data_pipeline/chunking.py` chỉ đọc đúng các trường được mô tả ở đây.

## 1. File chỉ mục: `data/interim/manifest_interim.jsonl`

Mỗi dòng là 1 JSON object (UTF-8, `ensure_ascii=False`), 1 dòng cho mỗi **tài liệu trung gian**
(map 1-1 với các dòng `data/raw/manifest.csv` đã sinh nội dung):

| trường | kiểu | mô tả |
|---|---|---|
| `doc_id` | str | 12 hex sha1 của `source_url` (helper `doc_id_for_url()` trong `normalize.py`) |
| `raw_file` | str | `file_name` trong `data/raw/manifest.csv` (vd `pdfs/ctsv__x.pdf`, `web/0001_...json`, `social/youtube/08a_....md`) |
| `raw_kind` | str | `pdf` \| `web` \| `facebook` \| `social` (cột `source_kind` của manifest; `social` thực chất là `web` ở `source_type`) |
| `source_type` | str | `pdf` \| `web` \| `facebook` — giá trị đưa vào `shared.schema.Chunk.source_type` |
| `source_url` | str | URL nguồn (duy nhất) |
| `title` | str | tiêu đề tài liệu (không rỗng) |
| `published_date` | str | `YYYY-MM-DD` hoặc `""` |
| `category` | str | category (vd `Quy chế - Văn bản`, `Mạng xã hội - YouTube`) |
| `platform` | str | với social: `youtube` / `tiktok` / `instagram` / `threads` / `facebook` / `khac`; còn lại `""` |
| `social_group` | str | với social: nhóm chức năng (`youtube_transcript`, `youtube_description`, `tiktok`, `instagram_posts_md`, `threads_posts_md`, `other`, ...); còn lại `""` |
| `interim_file` | str | đường dẫn **tương đối so với `data/interim/`** (vd `pdfs/ctsv__x.json`) |
| `is_ocr` | bool | true nếu tài liệu được OCR |
| `n_sections` | int | số phần trong `sections` |
| `n_chars` | int | tổng số ký tự `text` của các section |
| `status` | str | *(tuỳ chọn)* lifecycle của tài liệu; bỏ trống = `active`. Giá trị hợp lệ: `active`, `archived`, `superseded` (legacy `current` → `active`). Giá trị khác làm bỏ cả tài liệu, ghi lỗi vào thống kê chunking. |
| `effective_year` | int \| str 4 chữ số | *(tuỳ chọn)* năm hiệu lực tường minh (1900–2099). Nếu bỏ trống, `chunking.py` lấy năm từ `date`/`published_date` dạng ISO của section hoặc tài liệu; không có ngày hợp lệ thì bỏ qua. |

## 2. File nội dung: `data/interim/<raw_kind>/<stem>.json`

`<stem>` = tên file raw bỏ phần mở rộng (vd `pdfs/ctsv__x.pdf` → `pdfs/ctsv__x.json`;
`web/0001_a__b_ab12cd34.json` → `web/0001_a__b_ab12cd34.json`).
Với `facebook` (posts.jsonl không có file riêng cho từng bài): mỗi bài 1 file
`data/interim/facebook/<post_id>.json`.

```json
{
  "doc_id": "a1b2c3d4e5f6",
  "source_type": "pdf",
  "source_url": "https://...",
  "title": "...",
  "published_date": "YYYY-MM-DD",
  "category": "...",
  "platform": "",
  "social_group": "",
  "meta": {"pdf_kind": "text|ocr", "ocr_pages": 0, "portal": "ctsv", "status": "active", "effective_year": 2024},
  "sections": [
    {
      "section_id": "0",
      "kind": "document",
      "title": "...",
      "date": "YYYY-MM-DD",
      "url": "https://...",
      "author": "",
      "text": "Markdown đã làm sạch (NFC, chuẩn hoá khoảng trắng, tối đa \\n\\n)",
      "meta": {},
      "status": "active",
      "effective_year": 2024
    }
  ]
}
```

Quy ước `sections` theo loại:

* **PDF / web** → đúng **1 section**, `kind = "document"`, `text` = toàn bộ markdown,
  `date` = `published_date` của tài liệu, `url` = `source_url`.
* **facebook** (mỗi bài 1 file riêng) → 1 section, `kind = "post"`, `text` = caption đã làm sạch
  (`clean_facebook_text`), `date` = ngày đăng bài, `url` = URL bài, `author` = tên Page,
  `title` = dòng đầu caption (tối đa 120 ký tự) hoặc tiêu đề file nếu caption rỗng,
  `meta.post_id` = post_id.
* **social** → nhiều section trong 1 file (mỗi bài/video/transcript là 1 section):
  * `kind = "post"` — bài đăng (Instagram/Threads/TikTok/Facebook-md),
  * `kind = "video_transcript"` — transcript YouTube (1 video = 1 section),
  * `kind = "video_description"` — mô tả video YouTube,
  * `kind = "video"` — video TikTok (caption),
  * `kind = "document"` — file không tách được theo bài (profile, tổng hợp...).
  * `title` = tiêu đề bài/video; `date` = ngày đăng (YYYY-MM-DD hoặc `""`); `url` = URL bài/video;
    `author` = tên kênh/Page; `text` = nội dung chính (đã bỏ metadata khỏi khối, đã làm sạch,
    NFC, chuẩn hoá khoảng trắng); `meta` có thể chứa `video_id`, `post_id`, `channel`, `duration`...
  * Các file social thuộc nhóm **không đưa vào RAG** (index, ghi chú kỹ thuật, bình luận,
    bài Facebook trùng `posts.jsonl`) → parser ghi log `skip` và KHÔNG tạo mục trong
    `manifest_interim.jsonl` (trừ khi parser ghi rõ lý do).

## 3. Log OCR: `data/interim/ocr_review.log`

Mỗi dòng: `2026-12-31T05:00:00 | <raw_file> | pages=<n> | chars=<n> | <text|mixed|ocr-only> | <ghi chú>`
(ghi nối tiếp, idempotent: mỗi lần chạy lại thì ghi lại toàn bộ danh sách đã OCR trong lần chạy đó;
file nằm trong `data/interim/` nên được phép ghi đè).

## 4. Nguyên tắc chung

* **Idempotent**: chạy lại ghi đè đúng các file do mình sinh; không append trùng.
* **Không sửa `data/raw/`**.
* Mọi text: Unicode **NFC**, đã qua `normalize.normalize_text()` (hoặc `clean_facebook_text`).
* Lỗi 1 file → log `ERROR` với lý do, bỏ qua file đó, các file khác tiếp tục; `run_all` trả
  exit code 0 nếu không có lỗi nghiêm trọng (vẫn in tổng kết thành công/thất bại).
* Logging qua `logging` (không chỉ `print`), tên logger `data_pipeline.parsers.<module>`.
* Mọi đường dẫn lấy từ `shared.config` (`RAW_DIR`, `INTERIM_DIR`, ...) — không hardcode.

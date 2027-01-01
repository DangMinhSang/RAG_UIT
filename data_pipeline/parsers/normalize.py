"""Chuẩn hoá văn bản dùng chung cho toàn bộ pipeline (Bước 2 → Bước 3).

Bao gồm:
* Unicode NFC + xoá khoảng trắng thừa, gộp dòng trống (tối đa ``\\n\\n``).
* Chuẩn hoá ngày tháng về ISO ``YYYY-MM-DD`` (nhiều định dạng đầu vào).
* Trích ngày tháng / số hiệu văn bản từ tiêu đề & nội dung.
* Làm sạch văn bản Facebook (emoji spam, hashtag rác, "Xem thêm"/"See more").
* HTML → Markdown bằng BeautifulSoup4 (loại bỏ nav/footer/script/style/sidebar/breadcrumb).
* Đọc/ghi YAML front-matter cho file raw/interim.
* Ước lượng số token (heuristic, không cần model).

Module thuần Python (không import torch / model) để mọi parser dùng chung.
"""

from __future__ import annotations

import html as html_lib
import re
import unicodedata
from datetime import date, datetime, timedelta, timezone
from typing import Any

import yaml

VN_TZ = timezone(timedelta(hours=7))

# --------------------------------------------------------------------------- Unicode / whitespace

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_MULTI_SPACE_RE = re.compile(r"[ \t\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]+")


def to_nfc(text: str) -> str:
    """Chuẩn hoá Unicode NFC (thống nhất bộ gõ tiếng Việt)."""
    return unicodedata.normalize("NFC", text or "")


def is_nfc(text: str) -> bool:
    return text == unicodedata.normalize("NFC", text or "")


def normalize_text(text: str, *, keep_tables: bool = True) -> str:
    """Chuẩn hoá văn bản chung: NFC, xuống dòng \\n, gộp khoảng trắng, tối đa ``\\n\\n``.

    Dòng bảng Markdown (bắt đầu bằng ``|``) chỉ được ``rstrip`` để không phá cột.
    """
    t = to_nfc(text or "")
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = t.replace("\u2028", "\n").replace("\u2029", "\n\n")
    t = _ZERO_WIDTH_RE.sub("", t)
    out: list[str] = []
    in_fence = False
    for line in t.split("\n"):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            out.append(stripped)
            continue
        if in_fence:
            out.append(line.rstrip())
            continue
        if keep_tables and stripped.startswith("|"):
            out.append(re.sub(r"[ \t]+$", "", line))
            continue
        out.append(_MULTI_SPACE_RE.sub(" ", line).strip())
    t = "\n".join(out)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


#: Nhận diện đoạn Markdown bị "dồn 1 dòng" (mất hết xuống dòng): chứa nhiều dấu hiệu cấu trúc
#: inline như ``## heading``, ``| bảng |``, ``- list``, ``**bold**`` nằm giữa dòng sau dấu cách.
_FLATTENED_STRUCT_RE = re.compile(
    r"(?:\s)(?:#{1,4}\s+\S|\|\s*[^|\n]+\s*\|\s*(?:---|:---)|\|[^|\n]+\|\s*\n?\s*\|)"
)
_FLATTENED_SENTENCE_RE = re.compile(r"[.!?…:;)\]]\s+(?=[A-ZÀ-ỸĐ0-9#|*\-\u2013\u2014\"'(\[])")


def _reflow_safe(s: str) -> str:
    """Như ``reflow_flattened_markdown`` nhưng tránh tách nhầm bên trong 1 bảng Markdown.

    Với văn bản đã có xuống dòng và chỉ có 1 dòng bị dồn thì hàm này vẫn an toàn vì chỉ
    chèn ``\\n`` tại các vị trí cấu trúc rõ ràng (``|`` liền nhau thành hàng mới, heading).
    """
    return reflow_flattened_markdown(s)


def _split_flattened_tables(s: str) -> str:
    """Tách hàng bảng bị dồn: ``| a | b | | c | d |`` → ``| a | b |\\n| c | d |`` (chỉ ngoài bảng đã tách)."""
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\|\s+\|\s+", "|\n| ", s)
    return s


def _looks_flattened(t: str) -> bool:
    """True nếu *t* là văn bản Markdown nhiều dòng bị ép thành 1 dòng (vd do lỗi bóc HTML ``<br>``)."""
    if not t or "\n" in t.strip()[20:]:
        return False  # còn xuống dòng → không phải bị dồn
    if len(t) < 400:
        return False
    n_struct = len(_FLATTENED_STRUCT_RE.findall(t))
    n_sent = len(_FLATTENED_SENTENCE_RE.findall(t))
    return n_struct >= 1 or n_sent >= 5


def reflow_flattened_markdown(t: str) -> str:
    """Khôi phục xuống dòng cho đoạn Markdown bị dồn 1 dòng.

    Chèn ``\n`` trước các dấu hiệu cấu trúc (``## heading``, ``| ... |`` bảng, ``- list``)
    và sau dấu kết câu khi tiếp theo là chữ hoa/số. Chỉ dùng khi ``_looks_flattened``.
    """
    s = t
    # 1) heading: " ## 1. ..." → "\n## 1. ..."
    s = re.sub(r"\s+(#{1,4}\s+)", r"\n\1", s)
    # 2) bảng markdown bị dồn hàng: "| a | b | | c | d |" → "| a | b |\n| c | d |"
    if "|" in s:
        s = _split_flattened_tables(s)
    # 3) sau dấu câu kết thúc → xuống dòng nếu tiếp theo là heading/list/bảng/chữ hoa
    s = re.sub(r"([.!?…:;])\s+(?=(?:#{1,4}\s|\|))", r"\1\n", s)
    # chỉ chèn xuống dòng sau dấu kết câu khi dòng hiện tại KHÔNG phải dòng bảng
    out: list[str] = []
    for ln in s.split("\n"):
        if ln.lstrip().startswith("|"):
            out.append(ln)
        else:
            out.append(re.sub(r"([.!?…:])\s+(?=[A-ZÀ-ỸĐ0-9])", r"\1\n", ln))
    s = "\n".join(out)
    # 4) bullet " - " sau câu → xuống dòng (ngoài dòng bảng)
    out = []
    for ln in s.split("\n"):
        if ln.lstrip().startswith("|"):
            out.append(ln)
        else:
            out.append(re.sub(r"\s+(?=[-*]\s+[A-ZÀ-ỸĐ0-9*])", "\n", ln))
    return "\n".join(out)


def collapse_ws(text: str) -> str:
    """Gộp mọi khoảng trắng (kể cả xuống dòng) thành 1 dấu cách."""
    return _MULTI_SPACE_RE.sub(" ", (text or "").replace("\n", " ")).strip()


# --------------------------------------------------------------------------- dates

_ISO_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_DMY_RE = re.compile(r"^(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})$")
_YMD_RE = re.compile(r"^(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})$")
_YMD8_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})$")
# "Wed, 30/09/2026 - 17:52" | "T6, 08/10/2021 - 11:13" | "T2, 15/01/2024 - 16:24" | "Th 3, ..." | "CN, ..."
_VN_PREFIX_DATE_RE = re.compile(
    r"^(?:(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun|T[2-7]|Th\s?\d|CN)\s*,?\s*)?"
    r"(\d{1,2})/(\d{1,2})/(\d{4})"
)
_ISO_DATETIME_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})(?:[ T](\d{2}):(\d{2})(?::(\d{2}))?)?"
)
_DMY_DATETIME_RE = re.compile(
    r"^(\d{1,2})/(\d{1,2})/(\d{4})(?:\s+(\d{1,2}):(\d{2})(?::(\d{2}))?)?"
)


def _valid_ymd(y: int, m: int, d: int) -> bool:
    try:
        if not (1990 <= y <= 2100):
            return False
        date(y, m, d)
        return True
    except ValueError:
        return False


def _mk(y: int, m: int, d: int) -> str:
    if not _valid_ymd(y, m, d):
        return ""
    return f"{y:04d}-{m:02d}-{d:02d}"


def to_iso_date(value: Any) -> str:
    """Chuẩn hoá nhiều kiểu ngày tháng về ``YYYY-MM-DD``.

    Chấp nhận: ``date``/``datetime``; epoch (int/float/chuỗi số); các chuỗi dạng
    ``YYYY-MM-DD``, ``DD/MM/YYYY``, ``YYYYMMDD``, ``Wed, 30/09/2026 - 17:52``,
    ``2026-12-30 03:25 UTC``, ``2026-12-30T08:59:34Z``, ``30/12/2026 15:59 (UTC+7)``.
    Trả về ``""`` nếu không nhận dạng được (hoặc rỗng).
    """
    if value is None:
        return ""
    if isinstance(value, datetime):
        return _mk(value.year, value.month, value.day)
    if isinstance(value, date):
        return _mk(value.year, value.month, value.day)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            ts = float(value)
            if ts > 1e11:  # ms
                ts /= 1000.0
            if 0 < ts < 4_000_000_000:
                return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        except (OverflowError, OSError, ValueError):
            return ""
        return ""
    s = str(value).strip()
    if not s:
        return ""
    if s.isdigit() and len(s) >= 9:
        # epoch seconds dạng chuỗi (vd "1798621174") hay YYYYMMDD (8 ký tự)
        if len(s) == 8:
            m = _YMD8_RE.match(s)
            if m:
                return _mk(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        try:
            ts = float(s)
            if ts > 1e11:
                ts /= 1000.0
            return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        except (OverflowError, OSError, ValueError):
            return ""
    m = _ISO_RE.match(s) or _ISO_DATETIME_RE.match(s)
    if m:
        return _mk(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = _YMD8_RE.match(s)
    if m:
        return _mk(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = _DMY_DATETIME_RE.match(s)
    if m:
        return _mk(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    m = _YMD_RE.match(s)
    if m:
        return _mk(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = _VN_PREFIX_DATE_RE.match(s) or _DMY_RE.match(s)
    if m:
        return _mk(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    return ""


_TEXT_DATE_RE = re.compile(r"ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})", re.I)
_TEXT_DATE_DMY_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/((?:19|20)\d{2})\b")


def extract_date_from_text(text: str, *, allow_dmy: bool = True) -> str:
    """Tìm ngày kiểu ``ngày 28 tháng 9 năm 2022`` (hoặc ``dd/mm/yyyy``) trong văn bản."""
    t = text or ""
    m = _TEXT_DATE_RE.search(t)
    if m:
        d = _mk(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        if d:
            return d
    if allow_dmy:
        for m in _TEXT_DATE_DMY_RE.finditer(t):
            d = _mk(int(m.group(3)), int(m.group(2)), int(m.group(1)))
            if d:
                return d
    return ""


# --------------------------------------------------------------------------- document numbers

_QD_TITLE_RE = re.compile(
    r"(?:Quyết\s+định|Quy\s+định|QĐ|Qð|Quy chế|Qui chế|Quy\s+chế)\s*(?:số|Số|so)?\s*[:.]?\s*"
    r"(\d{1,5}(?:[./]\d{1,5})?(?:\s*[/-]\s*[A-Za-zÀ-ỹ0-9_.]+)?)",
    re.I,
)
_GENERIC_NUM_RE = re.compile(
    r"(?:Quyết\s+định|Kế\s+hoạch|Thông\s+báo|Công\s+văn|Hướng\s+dẫn|Quy\s+định|Quy\s+chế|Qui\s+định|"
    r"Qui\s+chế|Nghị\s+định|Nghị\s+quyết|Chỉ\s+thị|Thông\s+tư|Quyết\s+định\s+ban\s+hành|"
    r"Kết\s+luận|Tờ\s+trình|Báo\s+cáo|Biên\s+bản|Văn\s+bản)\s*(?:số|Số)?\s*[:]?\s*"
    r"(\d{1,5}(?:\s*[/-]\s*[A-Za-zÀ-ỹ0-9_.]+)?)",
    re.I,
)
_SO_HIEU_RE = re.compile(
    r"\b(\d{1,5}(?:/\d{4})?/(?:Q[ĐDÐ]|QĐ|QD|Qð|TB|KH|HD|HD|CV|NQ|TTr|BC|CT|TT|NĐ|ND|VB)[A-Za-zÀ-ỹ0-9_.\-]*)",
    re.I,
)
_SO_HIEU_DH_RE = re.compile(
    r"\b(\d{1,5}(?:/\d{4})?\s*/\s*(?:Q[ĐDÐ]|TB|KH|HD|CV)\s*[-–]\s*(?:ĐHCNTT|DHCNTT|ĐHQG|DHQG)[A-Za-zÀ-ỹ0-9_.\-]*)",
    re.I,
)


def _clean_so_hieu(raw: str) -> str:
    s = collapse_ws(raw or "").strip(" .,;:-–—/")
    # bỏ khoảng trắng quanh dấu "/" và "-"
    s = re.sub(r"\s*/\s*", "/", s)
    s = re.sub(r"\s*-\s*", "-", s)
    s = s.replace("Qð", "QĐ").replace("QÐ", "QĐ")
    return s


def extract_so_quyet_dinh(title: str | None, text: str | None = None) -> str:
    """Trích số hiệu văn bản (vd ``790/QĐ-ĐHCNTT``, ``123/QD-DHCNTT``, ``69/2014``).

    Ưu tiên tìm trong *title*; nếu không có thì tìm trong ~1500 ký tự đầu của *text*.
    Trả về ``""`` nếu không tìm thấy.
    """
    for src, limit in ((title or "", None), (text or "", 1500)):
        t = src if limit is None else src[:limit]
        if not t:
            continue
        m = _SO_HIEU_DH_RE.search(t)
        if m:
            return _clean_so_hieu(m.group(1))
        m = _GENERIC_NUM_RE.search(t)
        if m:
            cand = _clean_so_hieu(m.group(1))
            if re.search(r"\d", cand) and len(cand) >= 2:
                return cand
        m = _SO_HIEU_RE.search(t)
        if m:
            cand = _clean_so_hieu(m.group(1))
            if re.search(r"[A-Za-zÀ-ỹ]", cand) and len(cand) >= 4:
                return cand
    return ""


# --------------------------------------------------------------------------- emoji / facebook cleanup

_EMOJI_RE = re.compile(
    "["
    "\U0001F000-\U0001FAFF"  # pictographs, emoticons, transport, symbols
    "\U00002600-\U000027BF"  # misc symbols & dingbats
    "\U0001F1E6-\U0001F1FF"  # flags
    "\U00002B00-\U00002BFF"  # arrows/stars
    "\U0000FE0F\U0000200D\U000020E3\U000024C2\U00003030\U0000303D\U00003297\U00003299"
    "\U00002190-\U000021FF\U00002300-\U000023FF"
    "]+"
)

FB_HASHTAG_NOISE = {
    "uit",
    "sinhvien",
    "sinhvienuit",
    "tuyensinh",
    "tuyensinhuit",
    "dhcntt",
    "dhqg",
    "dhqghcm",
    "uiters",
    "studyatuit",
    "xuhuong",
    "fyp",
    "foryou",
    "foryoupage",
    "trending",
    "tiktok",
    "reels",
    "viral",
    "uct",
    "uctuyensinh",
    "tuyensinh2026",
    "tuyensinh2025",
    "tuyensinh2024",
    "k2026",
    "k2025",
    "newyear",
}


def _fold_ascii(s: str) -> str:
    s = unicodedata.normalize("NFD", s)
    return "".join(c for c in s if unicodedata.category(c) != "Mn").replace("đ", "d").replace("Đ", "D").lower()


def strip_emoji_spam(text: str) -> str:
    """Giảm emoji thừa: chuỗi ≥ 2 emoji liền nhau → bỏ hẳn; emoji đơn lẻ giữ lại 1.

    Emoji đơn lẻ (vd 🌍 trong tiêu đề) mang nghĩa nên được giữ; chỉ chuỗi lặp
    (spam ``🎉🎉🎉``, ``✨️✨️✨️``) mới bị loại.
    """
    t = text or ""
    # chuỗi >= 2 emoji (kể cả cách nhau bởi khoảng trắng) -> bỏ cả chuỗi
    t = re.sub(r"(?:(?:" + _EMOJI_RE.pattern + r")[ \t]*){2,}", " ", t)
    t = _EMOJI_RE.sub(lambda m: m.group(0).strip(), t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t


_HASHTAG_TOKEN_RE = re.compile(r"(?<![\w/&])#([\wÀ-ỹ]+)")
_XEM_THEM_RE = re.compile(
    r"(?:\.{0,3}\s*)?(?:Xem\s+thêm|Xem\s+tiếp|See\s+more|See\s+translation|Xem\s+bản\s+dịch)\s*\.{0,3}\s*$",
    re.I,
)


def strip_hashtag_noise(text: str) -> str:
    """Loại hashtag rác (``#UIT``, ``#sinhvien``, ``#tuyensinh``...) và chuỗi hashtag ở cuối bài."""
    t = text or ""
    # chuỗi >= 2 hashtag liên tiếp (kể cả xuống dòng) ở bất kỳ đâu -> bỏ cả chuỗi
    t = re.sub(r"(?:#[^\s#]+[ \t]*){2,}", " ", t)
    # hashtag đơn lẻ nằm trong danh sách nhiễu
    def _repl(m: re.Match) -> str:
        tag = _fold_ascii(m.group(1))
        if tag in FB_HASHTAG_NOISE or re.fullmatch(r"(tuyensinh|sinhvien|uit|k)\d{4}", tag):
            return " "
        return m.group(0)

    t = _HASHTAG_TOKEN_RE.sub(_repl, t)
    return t


def clean_facebook_text(text: str) -> str:
    """Làm sạch caption Facebook: bỏ "Xem thêm"/"See more", hashtag rác, emoji thừa."""
    t = to_nfc(text or "")
    t = _XEM_THEM_RE.sub("", t.strip())
    t = re.sub(r"[ \t]*\n[ \t]*Xem thêm\s*$", "", t, flags=re.I)
    t = strip_hashtag_noise(t)
    t = strip_emoji_spam(t)
    # sau khi bỏ hashtag đầu dòng có thể còn dấu phân cách mồ côi ("| ", "• ", "- ") → dọn
    t = re.sub(r"(?m)^[ \t]*[|•·]\s*", "", t)
    t = re.sub(r"(?m)^[ \t]*[-–—]\s*$", "", t)
    t = normalize_text(t)
    return t


# --------------------------------------------------------------------------- token estimate


def estimate_tokens(text: str) -> int:
    """Ước lượng số token (bge-m3 / XLM-R) bằng heuristic không cần model.

    Calibrated trên văn bản tiếng Việt UIT: ~2.1–2.7 ký tự / token, ~1.8–2.4 token / từ.
    Công thức: ``max(len(words)*1.62 + dấu_câu*0.75, len(text)/3.0)`` (làm tròn lên).
    (Đối chiếu 751 chunk mẫu với tokenizer bge-m3 thực: ước lượng ≈ 1.4× token thực,
    tức thiên về an toàn – chunk không vượt 600 ước lượng thì thực tế ≤ ~430 token.)
    """
    t = text or ""
    if not t:
        return 0
    n_words = len(re.findall(r"\w+", t))
    n_punct = len(re.findall(r"[^\w\s]", t))
    per_word = n_words * 1.62 + n_punct * 0.75
    per_char = len(t) / 3.0
    return int(max(per_word, per_char) + 0.999)


# --------------------------------------------------------------------------- YAML front-matter

_FM_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.S)


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Tách YAML front-matter khỏi thân văn bản. Trả về ``(meta, body)``."""
    t = text or ""
    if t.startswith("\ufeff"):
        t = t[1:]
    m = _FM_RE.match(t)
    if not m:
        return {}, t
    try:
        meta = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError:
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    return meta, t[m.end():]


def dump_frontmatter(meta: dict[str, Any], body: str) -> str:
    """Ghép YAML front-matter + thân văn bản (giữ thứ tự khoá, UTF-8)."""
    clean = {k: v for k, v in meta.items() if v is not None}
    fm = yaml.safe_dump(clean, allow_unicode=True, sort_keys=False, default_flow_style=False).strip()
    return f"---\n{fm}\n---\n\n{(body or '').lstrip()}\n"


# --------------------------------------------------------------------------- HTML → Markdown (BeautifulSoup4)

_NOISE_TAGS = (
    "script", "style", "noscript", "iframe", "svg", "canvas", "form", "button", "input",
    "select", "textarea", "nav", "footer", "header", "aside", "template", "dialog",
    "menu", "figure",
)
_NOISE_SELECTORS = (
    "nav", "footer", "aside", "script", "style", "noscript", "iframe", "[role=navigation]",
    "[role=banner]", "[role=contentinfo]", "[role=complementary]", "[role=search]",
    ".breadcrumb", ".breadcrumbs", ".breadcrumb-item", ".sidebar", "#sidebar", ".side-bar",
    ".menu", ".navbar", ".nav", ".navigation", ".main-menu", ".footer", ".site-footer",
    ".header", ".site-header", ".topbar", ".top-bar", ".share", ".share-buttons",
    ".social-share", ".social-links", ".related", ".related-posts", ".ads", ".advertisement",
    ".cookie-banner", ".cookie-notice", ".pagination", ".pager", ".tabs", ".skip-link",
    ".sr-only", ".screen-reader-text", ".toolbar", ".admin-bar", ".print-only",
)


def html_to_markdown(html_str: str) -> str:
    """Chuyển HTML → Markdown sạch: bỏ nav/footer/script/style/sidebar/breadcrumb, giữ heading/list/bảng."""
    from bs4 import BeautifulSoup, NavigableString, Tag

    if not html_str or not html_str.strip():
        return ""
    soup = BeautifulSoup(html_str, "lxml")
    for sel in _NOISE_SELECTORS:
        try:
            for el in soup.select(sel):
                el.decompose()
        except Exception:  # pragma: no cover - selector lỗi trên html dị dạng
            continue
    for tag in soup.find_all(_NOISE_TAGS):
        tag.decompose()
    # bỏ comment, style inline
    from bs4 import Comment

    for c in soup.find_all(string=lambda s: isinstance(s, Comment)):
        c.extract()
    for tag in soup.find_all(style=True):
        del tag["style"]
    for tag in soup.find_all(attrs={"aria-hidden": "true"}):
        tag.decompose()

    # chọn vùng nội dung chính nếu có (ưu tiên <main>/<article>)
    root = soup.find("main") or soup.find("article") or soup.find(attrs={"role": "main"}) or soup.body or soup

    out: list[str] = []

    def _inline(node: Any) -> str:
        if isinstance(node, NavigableString):
            return collapse_ws(str(node))
        if not isinstance(node, Tag):
            return ""
        name = node.name.lower()
        if name == "br":
            return "\n"
        kids = "".join(_inline(c) for c in node.children)
        if name == "a":
            href = (node.get("href") or "").strip()
            txt = kids.strip()
            return txt  # giữ chữ, bỏ URL rác trong nội dung
        if name in ("strong", "b"):
            s = kids.strip()
            return f"**{s}**" if s else ""
        if name in ("em", "i"):
            s = kids.strip()
            return f"*{s}*" if s else ""
        if name == "code":
            s = kids.strip()
            return f"`{s}`" if s else ""
        return kids

    def _table_md(tbl: Tag) -> str:
        rows: list[list[str]] = []
        for tr in tbl.find_all("tr"):
            cells = tr.find_all(["th", "td"], recursive=False)
            if not cells:
                cells = tr.find_all(["th", "td"])
            row = [collapse_ws(_inline(c)).replace("|", "\\|") for c in cells]
            if any(row):
                rows.append(row)
        if not rows:
            return ""
        ncol = max(len(r) for r in rows)
        rows = [r + [""] * (ncol - len(r)) for r in rows]
        header = rows[0]
        body = rows[1:]
        lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * ncol) + "|"]
        for r in body:
            lines.append("| " + " | ".join(r) + " |")
        return "\n".join(lines)

    block_tags = {
        "h1", "h2", "h3", "h4", "h5", "h6", "p", "ul", "ol", "table", "blockquote",
        "pre", "div", "section", "article", "main", "dl", "dt", "dd", "hr",
    }

    def _walk(node: Any, depth: int = 0) -> None:
        if isinstance(node, NavigableString):
            s = collapse_ws(str(node))
            if s:
                out.append(s)
            return
        if not isinstance(node, Tag):
            return
        name = node.name.lower()
        if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            txt = collapse_ws(_inline(node))
            if txt:
                out.append(f"\n{'#' * int(name[1])} {txt}\n")
            return
        if name == "table":
            md = _table_md(node)
            if md:
                out.append("\n" + md + "\n")
            return
        if name in ("ul", "ol"):
            items: list[str] = []
            for li in node.find_all("li", recursive=False):
                txt = collapse_ws(_inline(li))
                if txt:
                    items.append(("- " if name == "ul" else "1. ") + txt)
            if items:
                out.append("\n" + "\n".join(items) + "\n")
            return
        if name == "blockquote":
            txt = collapse_ws(_inline(node))
            if txt:
                out.append("\n> " + txt + "\n")
            return
        if name == "pre":
            txt = node.get_text("\n", strip=False)
            if txt.strip():
                out.append("\n```\n" + txt.strip() + "\n```\n")
            return
        if name == "hr":
            out.append("\n---\n")
            return
        if name == "br":
            out.append("\n")
            return
        if name in block_tags:
            if name == "p":
                txt = collapse_ws(_inline(node))
                if txt:
                    out.append("\n" + txt + "\n")
                return
            for c in node.children:
                _walk(c, depth + 1)
            out.append("\n")
            return
        # inline container
        txt = collapse_ws(_inline(node))
        if txt:
            out.append(txt)

    for c in root.children:
        _walk(c)
    md = "".join(out)
    md = re.sub(r"[ \t]+\n", "\n", md)
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip()


def html_unescape(text: str) -> str:
    return html_lib.unescape(text or "")


# --------------------------------------------------------------------------- ids


def doc_id_for_url(source_url: str) -> str:
    """ID tài liệu ổn định (12 hex) từ ``source_url`` – dùng cho ``doc_id`` trong interim."""
    import hashlib

    return hashlib.sha1((source_url or "").strip().encode("utf-8")).hexdigest()[:12]


def make_section(
    text: str,
    *,
    section_id: str = "0",
    kind: str = "document",
    title: str = "",
    date: str = "",
    url: str = "",
    author: str = "",
    meta: dict | None = None,
    normalize: bool = True,
) -> dict:
    """Tạo 1 section theo hợp đồng interim (xem ``data_pipeline/INTERIM_CONTRACT.md``)."""
    t = normalize_text(text) if normalize else to_nfc(text or "")
    return {
        "section_id": str(section_id),
        "kind": kind,
        "title": collapse_ws(title or ""),
        "date": to_iso_date(date) if date else "",
        "url": (url or "").strip(),
        "author": collapse_ws(author or ""),
        "text": t,
        "meta": meta or {},
    }


__all__ = [
    "doc_id_for_url",
    "make_section",
    "to_nfc",
    "is_nfc",
    "normalize_text",
    "reflow_flattened_markdown",
    "collapse_ws",
    "to_iso_date",
    "extract_date_from_text",
    "extract_so_quyet_dinh",
    "strip_emoji_spam",
    "strip_hashtag_noise",
    "clean_facebook_text",
    "estimate_tokens",
    "parse_frontmatter",
    "dump_frontmatter",
    "html_to_markdown",
    "html_unescape",
]

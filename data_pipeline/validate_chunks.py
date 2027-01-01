"""Bước 3 – Validate ``data/processed/chunks.jsonl`` bằng Pydantic + in mẫu kiểm tra.

Việc script làm (``agents(MQ).md`` §4 Bước 3 – Kiểm thử bắt buộc):

1. Đọc từng dòng ``data/processed/chunks.jsonl``, validate 100% bằng ``shared.schema.Chunk``.
   Bất kỳ dòng nào sai schema → in lỗi chi tiết (dòng số, lỗi) và **exit 1 ngay**.
2. Kiểm tra bổ sung:
   * ``chunk_id`` không trùng lặp;
   * không còn ký tự NFD (Unicode chuẩn phải là NFC);
   * mỗi bảng Markdown trong chunk phải có dòng header + dòng phân cách ``|---|`` và mọi
     dòng bảng đều có cùng số cột (cảnh báo nếu lệch — dấu hiệu bảng bị vỡ);
   * chunk nằm trong ngưỡng token (cảnh báo nếu > ``CHUNK_MAX_TOKENS`` mà không phải bảng
     nguyên vẹn / Facebook > ngưỡng).
3. In thống kê tổng quan (số chunk, theo source_type, theo loại, phân bố token, số có bảng).
4. In **5 chunk mẫu** ra terminal để kiểm tra bằng mắt: bảo đảm có đủ
   (a) PDF có bảng, (b) quy chế theo Điều/Khoản, (c) bài Facebook, (d) web/điều khoản,
   (e) 1 chunk ngẫu nhiên — không bị cắt ngang câu hoặc vỡ bảng.

Chạy: ``python -m data_pipeline.validate_chunks [--samples 5] [--seed 42] [--quiet-samples]``
Exit code 0 nếu 100% hợp lệ; 1 nếu có lỗi schema/trùng id/NFD.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from shared import config
from shared.config import CHUNKS_PATH
from shared.schema import Chunk, is_nfc
from data_pipeline.parsers import normalize as nz

logger = logging.getLogger("data_pipeline.validate_chunks")

_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]*$")


# --------------------------------------------------------------------------- table integrity


def check_tables(text: str) -> list[str]:
    """Kiểm tra các bảng Markdown trong *text*; trả về danh sách lỗi (rỗng = OK)."""
    problems: list[str] = []
    lines = (text or "").split("\n")
    i = 0
    n = len(lines)
    while i < n:
        if lines[i].lstrip().startswith("|"):
            j = i
            while j < n and lines[j].lstrip().startswith("|"):
                j += 1
            block = lines[i:j]
            if len(block) >= 2 and _TABLE_SEP_RE.match(block[1]) and "-" in block[1]:
                ncols = len(re.split(r"(?<!\\)\|", block[0].strip())) - 2
                if ncols < 1:
                    problems.append(f"bảng tại dòng {i}: header không có cột (ncols={ncols})")
                for k in range(2, len(block)):
                    nc = len(re.split(r"(?<!\\)\|", block[k].strip())) - 2
                    if nc != ncols:
                        problems.append(
                            f"bảng tại dòng {i}: dòng {k} có {nc} cột ≠ header {ncols} cột → có thể bị vỡ bảng"
                        )
                        break
                # bảng bị cắt giữa chừng (dòng cuối không kết thúc bằng '|')
                if not block[-1].rstrip().endswith("|"):
                    problems.append(f"bảng tại dòng {i}: dòng cuối không đóng bằng '|' → bảng có thể bị cắt")
            else:
                # dòng bắt đầu bằng | nhưng không có separator → có thể là 1 dòng bảng lẻ
                if len(block) == 1 and block[0].count("|") < 2:
                    problems.append(f"dòng {i}: dòng bắt đầu '|' nhưng không phải bảng (chỉ 1 '|')")
            i = j
        else:
            i += 1
    return problems


# --------------------------------------------------------------------------- loading


def load_chunks(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Đọc file; trả về ``(raw_objects, schema_errors)``."""
    objs: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    if not path.exists():
        return [], [{"line": 0, "error": f"không tìm thấy {path}"}]
    with path.open("r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append({"line": ln, "error": f"JSON lỗi: {exc}"})
                continue
            if not isinstance(o, dict):
                errors.append({"line": ln, "error": f"không phải JSON object (type={type(o).__name__})"})
                continue
            o["__line__"] = ln
            objs.append(o)
    return objs, errors


def validate_all(path: Path) -> tuple[list[Chunk], dict[str, Any]]:
    """Validate 100% dòng; trả về ``(chunks, report)``. ``report['schema_errors']`` khác rỗng → fail."""
    objs, parse_errors = load_chunks(path)
    schema_errors: list[dict[str, Any]] = list(parse_errors)
    chunks: list[Chunk] = []
    seen_ids: dict[str, int] = {}
    dup_ids: list[dict[str, Any]] = []
    for o in objs:
        ln = o.pop("__line__", 0)
        try:
            c = Chunk.model_validate(o)
        except ValidationError as exc:
            schema_errors.append({"line": ln, "error": str(exc).replace("\n", " | ")[:600]})
            continue
        except Exception as exc:  # noqa: BLE001
            schema_errors.append({"line": ln, "error": f"{type(exc).__name__}: {exc}"})
            continue
        if c.chunk_id in seen_ids:
            dup_ids.append({"line": ln, "chunk_id": c.chunk_id, "first_line": seen_ids[c.chunk_id]})
        else:
            seen_ids[c.chunk_id] = ln
        chunks.append(c)

    # checks bổ sung (không fail schema nhưng ảnh hưởng chất lượng)
    nfd = 0
    table_problems: list[dict[str, Any]] = []
    over_max = 0
    empty_text = 0
    suspicious_end = 0
    for c in chunks:
        if not is_nfc(c.text) or not is_nfc(c.title):
            nfd += 1
        if not c.text.strip():
            empty_text += 1
        probs = check_tables(c.text)
        if probs:
            table_problems.append({"chunk_id": c.chunk_id, "title": c.title[:60], "problems": probs[:3]})
        tc = int(c.metadata.get("token_count") or nz.estimate_tokens(c.text))
        is_table_heavy = bool(c.metadata.get("has_table"))
        if tc > config.get_chunk_max_tokens() and not is_table_heavy and c.source_type != "facebook":
            over_max += 1
        # câu bị cắt giữa từ: kết thúc bằng chữ cái thường không có dấu câu (chỉ là cảnh báo nhẹ)
        if re.search(r"[A-Za-zÀ-ỹ0-9]$", c.text.rstrip()) and not re.search(r"[.!?:;…)»\"'”]$", c.text.rstrip()):
            suspicious_end += 1

    by_type = Counter(c.source_type for c in chunks)
    by_kind = Counter(str(c.metadata.get("section_kind") or "") for c in chunks)
    by_strategy = Counter()
    for c in chunks:
        if c.metadata.get("dieu") or c.metadata.get("chuong"):
            by_strategy["regulation"] += 1
        elif c.metadata.get("section_kind") in ("post", "video", "video_description", "video_transcript"):
            by_strategy[str(c.metadata.get("section_kind"))] += 1
        else:
            by_strategy["general"] += 1
    tokens = sorted(int(c.metadata.get("token_count") or nz.estimate_tokens(c.text)) for c in chunks)
    tok_stats: dict[str, Any] = {}
    if tokens:
        n = len(tokens)
        tok_stats = {
            "min": tokens[0],
            "p5": tokens[int(n * 0.05)],
            "p25": tokens[int(n * 0.25)],
            "p50": tokens[int(n * 0.50)],
            "p75": tokens[int(n * 0.75)],
            "p90": tokens[int(n * 0.90)],
            "p95": tokens[int(n * 0.95)],
            "p99": tokens[int(n * 0.99)],
            "max": tokens[-1],
            "mean": round(sum(tokens) / n, 1),
        }
    has_table = sum(1 for c in chunks if c.metadata.get("has_table"))
    report: dict[str, Any] = {
        "path": str(path),
        "total_lines_parsed": len(objs),
        "valid_chunks": len(chunks),
        "schema_errors": schema_errors,
        "duplicate_chunk_ids": dup_ids,
        "nfd_chunks": nfd,
        "empty_text_chunks": empty_text,
        "table_problems": table_problems,
        "chunks_with_table": has_table,
        "over_max_tokens_non_table": over_max,
        "suspicious_endings": suspicious_end,
        "by_source_type": dict(by_type),
        "by_section_kind": dict(by_kind),
        "by_strategy": dict(by_strategy),
        "token_stats": tok_stats,
        "total_chars": sum(len(c.text) for c in chunks),
    }
    report["ok"] = not schema_errors and not dup_ids and nfd == 0 and empty_text == 0
    return chunks, report


# --------------------------------------------------------------------------- samples


def _short(s: str, n: int) -> str:
    s = s.replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def pick_samples(chunks: list[Chunk], k: int = 5, seed: int = 42) -> list[tuple[str, Chunk]]:
    """Chọn *k* mẫu đa dạng: PDF có bảng, quy chế Điều/Khoản, Facebook, web, ngẫu nhiên."""
    rng = random.Random(seed)
    picked: list[tuple[str, Chunk]] = []
    used: set[str] = set()

    def take(label: str, pred, pool: list[Chunk] | None = None) -> bool:
        cands = [c for c in (pool if pool is not None else chunks) if c.chunk_id not in used and pred(c)]
        if not cands:
            return False
        c = rng.choice(cands)
        used.add(c.chunk_id)
        picked.append((label, c))
        return True

    taken = take(
        "PDF có bảng (has_table, source_type=pdf)",
        lambda c: c.source_type == "pdf" and bool(c.metadata.get("has_table")) and "|" in c.text,
    )
    take(
        "Quy chế theo Điều/Khoản (regulation)",
        lambda c: bool(c.metadata.get("dieu")) and (c.source_type in ("pdf", "web")),
    )
    take("Bài đăng Facebook (source_type=facebook, section_kind=post)", lambda c: c.source_type == "facebook")
    take(
        "Web / văn bản thường (source_type=web, document)",
        lambda c: c.source_type == "web" and (c.metadata.get("section_kind") == "document"),
    )
    take("Bài đăng / video mạng xã hội (post/video)", lambda c: c.metadata.get("section_kind") in ("post", "video"))
    take("Transcript / mô tả video (video_*)", lambda c: str(c.metadata.get("section_kind", "")).startswith("video_"))
    # bù cho đủ k bằng random
    pool = [c for c in chunks if c.chunk_id not in used]
    rng.shuffle(pool)
    while len(picked) < k and pool:
        picked.append(("Ngẫu nhiên", pool.pop()))
    return picked[: max(k, len(picked))] if k <= 5 else picked


def print_sample(idx: int, label: str, c: Chunk, *, max_chars: int = 2400) -> None:
    line = "=" * 100
    print(line)
    print(f"MẪU {idx} — {label}")
    print(f"  chunk_id     : {c.chunk_id}")
    print(f"  source_type  : {c.source_type}   category: {c.category!r}")
    print(f"  title        : {c.title}")
    print(f"  published    : {c.published_date!r}   source_url: {c.source_url}")
    md = {k: v for k, v in c.metadata.items() if k not in ("content_hash",)}
    print(f"  metadata     : {json.dumps(md, ensure_ascii=False)[:500]}")
    print(f"  chars/chars  : {len(c.text)} ký tự | token_count={c.metadata.get('token_count')}")
    print("-" * 100)
    t = c.text
    if len(t) > max_chars:
        print(t[:max_chars])
        print(f"... [rút gọn {len(t) - max_chars} ký tự – tổng {len(t)}]")
    else:
        print(t)
    print()


def run(path: Path | None = None, *, samples: int = 5, seed: int = 42, show_samples: bool = True) -> dict[str, Any]:
    path = Path(path or CHUNKS_PATH)
    chunks, report = validate_all(path)
    if not report["ok"]:
        return report
    if show_samples and chunks:
        picked = pick_samples(chunks, k=5, seed=seed)
        print("\n" + "#" * 100)
        print(f"# {len(picked)} MẪU KIỂM TRA (seed={seed}) – kiểm tra bằng mắt: không vỡ bảng / cắt ngang câu")
        print("#" * 100)
        for i, (label, c) in enumerate(picked, 1):
            print_sample(i, label, c)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate chunks.jsonl bằng Pydantic + in mẫu")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quiet-samples", action="store_true")
    ap.add_argument("--path", type=str, default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, config.get_log_level(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        stream=sys.stderr,
    )
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass
    path = Path(args.path) if args.path else None
    report = run(path, samples=args.samples, seed=args.seed, show_samples=not args.quiet_samples)
    printable = {
        k: v
        for k, v in report.items()
        if k not in ("schema_errors", "duplicate_chunk_ids", "table_problems")
    }
    print("\n" + "=" * 100)
    print("KẾT QUẢ VALIDATE")
    print(json.dumps(printable, ensure_ascii=False, indent=2))
    if report["schema_errors"]:
        print(f"\nSCHEMA ERRORS ({len(report['schema_errors'])}) – FAIL:")
        for e in report["schema_errors"][:50]:
            print(f"  line {e.get('line')}: {e.get('error')[:500]}")
    if report["duplicate_chunk_ids"]:
        print(f"\nDUPLICATE chunk_id ({len(report['duplicate_chunk_ids'])}) – FAIL:")
        for e in report["duplicate_chunk_ids"][:20]:
            print(f"  line {e['line']}: {e['chunk_id']} (đã có ở dòng {e['first_line']})")
    if report["table_problems"]:
        print(f"\nCẢNH BÁO bảng ({len(report['table_problems'])}) – không fail schema nhưng cần xem:")
        for e in report["table_problems"][:20]:
            print(f"  {e['chunk_id']} | {e['title']} | {e['problems']}")
    print("\n" + ("✅ PASS – 100% chunk hợp lệ." if report["ok"] else "❌ FAIL – xem lỗi ở trên."))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

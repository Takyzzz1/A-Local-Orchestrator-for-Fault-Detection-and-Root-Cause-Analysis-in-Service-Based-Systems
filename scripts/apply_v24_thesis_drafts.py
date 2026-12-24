"""Apply the approved v24 chapter and introduction drafts to thesis sources."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
THESIS = ROOT / "docs" / "thesis_src"


def format_chapter(text: str) -> str:
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    table_count = 0
    image_count = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if line.startswith("CHƯƠNG 2."):
            out.append("# " + line)
            i += 1
            continue
        if re.match(r"^2\.\d+\.\d+\.", line):
            out.append("### " + line)
            i += 1
            continue
        if re.match(r"^2\.\d+\.", line):
            out.append("## " + line)
            i += 1
            continue
        if re.match(r"^Bảng 2\.\d+\.", line):
            out.append("@T " + line)
            table_count += 1
            i += 1
            rows: list[str] = []
            while i < len(lines) and "\t" in lines[i]:
                cells = [cell.strip() for cell in lines[i].split("\t")]
                rows.append("| " + " | ".join(cells) + " |")
                i += 1
            if len(rows) < 2:
                raise ValueError(f"Table at line {i} has fewer than two rows")
            out.extend([rows[0], "|" + "|".join(["---"] * len(rows[0].strip("|").split("|"))) + "|"])
            out.extend(rows[1:])
            out.append("")
            continue
        if line.startswith("@IMG ") and "|" not in line:
            if i + 1 >= len(lines) or not lines[i + 1].startswith("Hình 2."):
                raise ValueError(f"Missing figure caption after {line}")
            filename = line[5:].strip()
            caption = lines[i + 1].strip()
            out.append(f"@IMG {filename} | 16 | {caption}")
            image_count += 1
            i += 2
            continue
        out.append(line)
        i += 1

    result = "\n".join(out).strip() + "\n"
    if table_count != 7 or image_count != 3:
        raise ValueError(f"Expected 7 tables and 3 figures, got {table_count} tables and {image_count} figures")
    return result


def replace_intro_sections(current: str, draft: str) -> str:
    draft_lines = draft.splitlines()
    try:
        split = next(i for i, line in enumerate(draft_lines) if line.startswith("5. "))
    except StopIteration as exc:
        raise ValueError("Approved introduction draft is missing section 5") from exc
    sec3 = ["## " + draft_lines[0], *draft_lines[1:split]]
    sec5 = ["## " + draft_lines[split], *draft_lines[split + 1:]]
    lines = current.splitlines()
    i3 = next(i for i, line in enumerate(lines) if line.startswith("## 3. "))
    i4 = next(i for i, line in enumerate(lines) if line.startswith("## 4. "))
    i5 = next(i for i, line in enumerate(lines) if line.startswith("## 5. "))
    i6 = next(i for i, line in enumerate(lines) if line.startswith("## 6. "))
    if not (i3 < i4 < i5 < i6):
        raise ValueError("Introduction section order is not 3, 4, 5, 6")
    result = lines[:i3] + sec3 + [""] + lines[i4:i5] + [""] + sec5 + [""] + lines[i6:]
    return "\n".join(result).strip() + "\n"


def write_appendix() -> None:
    data_dir = ROOT / "data" / "final_v1"
    freeze = ROOT / "experiments" / "logrca-product-freeze-20261209" / "FREEZE.json"
    files = [
        (data_dir / "train.parquet", "train.parquet"),
        (data_dir / "validate.parquet", "validate.parquet"),
        (data_dir / "cases_index.parquet", "cases_index.parquet"),
        (freeze, "experiments/logrca-product-freeze-20261209/FREEZE.json"),
    ]
    rows = []
    expected = {"train.parquet": 8820, "validate.parquet": 1470, "cases_index.parquet": 735}
    for path, label in files:
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.suffix == ".parquet":
            count = pq.ParquetFile(path).metadata.num_rows
            if count != expected[path.name]:
                raise ValueError(f"Unexpected row count for {path.name}: {count}")
            count_label = f"{count:,}".replace(",", ".")
        else:
            count = len(path.read_text(encoding="utf-8").splitlines())
            count_label = f"{count} dòng JSON (1 manifest)"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(f"| `{label}` | {count_label} | `{digest}` |")

    appendix = [
        "# PHỤ LỤC",
        "",
        "## A. Mã băm dữ liệu và cấu hình đã khóa",
        "",
        "Các mã băm SHA-256 được tính trên byte của từng tệp. Số dòng Parquet là số bản ghi; với FREEZE.json, bảng ghi số dòng vật lý và số manifest JSON.",
        "",
        "@T Bảng PL.1. Số bản ghi và mã băm SHA-256",
        "| Tệp | Số dòng | SHA-256 |",
        "|---|---:|---|",
        *rows,
        "",
    ]
    (THESIS / "08_phuluc.txt").write_text("\n".join(appendix), encoding="utf-8")


def main() -> None:
    ch2_path = THESIS / "03_ch2.txt"
    ch2_draft = THESIS / "drafts" / "draft_ch2_v24.txt"
    intro_path = THESIS / "01_modau.txt"
    intro_draft = THESIS / "drafts" / "draft_modau_3_5_v24.txt"
    ch2_path.write_text(format_chapter(ch2_draft.read_text(encoding="utf-8")), encoding="utf-8")
    intro_path.write_text(
        replace_intro_sections(intro_path.read_text(encoding="utf-8"), intro_draft.read_text(encoding="utf-8")),
        encoding="utf-8",
    )
    write_appendix()
    print("Updated 03_ch2.txt, sections 3 and 5 of 01_modau.txt, and 08_phuluc.txt")


if __name__ == "__main__":
    main()

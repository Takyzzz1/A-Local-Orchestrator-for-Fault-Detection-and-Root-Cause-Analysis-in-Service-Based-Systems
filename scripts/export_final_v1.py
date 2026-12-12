"""Export the frozen RCAEval v1 outer/nested split membership tables.

This script reads existing split and case metadata only. It never opens telemetry
tables, rewrites labels, or changes any freeze/split source.
"""
from __future__ import annotations

import csv
import hashlib
import hmac
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "final_v1"
REG = ROOT / "runs" / "rcaeval-v2" / "lofo-registration"
PHASE = ROOT / "runs" / "rcaeval-v2" / "gnn12-phaseA"
FREEZE_DIR = ROOT / "experiments" / "logrca-product-freeze-20261209"
META_INVENTORY = REG / "INPUTS_SHA256.json"

SEEDS = (1305, 1306, 1307)
TASKS = ("fault", "root")
OUTER_FIELDS = ("case_id", "system", "fault", "root", "benchmark", "axis",
                "fold_id", "fold_fault", "fold_system", "role_in_fold",
                "inner_split", "crossfit_fold")
INDEX_FIELDS = ("case_id", "system", "fault", "root", "benchmark",
                "val_fold_fault", "val_fold_system")
OUTER_SCHEMA = pa.schema([
    ("case_id", pa.string()), ("system", pa.string()), ("fault", pa.string()),
    ("root", pa.string()), ("benchmark", pa.string()), ("axis", pa.string()),
    ("fold_id", pa.string()), ("fold_fault", pa.string()),
    ("fold_system", pa.string()), ("role_in_fold", pa.string()),
    ("inner_split", pa.string()), ("crossfit_fold", pa.int8()),
])
INDEX_SCHEMA = pa.schema([
    ("case_id", pa.string()), ("system", pa.string()), ("fault", pa.string()),
    ("root", pa.string()), ("benchmark", pa.string()),
    ("val_fold_fault", pa.string()), ("val_fold_system", pa.string()),
])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path: Path, expected: str, what: str) -> None:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {what}: expected {expected}, got {actual}")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def opaque(key: bytes, case_id: str) -> str:
    return hmac.digest(key, case_id.encode("utf-8"), "sha256").hex()[:24]


def write_parquet(path: Path, rows: list[dict], schema: pa.Schema) -> None:
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, path, compression="zstd", version="2.6")


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing export directory: {OUT}")

    freeze_path = FREEZE_DIR / "FREEZE.json"
    freeze_sha = (FREEZE_DIR / "FREEZE.sha256").read_text(encoding="ascii").strip()
    verify(freeze_path, freeze_sha, "FREEZE v1")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if freeze.get("independent_evaluation", {}).get("overlap_with_refit") != 735:
        raise ValueError("FREEZE v1 does not record the expected 735/735 overlap")

    prereg = json.loads((REG / "PREREGISTERED_LOFO.json").read_text(encoding="utf-8"))
    split_csv = REG / "SPLITS.csv"
    verify(split_csv, prereg["splits_sha256"], "registered outer split")
    inv_path = REG / "INPUTS_SHA256.json"
    verify(inv_path, prereg["inputs_sha256"], "registered metadata input inventory")
    inventory = json.loads(inv_path.read_text(encoding="utf-8"))

    nested_path = PHASE / "SPLITS.json"
    nested_sha = (PHASE / "SPLITS.sha256").read_text(encoding="ascii").strip()
    verify(nested_path, nested_sha, "saved nested split used by FREEZE v1")
    nested_doc = json.loads(nested_path.read_text(encoding="utf-8"))
    if nested_doc.get("splitter") != "GroupShuffleSplit, one validation split per outer dev, 20% of repeat groups":
        raise ValueError("Unexpected nested splitter description")

    # Verify and read only the compact case metadata files; do not open telemetry.
    cases: dict[str, dict] = {}
    metadata_hashes: dict[str, str] = {}
    for path in sorted((ROOT / "runs" / "rcaeval-v2").glob("parquet-RE*/validation.json")):
        rel = path.relative_to(ROOT / "runs" / "rcaeval-v2").as_posix()
        expected = inventory.get(rel)
        if expected is None:
            raise ValueError(f"Metadata input absent from locked inventory: {rel}")
        verify(path, expected, rel)
        metadata_hashes[rel] = expected
        for case in json.loads(path.read_text(encoding="utf-8"))["cases"]:
            case_id = case["case_id"]
            if case_id in cases:
                raise ValueError(f"Duplicate case metadata: {case_id}")
            if not case.get("root_service"):
                raise ValueError(f"Missing root label in metadata: {case_id}")
            cases[case_id] = {
                "case_id": case_id,
                "system": case["system"],
                "fault": case["fault_type"],
                "root": case["root_service"],
                "benchmark": case["dataset"],
            }
    if len(cases) != 735:
        raise ValueError(f"Expected 735 unique metadata cases, found {len(cases)}")

    key = (ROOT / "runs" / "rcaeval-v2" / "phase1-temporal" / "scorer-key").read_bytes()
    opaque_to_raw = {
        hmac.digest(key, case_id.encode("utf-8"), "sha256").hex()[:24]: case_id
        for case_id in cases
    }
    if len(opaque_to_raw) != 735:
        raise ValueError("Opaque identifier mapping is not one-to-one")

    outer_rows = read_csv(split_csv)
    if len(outer_rows) != 10290:
        raise ValueError(f"Expected 10,290 registered outer membership rows, got {len(outer_rows)}")
    outer_folds = sorted({(r["axis"], r["held_family"]) for r in outer_rows})
    if len(outer_folds) != 14:
        raise ValueError(f"Expected 14 outer folds, found {len(outer_folds)}")

    nested_folds = {(f["axis"], f["outer"]): f for f in nested_doc["folds"]}
    if set(nested_folds) != set(outer_folds):
        raise ValueError("Nested and outer fold rosters differ")

    train_rows: list[dict] = []
    validate_rows: list[dict] = []
    nested_counts: dict[tuple[str, str], tuple[int, int, int, int]] = {}
    example_fit = None

    for source_axis, held in outer_folds:
        axis = "system" if source_axis == "system" else "fault"
        outer_train_raw = {r["case_id"] for r in outer_rows
                           if r["axis"] == source_axis and r["held_family"] == held and r["partition"] == "train"}
        outer_val_raw = {r["case_id"] for r in outer_rows
                         if r["axis"] == source_axis and r["held_family"] == held and r["partition"] == "holdout"}
        if outer_train_raw & outer_val_raw or outer_train_raw | outer_val_raw != set(cases):
            raise ValueError(f"Outer train/validation partition invalid: {source_axis}/{held}")
        for case_id in outer_val_raw:
            item = cases[case_id]
            expected = item["system"] if source_axis == "system" else item["fault"]
            if expected != held:
                raise ValueError(f"Held-family mismatch: {case_id} vs {source_axis}/{held}")

        nested = nested_folds[(source_axis, held)]
        fit_hashes, val_hashes = set(nested["fit"]), set(nested["val"])
        try:
            fit_raw = {opaque_to_raw[v] for v in fit_hashes}
            val_raw = {opaque_to_raw[v] for v in val_hashes}
        except KeyError as exc:
            raise ValueError(f"Nested split references unknown case hash: {exc}") from exc
        if fit_raw & val_raw or fit_raw | val_raw != outer_train_raw:
            raise ValueError(f"Nested fit/val does not partition outer train: {source_axis}/{held}")

        # CAL provenance records exact GroupKFold(2) validation membership. The
        # order is base-OOF block major, then GroupKFold fold index (0, 1).
        crossfit_by_seed: dict[int, dict[str, int]] = {}
        for seed in SEEDS:
            seed_maps: dict[str, dict[str, int]] = {}
            for task in TASKS:
                cal_path = FREEZE_DIR / f"CAL-rcaeval-{task}-{source_axis}-{held}-{seed}.json"
                cal_sidecar = cal_path.with_suffix(".sha256")
                expected_cal = cal_sidecar.read_text(encoding="ascii").strip()
                verify(cal_path, expected_cal, cal_path.name)
                cal = json.loads(cal_path.read_text(encoding="utf-8"))
                base_path = ROOT / "experiments" / "logrca-base-dense-20261209" / f"BASE-rcaeval-{task}-{source_axis}-{held}-{seed}.json"
                fusion_path = ROOT / "experiments" / "logrca-fusion-dense-20261209" / f"FUSION-rcaeval-{task}-{source_axis}-{held}-{seed}.json"
                if sha256(base_path) != cal["base_sha256"] or sha256(fusion_path) != cal["fusion_sha256"]:
                    raise ValueError(f"CAL source hash mismatch: {task}/{source_axis}/{held}/{seed}")
                assignment: dict[str, int] = {}
                provenance = cal.get("provenance", [])
                if len(provenance) != 4:
                    raise ValueError(f"Expected four saved cross-fit provenance blocks: {cal_path.name}")
                for i, entry in enumerate(provenance):
                    fold_no = i % 2
                    for case_hash in entry["predicted"]:
                        if case_hash in assignment:
                            raise ValueError(f"Overlapping cross-fit validation memberships: {case_hash}")
                        assignment[case_hash] = fold_no
                if set(assignment) != fit_hashes:
                    raise ValueError(f"Cross-fit does not cover exactly saved fit cases: {cal_path.name}")
                seed_maps[task] = assignment
            if seed_maps["fault"] != seed_maps["root"]:
                raise ValueError(f"GNN1/GNN2 cross-fit assignments differ: {source_axis}/{held}/{seed}")
            crossfit_by_seed[seed] = seed_maps["root"]
        reference = crossfit_by_seed[SEEDS[0]]
        for seed in SEEDS[1:]:
            if crossfit_by_seed[seed] != reference:
                raise ValueError(f"Cross-fit assignment differs by seed: {source_axis}/{held}/{seed}")
        cf0 = {opaque_to_raw[c] for c, fold_no in reference.items() if fold_no == 0}
        cf1 = {opaque_to_raw[c] for c, fold_no in reference.items() if fold_no == 1}
        if cf0 & cf1 or cf0 | cf1 != fit_raw:
            raise ValueError(f"Cross-fit rounds fail partition checks: {source_axis}/{held}")

        nested_counts[(axis, held)] = (len(outer_train_raw), len(fit_raw), len(val_raw), len(outer_val_raw))
        for case_id in sorted(outer_train_raw):
            item = cases[case_id]
            is_fit = case_id in fit_raw
            row = {
                **item,
                "axis": axis,
                "fold_id": held,
                "fold_fault": held if axis == "fault" else None,
                "fold_system": held if axis == "system" else None,
                "role_in_fold": "fit",
                "inner_split": "fit" if is_fit else "val",
                "crossfit_fold": reference[opaque(key, case_id)] if is_fit else None,
            }
            train_rows.append(row)
            if axis == "system" and held == "OB" and is_fit and example_fit is None:
                example_fit = row
        for case_id in sorted(outer_val_raw):
            item = cases[case_id]
            validate_rows.append({
                **item,
                "axis": axis,
                "fold_id": held,
                "fold_fault": held if axis == "fault" else None,
                "fold_system": held if axis == "system" else None,
                "role_in_fold": "val",
                "inner_split": None,
                "crossfit_fold": None,
            })

    case_index: list[dict] = []
    val_fault = {}
    val_system = {}
    for r in outer_rows:
        if r["partition"] == "holdout":
            target = val_system if r["axis"] == "system" else val_fault
            if r["case_id"] in target:
                raise ValueError(f"Case is outer validation more than once on axis {r['axis']}: {r['case_id']}")
            target[r["case_id"]] = r["held_family"]
    for case_id, item in sorted(cases.items()):
        if case_id not in val_fault or case_id not in val_system:
            raise ValueError(f"Missing outer validation fold index for {case_id}")
        case_index.append({**item, "val_fold_fault": val_fault[case_id], "val_fold_system": val_system[case_id]})

    if (len(train_rows), len(validate_rows), len(case_index)) != (8820, 1470, 735):
        raise ValueError(f"Unexpected output row counts: {len(train_rows)}, {len(validate_rows)}, {len(case_index)}")
    for (axis, held), (outer_n, fit_n, val_n, held_n) in nested_counts.items():
        if fit_n + val_n != outer_n:
            raise ValueError(f"Nested count mismatch in {axis}/{held}")
    if example_fit is None:
        raise ValueError("Could not choose the requested system=OB example")

    OUT.mkdir(parents=True)
    train_path = OUT / "train.parquet"
    validate_path = OUT / "validate.parquet"
    index_path = OUT / "cases_index.parquet"
    write_parquet(train_path, train_rows, OUTER_SCHEMA)
    write_parquet(validate_path, validate_rows, OUTER_SCHEMA)
    write_parquet(index_path, case_index, INDEX_SCHEMA)

    # Read-back integrity checks on generated files.
    train_back = pq.read_table(train_path).to_pylist()
    val_back = pq.read_table(validate_path).to_pylist()
    index_back = pq.read_table(index_path).to_pylist()
    if len(train_back) != 8820 or len(val_back) != 1470 or len(index_back) != 735:
        raise ValueError("Parquet read-back row count mismatch")
    for ax, held in outer_folds:
        a = "system" if ax == "system" else "fault"
        scoped = [r for r in train_back if r["axis"] == a and r["fold_id"] == held]
        fit_rows = [r for r in scoped if r["inner_split"] == "fit"]
        nested_val_rows = [r for r in scoped if r["inner_split"] == "val"]
        if set(r["case_id"] for fitr in fit_rows for r in [fitr]) & set(r["case_id"] for r in nested_val_rows):
            raise ValueError(f"Nested fit/val overlap after write: {a}/{held}")
        if any(r["crossfit_fold"] not in (0, 1) for r in fit_rows):
            raise ValueError(f"A fit row lacks a valid crossfit fold: {a}/{held}")
        if any(r["crossfit_fold"] is not None for r in nested_val_rows):
            raise ValueError(f"Nested val row has a crossfit fold: {a}/{held}")
        cf_sets = [{r["case_id"] for r in fit_rows if r["crossfit_fold"] == n} for n in (0, 1)]
        if cf_sets[0] & cf_sets[1] or cf_sets[0] | cf_sets[1] != {r["case_id"] for r in fit_rows}:
            raise ValueError(f"Cross-fit partitions fail after write: {a}/{held}")

    hashes = {p.name: sha256(p) for p in (train_path, validate_path, index_path)}
    example = example_fit
    system_ob_counts = nested_counts[("system", "OB")]
    readme = f"""# RCAEval v1: danh m?c ph?n t?p development

Th? m?c n?y ch?a metadata ph?n t?p cho **735 ca RCAEval d?ng trong development**, kh?ng ch?a telemetry. C?t `root` v? metadata ca ???c ch?p t? danh m?c ca ?? ki?m ch?ng. Kh?ng s?a nh?n, t?p split ngu?n hay FREEZE v1.

## Ph?m vi v? tr?ng th?i t?p ki?m tra

RCAEval v1 **kh?ng c? t?p ki?m tra ??c l?p**. Danh m?c t?ng ???c g?i l? holdout ?? b? h?y v? tr?ng **735/735** ID v?i development. C?c fold validation d??i ??y kh?ng ph?i t?p ki?m tra ??c l?p. T?p ki?m tra ??c l?p d? ki?n s? l? `data/final/test.parquet`, t?o sau t? Hotel Reservation v? Social Network.

## S? ?? chia ba t?ng

```text
735 ca RCAEval
  ?? T?ng 1: 14 fold ngo?i (3 gi? l?i h? th?ng + 11 gi? l?i lo?i l?i)
       ?? validate.parquet: ca thu?c nh?m ???c gi? l?i trong fold
       ?? c?c ca c?n l?i ? train.parquet
            ?? T?ng 2: split l?ng ?? l?u, d?ng trong FREEZE v1
                 ?? inner_split=fit: h?c m? h?nh n?n v? t?o ?i?m OOF
                 ?? inner_split=val: validation l?ng; kh?ng h?c T ho?c ?*
                      ?? T?ng 3, ch? tr?n inner fit: P1 GroupKFold(2)
                           ?? crossfit_fold=0: val ? l??t 0, fit ? l??t 1
                           ?? crossfit_fold=1: val ? l??t 1, fit ? l??t 0
```

V? d? fold gi? l?i h? th?ng `OB`: ph?n train ngo?i c? **{system_ob_counts[0]}** ca c?a SS v? TT. Split l?ng ?? l?u chia th?nh **{system_ob_counts[1]} fit + {system_ob_counts[2]} val**; **{system_ob_counts[3]}** ca OB n?m trong validation ngo?i. M?t ca fit c? th? l? `{example['case_id']}` (h? th?ng {example['system']}, l?i `{example['fault']}`, g?c `{example['root']}`): `inner_split=fit`, `crossfit_fold={example['crossfit_fold']}`. Ca n?y l? nh?m validation ? l??t cross-fit P1 ?? v? n?m trong nh?m h?c meta ? l??t c?n l?i. Hai l??t ?? l?u kh?ng giao nhau v? ph? to?n b? inner-fit.

`axis` nh?n `system` ho?c `fault`; `fold_id` l? nh?m ???c gi? l?i. `fold_system` ch? c? gi? tr? ? fold h? th?ng, c?n `fold_fault` ch? c? gi? tr? ? fold lo?i l?i. `role_in_fold` l? vai tr? ? t?ng ngo?i: `fit` ngh?a l? ca kh?ng thu?c nh?m gi? l?i; `val` ngh?a l? ca thu?c nh?m gi? l?i. V? v?y, m?t ca c? th? mang `role_in_fold=fit` nh?ng `inner_split=val`.

M?i d?ng l? m?t membership c?a ca trong m?t fold n?n `case_id` l?p l?i gi?a c?c fold. S? d?ng: `train.parquet` {len(train_back)}; `validate.parquet` {len(val_back)}; `cases_index.parquet` c? {len(index_back)} ca duy nh?t. Hai b?ng membership ngo?i c? t?ng {len(train_back)+len(val_back)} = 735 ? 14 d?ng. M?i ca xu?t hi?n validation ??ng m?t l?n tr?n t?ng tr?c.

## M?i t?ng d?ng ?? h?c vi?c g?? (??i chi?u m? FREEZE v1)

- `scripts/train_base_models.py` ??c split ?? l?u t?i `runs/rcaeval-v2/gnn12-phaseA/SPLITS.json`. M? h?nh n?n GATv2, MLP v? ngu?n RF ???c fit tr?n c?c ca `inner_split=fit`; d? ?o?n ? `inner_split=val` d?ng ?? validation l?ng.
- `scripts/run_prompt_b.py` h?c tr?ng s? fusion P1 t? ?i?m OOF v? nh?n c?a ph?n inner-fit, r?i ?p d?ng tr?ng s? ?? l?n d? ?o?n validation l?ng.
- `scripts/run_prompt_c.py::oof_p1` t?o ?i?m P1 OOF trong ph?n inner-fit. M?i block OOF n?n ???c chia b?ng `GroupKFold(2)`; tr?ng s? P1 t?m th?i c?a t?ng l??t h?c tr?n nh?m meta-fit v? sinh ?i?m cho nh?m ???c gi? ra. `CAL-*.json` l?u provenance c?c nh?m n?y; `crossfit_fold` ghi ??ng l??t ?? l?u. Ph?n nh?m kh?p gi?a ba seed v? c?c artifact GNN1/GNN2.
- `scripts/run_prompt_c.py::temperature` fit T t? ?i?m P1 OOF v? nh?n t??ng ?ng trong inner-fit. `scripts/run_prompt_c.py::threshold` ch?n ?* t? ?? tin c?y v? k?t qu? ??ng/sai c?a ch?nh c?c ca inner-fit OOF ??, v?i m?c ti?u ?? ??ng ?t nh?t 0,70 tr?n ph?n ???c tr? l?i. T v? ?* kh?ng d?ng inner-val hay validation ngo?i.
- Ca validation ngo?i l? nh?m ???c gi? l?i theo split ??ng k?; ch?ng ch? d?ng cho b?o c?o ki?m ??nh ch?o development. Danh m?c b? h?y kh?ng ???c ??c nh? m?t t?p ki?m tra ??c l?p.

## Ngu?n v? m? b?m

| ??u v?o | SHA-256 |
|---|---|
| FREEZE v1 (`experiments/logrca-product-freeze-20261209/FREEZE.json`) | `{freeze_sha}` |
| Membership ngo?i (`runs/rcaeval-v2/lofo-registration/SPLITS.csv`) | `{sha256(split_csv)}` |
| Split l?ng ?? l?u (`runs/rcaeval-v2/gnn12-phaseA/SPLITS.json`) | `{nested_sha}` |
| Inventory metadata ?? ??ng k? (`runs/rcaeval-v2/lofo-registration/INPUTS_SHA256.json`) | `{sha256(inv_path)}` |

C? ch?n t?p metadata `validation.json` ?? ???c ??i chi?u v?i inventory tr??c khi xu?t. Checksum CAL v? hash ngu?n base/fusion ?? ???c x?c minh cho m?i fold, nhi?m v? v? seed. Ph?n nh?m cross-fit ???c ??c t? provenance ?? l?u, kh?ng t?nh l?i.

| T?p | S? d?ng | SHA-256 |
|---|---:|---|
| `train.parquet` | {len(train_back)} | `{hashes['train.parquet']}` |
| `validate.parquet` | {len(val_back)} | `{hashes['validate.parquet']}` |
| `cases_index.parquet` | {len(index_back)} | `{hashes['cases_index.parquet']}` |

`cases_index.parquet` c? m?t d?ng cho m?i ca, k?m `val_fold_fault` v? `val_fold_system`: fold ngo?i m? ca ?? ???c gi? l?i ?? validation.
"""
    # Replaced the legacy template above, which had lost Vietnamese accents.
    # Keep this UTF-8 template authoritative for future metadata-only exports.
    readme = f"""# RCAEval v1: metadata chia development

Thư mục này chứa metadata chia tập cho **735 ca RCAEval** dùng trong development. Không chứa metric, log, trace hay dữ liệu telemetry. Danh mục kiểm tra độc lập dự kiến trùng **735/735 ID** với development nên đã bị hủy; hiện chưa có tập kiểm tra độc lập RCAEval.

## Các tệp

- `train.parquet`: membership theo outer fold và trục. `inner_split` là `fit` hoặc `val` theo nested split đã lưu. Với dòng `fit`, `crossfit_fold` là lượt GroupKFold 0 hoặc 1 đã dùng trong pipeline; với dòng `val`, trường này là NULL.
- `validate.parquet`: ca thuộc val ngoài, có trục `fault` hoặc `system` và `fold_id`.
- `cases_index.parquet`: một dòng cho mỗi ca, gồm hệ thống, họ lỗi, dịch vụ gốc và fold val ngoài trên mỗi trục.

## Ví dụ ba tầng: fold giữ riêng Online Boutique

1. **Outer split:** 735 ca gồm 245 ca Online Boutique trong val ngoài và 490 ca Sock Shop + Train Ticket trong train ngoài.
2. **Nested split đã lưu:** 490 ca train ngoài được chia thành 396 ca `fit` và 94 ca `val`. Nhóm này được đọc từ provenance đã lưu, không tính lại hay tự gán.
3. **Cross-fit:** GroupKFold(2) chỉ áp dụng trên 396 ca inner-fit. Mỗi ca fit là val OOF đúng một lượt và fit ở lượt còn lại. Inner-val 94 ca có `crossfit_fold = NULL`.

Theo mã và giao thức đã lưu, mô hình nền GATv2, MLP và RF được fit trên `inner_split=fit`; dự đoán `inner_split=val` dùng cho nested validation. Trọng số P1 học từ logit OOF của các mô hình nền và nhãn trong inner-fit. Để hiệu chỉnh, `run_prompt_c.py::oof_p1` tiếp tục cross-fit tầng P1: mô hình P1 tạm thời học trên phần meta-fit và tạo điểm cho phần được giữ ra. Temperature `T` fit bằng NLL trên điểm P1 OOF và nhãn tương ứng trong inner-fit. Ngưỡng `γ*` được chọn trên các dự đoán P1 OOF của inner-fit để đạt accuracy fit ít nhất 0,70 trên phần được trả lời. Inner-val và val ngoài không dùng để fit `T` hoặc `γ*`; val ngoài chỉ dùng báo cáo kiểm định chéo.

Kiểm tra cấu trúc xác nhận: fit và val không giao nhau trong từng `(axis, fold_id)`; hai lượt cross-fit không giao nhau và hợp lại bằng toàn bộ inner-fit; mọi dòng inner-val có `crossfit_fold` rỗng. Dòng membership lặp giữa fold là có chủ đích.

## Số dòng và SHA-256

| Tệp | Số dòng | SHA-256 |
|---|---:|---|
| `train.parquet` | {len(train_back):,} | `{hashes['train.parquet']}` |
| `validate.parquet` | {len(val_back):,} | `{hashes['validate.parquet']}` |
| `cases_index.parquet` | {len(index_back):,} | `{hashes['cases_index.parquet']}` |
| FREEZE v1 | — | `{freeze_sha}` |

Nguồn chia tập và inventory được ghi kèm hash trong phiên bản này. Các Parquet chỉ là metadata; chúng không chứa telemetry hay thay đổi nhãn nguồn.
"""
    # Authoritative UTF-8 README. This overrides a legacy template whose accents
    # were irreversibly replaced with question marks in an earlier export.
    readme = f"""# RCAEval v1: metadata chia development

Thư mục này chứa metadata chia tập cho **735 ca RCAEval** dùng trong development. Không chứa metric, log, trace hay telemetry. Danh mục kiểm tra độc lập dự kiến trùng **735/735 ID** với development nên đã bị hủy; hiện chưa có tập kiểm tra độc lập RCAEval.

## Cấu trúc ba tầng

- `train.parquet`: membership theo outer fold và trục. `inner_split` lấy từ nested split đã lưu (`fit` hoặc `val`). Với dòng `fit`, `crossfit_fold` là lượt GroupKFold 0 hoặc 1 đã lưu; với dòng `val`, trường này là NULL.
- `validate.parquet`: ca thuộc val ngoài, có trục `fault` hoặc `system` và `fold_id`.
- `cases_index.parquet`: một dòng cho mỗi ca, gồm hệ thống, họ lỗi, dịch vụ gốc và fold val ngoài trên mỗi trục.

Ví dụ fold giữ riêng Online Boutique: 735 ca gồm 245 ca OB ở val ngoài và 490 ca SS+TT ở train ngoài. Nested split đã lưu chia train ngoài thành 396 ca fit và 94 ca inner-val. Hai lượt GroupKFold cross-fit chỉ áp dụng trên 396 ca fit; mỗi ca fit là val OOF đúng một lượt. Inner-val có `crossfit_fold = NULL`. Các nhóm đều lấy từ provenance đã lưu, không tính lại hay tự gán.

Theo `scripts/train_base_models.py`, GATv2, MLP và RF được fit trên `inner_split=fit`; điểm inner-val dùng cho nested validation. `scripts/run_prompt_b.py` học trọng số P1 từ logit OOF của mô hình nền và nhãn inner-fit. `scripts/run_prompt_c.py::oof_p1` tạo điểm OOF cho tầng P1: P1 tạm thời fit trên meta-fit và chấm phần được giữ ra. Temperature `T` fit bằng NLL trên điểm P1 OOF cùng nhãn inner-fit. Ngưỡng `γ*` chọn từ dự đoán P1 OOF inner-fit để giữ nhiều ca nhất mà accuracy fit đạt tối thiểu 0,70. Inner-val và val ngoài không dùng để fit `T` hoặc `γ*`; val ngoài chỉ dùng báo cáo kiểm định chéo.

Kiểm tra cấu trúc: fit và val ngoài không giao nhau trong từng `(axis, fold_id)`; hai lượt cross-fit không giao nhau và hợp lại bằng toàn bộ inner-fit; các dòng inner-val có `crossfit_fold` rỗng. Membership lặp giữa các fold là có chủ đích.

## Số dòng và SHA-256

| Tệp | Số dòng | SHA-256 |
|---|---:|---|
| `train.parquet` | {len(train_back):,} | `{hashes['train.parquet']}` |
| `validate.parquet` | {len(val_back):,} | `{hashes['validate.parquet']}` |
| `cases_index.parquet` | {len(index_back):,} | `{hashes['cases_index.parquet']}` |
| FREEZE v1 | — | `{freeze_sha}` |

Các Parquet chỉ chứa metadata, không có telemetry hay nhãn mới.
"""
    readme_path = OUT / "README_final_v1.md"
    readme_path.write_text(readme, encoding="utf-8", newline="\n")
    sums_path = OUT / "SHA256SUMS.txt"
    all_hashes = {**hashes, readme_path.name: sha256(readme_path)}
    sums_path.write_text("".join(f"{digest}  {name}\n" for name, digest in sorted(all_hashes.items())), encoding="ascii", newline="\n")

    print(json.dumps({
        "status": "EXPORTED",
        "outer_folds": len(outer_folds),
        "cases": len(cases),
        "train_rows": len(train_back),
        "validate_rows": len(val_back),
        "index_rows": len(index_back),
        "nested_fit_val_system_OB": system_ob_counts,
        "outputs": all_hashes,
        "sha256sums": sha256(sums_path),
        "sources": {"freeze": freeze_sha, "outer_splits": sha256(split_csv), "nested_splits": nested_sha},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Bundle an H800 pytest results directory into ONE file that ships with the repo.

The scaled baseline (``tools/baseline_bound.py``, ``run_flagsparse_pytest.py
--h800-reference``) needs the H800 cuSPARSE times.  Those used to live in a gitignored
``pytest_results_*`` directory that had to be located by hand; this tool freezes the part
that matters into ``conf/h800_reference.json`` (plus a human summary,
``docs/H800_REFERENCE.md``).

Kept per operator (everything else -- timing breakdowns, error norms, reason text -- is
dropped, it is not needed to scale a baseline):

* the columns that identify a case (matrix / case_id, dtype, index_dtype, op, alg, k, ...),
  stored as the exact strings the CSV had so keys match row for row;
* every ``*_ms`` wall-time column and every ``*speedup*`` column, as numbers;
* the ``status`` columns (a row whose vendor call failed must not become a baseline).

Operators the new run did not measure are carried over from the previous file
(``--carry-over``, default: the file being replaced), each tagged with the run it came
from, so a narrower re-run never silently drops a reference.

``--keep-variants-from OLD.json`` is the other direction: OLD stays the base and keeps
every row it has, and the new run only adds the variants OLD lacks (``supplement``).
Use it when the registry grew and the variants already delivered must keep the
baseline they were judged against.

Usage::

    python3 tools/h800_reference.py <H800 results dir>                     # regenerate
    python3 tools/h800_reference.py DIR --out conf/h800_reference.json --doc docs/H800_REFERENCE.md
    python3 tools/h800_reference.py DIR --carry-over ''                    # new run only
    python3 tools/h800_reference.py DIR --keep-variants-from OLD.json      # only add new variants
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if (
    str(ROOT) not in sys.path
):  # run as a script, `tools` must be this repo's, not another package's
    sys.path.insert(0, str(ROOT))
DEFAULT_PATH = ROOT / "conf" / "h800_reference.json"
DEFAULT_DOC = ROOT / "docs" / "H800_REFERENCE.md"
SCHEMA = 1

# Columns that say WHICH case a row is.  Kept verbatim (as strings).
AXIS_COLUMNS = (
    "matrix",
    "case_id",
    "dense_size",
    "n_rows",
    "n_cols",
    "nnz",
    "m",
    "n",
    "dtype",
    "value_dtype",
    "value_dtype_req",
    "value_dtype_compute",
    "index_dtype",
    "indptr_dtype",
    "op",
    "opA",
    "transpose",
    "alg",
    "layout",
    "mode",
    "dense_cols",
    "k",
    "block_dim",
    "nnzb",
    "n_rhs",
    "format",
    # q4 rows: the variant name and the axes that tell same-matrix variants apart
    "variant",
    "op_b",
    "out_dtype",
)
# `*_ms` columns that are breakdowns / host-side / conversion cost, not the timed operator.
_DROP_MS = re.compile(
    r"process_cpu|gpu_ms$|^gpu|prepare|^count_|^fill_|bucket_|scipy_cpu"
)
_STATUS_COLUMNS = ("status", "cu_status", "pt_status", "vendor_status")


def _is_time(name: str) -> bool:
    return (name == "ms" or name.endswith("_ms")) and not _DROP_MS.search(name)


def _is_number_column(name: str) -> bool:
    return _is_time(name) or "speedup" in name


def kept_columns(header):
    """The whitelisted subset of ``header``, in CSV order."""
    out = []
    for name in header:
        if name in AXIS_COLUMNS or name in _STATUS_COLUMNS or _is_number_column(name):
            out.append(name)
    return out


def _number(text):
    """CSV cell -> float rounded to 7 significant digits, or None when empty/non-numeric."""
    text = (text or "").strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if value != value or value in (float("inf"), float("-inf")):
        return None
    return float(f"{value:.7g}")


def _pack_cell(name, text):
    if _is_number_column(name):
        return _number(text)
    return text if text is not None else ""


def _unpack_cell(name, value):
    if value is None:
        return ""
    if _is_number_column(name):
        return repr(float(value))
    return str(value)


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------


def _variant_summary(summary):
    variants = {}
    for name, entry in (summary.get("result") or {}).items():
        acc = entry.get("accuracy") or {}
        perf = entry.get("performance") or {}
        speedups = {
            dtype: round(float(d["speedup"]), 4)
            for dtype, d in (perf.get("data") or {}).items()
            if isinstance(d, dict) and isinstance(d.get("speedup"), (int, float))
        }
        variants[name] = {
            "accuracy": acc.get("status"),
            "accuracy_passed": acc.get("passed"),
            "accuracy_total": acc.get("total"),
            "performance": perf.get("status"),
            "speedup": speedups,
        }
    return variants


def _source(reference):
    return {
        k: reference.get(k)
        for k in ("source_dir", "flagsparse_commit", "run_timestamp", "device")
    }


def build(results_dir, when=None, carry_over=None):
    """Read a pytest results directory and return the reference document (a dict).

    ``carry_over`` is a previous reference document: its operators that this run did
    not measure are kept, tagged with the run they came from (``source``).
    """
    results_dir = Path(results_dir)
    summary_path = results_dir / "summary.json"
    if not summary_path.is_file():
        raise SystemExit(
            f"{results_dir}: no summary.json -- not a runner results directory"
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    env = summary.get("env") or {}
    torch_env = env.get("torch") or {}
    device = torch_env.get("device_name") or torch_env.get("device") or ""

    operators = {}
    commit = (env.get("git") or {}).get("commit")
    for op_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        csv_path = op_dir / "performance.csv"
        if not csv_path.is_file():
            continue
        with csv_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = kept_columns(reader.fieldnames or [])
            rows = []
            for row in reader:
                # the runner env has no git block; spmv_csr's CSV records the commit per row
                commit = commit or (row.get("commit") or "").strip() or None
                rows.append([_pack_cell(f, row.get(f)) for f in fields])
        if fields and rows:
            operators[op_dir.name] = {"fields": fields, "rows": rows}

    reference = {
            "device": device,
            "device_count": torch_env.get("device_count"),
            "peaks": "h800-sxm",
            "source_dir": results_dir.name,
            "generated": (when or date.today()).isoformat(),
            "run_timestamp": summary.get("timestamp"),
            "flagsparse_commit": commit,
            "torch": torch_env.get("version"),
            "triton": (env.get("triton") or {}).get("version"),
            "note": (
                "H800 wall times (ms). The vendor-library column (cusparse_ms / vendor_ms / "
                "*sparse_ms) is the baseline the scaled speedup divides into; see "
                "docs/H800_REFERENCE.md."
            ),
        }
    if carry_over:
        old_source = _source(carry_over.get("reference") or {})
        for op, table in (carry_over.get("operators") or {}).items():
            if op not in operators:
                operators[op] = {
                    "fields": table["fields"],
                    "rows": table["rows"],
                    "source": table.get("source") or old_source,
                }
        operators = dict(sorted(operators.items()))
    return {
        "schema": SCHEMA,
        "reference": reference,
        "variants": _variant_summary(summary),
        "operators": operators,
    }


def write(doc, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # one row per line: diff-friendly and still compact
    lines = ["{"]
    lines.append(f'"schema": {doc["schema"]},')
    lines.append(f'"reference": {json.dumps(doc["reference"], ensure_ascii=False)},')
    lines.append('"variants": {')
    items = [
        f"{json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}"
        for k, v in doc["variants"].items()
    ]
    lines.append(",\n".join(items))
    lines.append("},")
    lines.append('"operators": {')
    op_chunks = []
    for name, table in doc["operators"].items():
        body = ",\n".join(
            json.dumps(r, ensure_ascii=False, separators=(",", ":"))
            for r in table["rows"]
        )
        source = (
            f'"source": {json.dumps(table["source"], ensure_ascii=False)},\n'
            if table.get("source")
            else ""
        )
        if table.get("supplement_rows"):
            source += f'"supplement_rows": {int(table["supplement_rows"])},\n'
        op_chunks.append(
            f'{json.dumps(name)}: {{{source}"fields": {json.dumps(table["fields"])},\n"rows": [\n{body}\n]}}'
        )
    lines.append(",\n".join(op_chunks))
    lines.append("}")
    lines.append("}")
    text = "\n".join(lines) + "\n"
    json.loads(text)  # never write a file the loader cannot read
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# load (used by tools/baseline_bound.py and the runner)
# ---------------------------------------------------------------------------


def supplement(base, doc):
    """``base`` plus the variants it lacks, taken from ``doc`` (a freshly built document).

    Every row ``base`` has stays exactly as it was, legacy rows (no ``variant``) and
    carried-over tables included: only rows of variants ``base`` has NO rows for are
    appended. A variant ``base`` already measured but never summarised (it was run
    before it joined the registry) keeps its old rows and only gets its summary from
    ``doc`` (``summary_only``): appending its new rows too would duplicate case keys,
    which the scaled baseline skips as ambiguous or resolves to the newer row. When
    the new run's table has columns the base table lacks, the base rows get them as
    empty cells -- what the runner itself writes for a row that does not use that
    column -- so case keys still match.
    """
    measured = set()
    for table in base["operators"].values():
        if "variant" in table["fields"]:
            at = table["fields"].index("variant")
            measured.update(row[at] for row in table["rows"] if row[at])
    new_names = [name for name in doc["variants"] if name not in base["variants"]]
    added = [name for name in new_names if name not in measured]
    summary_only = [name for name in new_names if name in measured]
    wanted = set(added)
    operators = {op: dict(table) for op, table in base["operators"].items()}
    for op, table in doc["operators"].items():
        fields = table["fields"]
        if table.get("source") or "variant" not in fields:
            continue
        at = fields.index("variant")
        rows = [row for row in table["rows"] if row[at] in wanted]
        if not rows:
            continue
        old = operators.get(op)
        if old is None:
            operators[op] = {
                "fields": list(fields),
                "rows": rows,
                "supplement_rows": len(rows),
            }
            continue
        merged = list(old["fields"]) + [f for f in fields if f not in old["fields"]]
        pad = [_pack_cell(f, None) for f in merged[len(old["fields"]) :]]
        new_rows = [
            [
                row[fields.index(f)] if f in fields else _pack_cell(f, None)
                for f in merged
            ]
            for row in rows
        ]
        operators[op] = dict(
            old,
            fields=merged,
            rows=[list(row) + pad for row in old["rows"]] + new_rows,
            supplement_rows=old.get("supplement_rows", 0) + len(rows),
        )
    reference = dict(base["reference"])
    previous = reference.get("supplement") or {}
    reference["supplement"] = dict(
        _source(doc["reference"]),
        generated=doc["reference"].get("generated"),
        variants=list(previous.get("variants", [])) + added,
        summary_only=list(previous.get("summary_only", [])) + summary_only,
    )
    variants = {name: base["variants"][name] for name in base["variants"]}
    variants.update({name: doc["variants"][name] for name in new_names})
    return {
        "schema": SCHEMA,
        "reference": reference,
        "variants": variants,
        "operators": dict(sorted(operators.items())),
    }


class ReferenceTable:
    """One operator's rows, in the ``(fields, list-of-dict-of-str)`` shape a CSV read gives."""

    def __init__(self, source, op, fields, rows):
        self.source, self.op, self.fields, self._rows = source, op, list(fields), rows

    def __str__(self):
        return f"{self.source}::{self.op}"

    def read(self):
        rows = [
            {f: _unpack_cell(f, v) for f, v in zip(self.fields, raw)}
            for raw in self._rows
        ]
        return list(self.fields), rows


def load(path):
    """Parse and validate a bundled reference file; returns the document dict."""
    path = Path(path)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{path}: cannot read H800 reference ({exc})")
    if doc.get("schema") != SCHEMA or not isinstance(doc.get("operators"), dict):
        raise SystemExit(
            f"{path}: not an H800 reference file (schema {doc.get('schema')!r})"
        )
    return doc


def is_reference_file(path):
    path = Path(path)
    return path.is_file() and path.suffix.lower() == ".json"


def tables(path):
    """{operator: ReferenceTable} for a bundled reference file."""
    doc = load(path)
    return {
        op: ReferenceTable(Path(path).name, op, t["fields"], t["rows"])
        for op, t in doc["operators"].items()
    }


def reference_info(path):
    """The ``reference`` block: device, commit, source dir, ..."""
    return dict(load(path).get("reference") or {})


# ---------------------------------------------------------------------------
# human summary
# ---------------------------------------------------------------------------


def _case_axes(fields):
    return [f for f in ("matrix", "case_id") if f in fields][:1]


def _usable_rows(op, table):
    """How many rows carry a vendor-library time (what the scaled baseline divides into)."""
    from tools import baseline_bound

    _, rows = ReferenceTable("", op, table["fields"], table["rows"]).read()
    return sum(1 for row in rows if baseline_bound._baseline_ms(row))


def _variant_coverage(doc):
    """{variant: (rows with a vendor time, rows)} for the q4-tagged reference rows.

    Legacy variants carry no ``variant`` column; they are reported under their
    operator/dtype (``<op> <dtype> (legacy)``) instead.
    """
    from tools import baseline_bound

    coverage = {}
    for op, table in doc["operators"].items():
        if table.get("source"):
            continue
        _, rows = ReferenceTable("", op, table["fields"], table["rows"]).read()
        for row in rows:
            name = (row.get("variant") or "").strip()
            if not name:
                dtype = baseline_bound._dtype(row)
                name = f"{op} {dtype} (legacy)"
            usable, total = coverage.get(name, (0, 0))
            ok = bool(baseline_bound._baseline_ms(row)) and baseline_bound._baseline_ok(row)
            coverage[name] = (usable + ok, total + 1)
    return dict(sorted(coverage.items()))


def _short_commit(commit):
    commit = commit or "?"
    sha, plus, tail = commit.partition("+")
    return (
        sha[:12] + plus + tail
    )  # keep the "+dirty" marker: that run was not a clean tree


def _supplement_lines(ref):
    sup = ref.get("supplement")
    if not sup:
        return []
    return [
        f"- 补充轮：`{sup.get('source_dir')}`（`{_short_commit(sup.get('flagsparse_commit'))}`，"
        f"{sup.get('run_timestamp')}）只补了上面那轮没有的 {len(sup.get('variants') or [])} 个变体；"
        "上面那轮已有的变体一行未动（`tools/h800_reference.py --keep-variants-from`）。",
    ] + (
        [
            f"- 另有 {len(sup['summary_only'])} 个变体（"
            + "、".join(f"`{n}`" for n in sup["summary_only"])
            + "）上面那轮已经测过、只是当时不在注册表里：保留那轮的行，只从补充轮取变体结果汇总。"
        ]
        if sup.get("summary_only")
        else []
    )


def _supplement_names(ref):
    sup = ref.get("supplement") or {}
    return list(sup.get("variants") or []) + list(sup.get("summary_only") or [])


def render_markdown(doc):
    ref = doc["reference"]
    out = [
        "# H800 参考结果（随仓库分发）",
        "",
        "> 本文件由 `tools/h800_reference.py` 从 H800 的一轮 runner 结果生成，**不要手改**；"
        "数据在 [`conf/h800_reference.json`](../conf/h800_reference.json)。",
        "",
        "## 来源",
        "",
        f"- 设备：{ref.get('device') or '?'} × {ref.get('device_count') or '?'}",
        f"- 原始结果目录：`{ref.get('source_dir')}`（被 git 忽略，不随仓库）",
        f"- FlagSparse commit：`{_short_commit(ref.get('flagsparse_commit'))}`；"
        f"torch {ref.get('torch') or '?'}；triton {ref.get('triton') or '?'}",
        f"- 生成日期：{ref.get('generated')}",
        *_supplement_lines(ref),
        "",
        "## 用途",
        "",
        "**只用于没有任何基线的行**：目标卡上有厂商库（hipSPARSE、muSPARSE……）或 PyTorch 时间的行一律用实测基线，不会被折算覆盖。没有厂商 / PyTorch 基线的行，用这里的 **H800 上 cuSPARSE 的时间**做基线：",
        "",
        "```",
        "h800_scaled_ms = T_cuSPARSE@H800 × P_H800 / P_目标卡      (910B 使用公布峰值，不是实测带宽)",
        "speedup        = h800_scaled_ms / T_FlagSparse@目标卡     (1.0 = 与折算后的 cuSPARSE 一样快，≥0.8 合格)",
        "```",
        "",
        "**Ascend SpGEMM**：没有可用的本机基线时，H800 折算就是交付门槛。每个 dtype 分别计算十个矩阵的折算加速比，再取算术平均，≥ 0.8× 才达标。带宽模型并非本机实测，但不因此豁免验收。",
        "",
        "```bash",
        "# 不用再找目录：不带值即用本仓库自带的文件",
        "python3 run_flagsparse_pytest.py --h800-reference ...        # 卡型按后端/设备名自动识别",
        "python3 run_flagsparse_split_delivery.py --h800-reference ...  # C API 拆分交付（MUSA）：补 NoBaseline 变体",
        "python3 tools/baseline_bound.py --vendor <目标卡结果目录>    # 已跑完的结果目录事后查看",
        "```",
        "",
        "这是**估算**，不是厂商实测：H800 与目标卡的访存效率、缓存、launch 开销并不成比例。"
        "折算出的加速比在 summary 里带 `baseline: h800_scaled`；`tools/delivery_table.py` 只显示数字，加 `--show-baseline` 才显示来源。",
        "",
        "H800 上某个算例**没有** cuSPARSE 时间时（cuSPARSE SDDMM 不支持 fp16），退一步用同一行 H800 PyTorch 的时间"
        "（PyTorch 结果须通过校验），标 `baseline: h800_pytorch_scaled`；cuSPARSE 跑了但结果"
        "不对的行不退。FlagSparse 自己在 H800 上的时间永远不当基线。",
        "",
        "C API 拆分交付（MUSA）：带 `--h800-reference` 时 pytest 那一半也跑性能（与本参照同一 benchmark、同一规模），"
        "NoBaseline 变体优先取它；取不到再用 C API 时间按**变体 + 矩阵名**匹配（C API 的 SpMM `n=8`、SDDMM `k=16/64`、"
        "按矩阵测的向量类在这里没有对应规模，只有 SpMV 类能对上）。",
        "",
        "## 覆盖情况与限制",
        "",
        "- 只有带 cuSPARSE（或 vendor）时间的行才能做基线；下表“可作基线的行”就是这个数。",
        "  为 0 的算子（当时只有 CuPy 基线、没有对应格式的库）**没有折算基线**，行会保持 `N/A`。",
        "- FlagSparse commit 带 `+dirty` 表示那轮 H800 是在有未提交改动的工作树上跑的。",
        "- “来源”一列不是本轮的算子，是从上一份参考文件带过来的（新一轮没测它们），数据来自那一轮。",
        *(
            ["- “补充轮”的行来自上面的补充轮，只含本轮没有的变体；同一算子里本轮的行原样排在前面。"]
            if ref.get("supplement")
            else []
        ),
        "",
        "## 各算子收录情况",
        "",
        "| 算子 | 行数 | 可作基线的行 | 来源 | 保留的时间 / 加速比列 |",
        "|---|---:|---:|---|---|",
    ]
    for op, table in doc["operators"].items():
        fields = table["fields"]
        numeric = [f for f in fields if _is_number_column(f)]
        cols = ", ".join(f"`{c}`" for c in numeric)
        src = table.get("source")
        origin = (
            f"`{src.get('source_dir')}` (`{_short_commit(src.get('flagsparse_commit'))}`)"
            if src
            else "本轮"
        )
        extra = table.get("supplement_rows") or 0
        if extra:
            origin = (
                "补充轮"
                if extra == len(table["rows"])
                else f"{origin} + 补充轮 {extra} 行"
            )
        out.append(
            f"| `{op}` | {len(table['rows'])} | {_usable_rows(op, table)} | {origin} | {cols} |"
        )
    out += [
        "",
        "## 各交付变体能否折算",
        "",
        "按变体统计 H800 上带厂商库时间的矩阵数（本轮"
        + ("和补充轮合计" if ref.get("supplement") else "")
        + "）；为 0 的变体只能退到 H800 PyTorch 的时间（见上）。",
        "",
        "| 变体 | 可作基线的矩阵 / 总矩阵 |",
        "|---|---|",
    ]
    for name, (usable, total) in _variant_coverage(doc).items():
        mark = "" if usable else " **（无 cuSPARSE，用 H800 PyTorch）**"
        out.append(f"| `{name}` | {usable} / {total}{mark} |")
    out += [
        "",
        f"## H800 上 {len(doc['variants'])} 个交付变体的结果",
        "",
        *(
            [
                f"补充轮补的 {len(_supplement_names(ref))} 个变体取补充轮的汇总，其余取本轮的汇总。",
                "",
            ]
            if ref.get("supplement")
            else []
        ),
        "| 变体 | 精度 | 性能 | 加速比（H800 vs cuSPARSE/PyTorch，runner 口径） |",
        "|---|---|---|---|",
    ]
    for name, v in doc["variants"].items():
        sp = (
            ", ".join(f"{d}: {x:.3f}" for d, x in (v.get("speedup") or {}).items())
            or "—"
        )
        acc = f"{v.get('accuracy')} ({v.get('accuracy_passed')}/{v.get('accuracy_total')})"
        out.append(f"| `{name}` | {acc} | {v.get('performance')} | {sp} |")
    out += [
        "",
        "## 重新生成",
        "",
        "```bash",
        "python3 tools/h800_reference.py <H800 结果目录>",
        "# 只补新变体、已有变体保持不动（2026-11-04 这份就是这样生成的）：",
        "python3 tools/h800_reference.py <H800 结果目录> --keep-variants-from <旧 conf/h800_reference.json>",
        "```",
        "",
        "只有在 H800 上重跑、且新结果确实要取代这份参考时才重新生成；整体重新生成后 diff 应当只有数值变化，"
        "用 `--keep-variants-from` 时 diff 应当只有新增的行和变体，旧行一字不变。",
        "",
    ]
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "results_dir", help="H800 runner results directory (with summary.json)"
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_PATH),
        help="output JSON (default conf/h800_reference.json)",
    )
    parser.add_argument(
        "--doc", default=str(DEFAULT_DOC), help="output markdown summary ('' to skip)"
    )
    parser.add_argument(
        "--carry-over",
        default=None,
        help=(
            "previous reference JSON whose operators missing from this run are kept "
            "(default: the --out file if it exists; '' to keep nothing)"
        ),
    )
    parser.add_argument(
        "--keep-variants-from",
        default=None,
        help=(
            "reference JSON to keep as the base: every row it has stays, the new run "
            "only adds the variants it lacks (--carry-over is then ignored)"
        ),
    )
    args = parser.parse_args(argv)

    if args.keep_variants_from:
        base = load(args.keep_variants_from)
        doc = supplement(base, build(args.results_dir))
    else:
        carry_path = args.out if args.carry_over is None else args.carry_over
        carry = load(carry_path) if carry_path and Path(carry_path).is_file() else None
        doc = build(args.results_dir, carry_over=carry)
    out = write(doc, args.out)
    rows = sum(len(t["rows"]) for t in doc["operators"].values())
    print(
        f"wrote {out} ({out.stat().st_size / 1024:.0f} KB): {len(doc['operators'])} operators, {rows} rows"
    )
    if args.doc:
        Path(args.doc).write_text(render_markdown(doc), encoding="utf-8")
        print(f"wrote {args.doc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

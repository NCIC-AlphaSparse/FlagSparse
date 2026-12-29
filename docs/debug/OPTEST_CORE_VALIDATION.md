# FlagSparse 标准 optest 入口与性能回归验证

面向 DCU、MetaX、MUSA、Ascend、Iluvatar、XPU、GCU 等后端的测试人员。请使用各自的真实硬件和厂商软件栈验证本次普通 optest 性能入口改造，并与改造前的版本进行同机对比。

## 1. 验证目标

- 中央 CI 直接调用 `pytest benchmark/ -m <operator> --level core --record json --output <file>` 时，能够收集算子用例、执行真实计时并写入对应的算子 ID。
- 普通模式仅覆盖 `conf/operators.yaml` 的 108 项交付所对应的 17 个父算子。存在本机性能基线的算子应提供有效的实测时延和加速比。
- 中央 optest 从 `ops` 获取交付父算子。非交付 API 的元数据保存在 `manual_ops`，用于显式本地测试。
- 核对原有 Gather、CSR SpMV、CSR SpMM 的同规格性能，以及当前 108 个 Delivery 变体的合并前后回归情况。
- 厂商或 PyTorch 基线不可用时，记录真实的缺测原因。编译失败、数值错误、超时和基线缺失需要分别记录。

本次改造前的 FlagSparse 基准版本为 `ba3ba7d`（`metax update`）。待测版本使用包含本次 optest 改造的代码，记录它的 commit ID。如使用未提交补丁，也请保存补丁。

## 2. 准备环境

沿用本机已经验证过的厂商 PyTorch、Triton/FlagTree、SDK 和稀疏库版本。各后端配置见下表。

| 后端 | `FLAGSPARSE_BACKEND` | `FLAGOS_GPU_VENDOR` | 设备选择环境变量 |
|---|---|---|---|
| 海光 DCU | `rocm` | `hygon` | `HIP_VISIBLE_DEVICES` |
| AMD ROCm | `rocm` | `amd` | `HIP_VISIBLE_DEVICES` |
| 沐曦 MACA | `metax` | `metax` | `MACA_VISIBLE_DEVICES` |
| 摩尔线程 MUSA | `mthreads` | `mthreads` | `MUSA_VISIBLE_DEVICES` |
| 昇腾 Ascend | `ascend` | `ascend` | `ASCEND_RT_VISIBLE_DEVICES` |
| 天数智芯 Iluvatar | `iluvatar` | `iluvatar` | `ILUVATAR_VISIBLE_DEVICES`、`CUDA_VISIBLE_DEVICES` |
| 昆仑芯 XPU | `xpu` | `kunlunxin` | `CUDA_VISIBLE_DEVICES`（torch_xmlir 环境） |
| 燧原 GCU | `gcu` | `enflame` | `TOPS_VISIBLE_DEVICES` |
| NVIDIA CUDA（参考） | `cuda` | `nvidia` | `CUDA_VISIBLE_DEVICES` |

环境说明参见 [DCU](../DCU.md)、[MACA](../MACA.md)、[MUSA](../MUSA.md)、[Ascend](../ASCEND.md)、[Iluvatar](../ILUVATAR.md)、[XPU](../XPU.md) 及 [交付调试手册](README.md)。保留厂商环境要求的变量，合并前后使用同一 Python 环境、同一张物理卡。同一 GPU 上的 A/B 测试应顺序执行。

几个后端需要特别核对的既有配置如下。

- MACA 的 PyTorch 基线使用 `FLAGSPARSE_MACA_VENDOR=torch`，如实际使用 CuPy/cuSPARSE 基线，请按本机配置选择并记录。
- Ascend 按文档执行 CANN 的 `set_env.sh`，使用约定的 `FLAGSPARSE_ASCEND_VENDOR`（常用值为 `torch`）。
- Iluvatar BI-V150 的交付基准使用 `FLAGSPARSE_ILUVATAR_VENDOR=cupy_cusparse`，需要可用的 CuPy 和 CoreX 厂商库。
- MUSA C API 交付测试需正确设置 `MUSA_HOME`，并准备 muSPARSE。
- XPU 的 torch_xmlir 环境还需设置 `FLAGTREE_BACKEND=xpu`、`TRITON_BACKEND=xpu`、`XPU_EVENT_KL3_ENABLE=1`。

以下以 MACA 的 0 号卡为例，其余后端按表替换变量及卡号。请在待测 FlagSparse 仓库根目录执行。

```bash
set -o pipefail
export FLAGSPARSE_BACKEND=metax
export FLAGOS_GPU_VENDOR=metax
export FLAGSPARSE_MACA_VENDOR=torch
export MACA_VISIBLE_DEVICES=0

# 缺少 optest 或测试依赖时执行
uv pip install --reinstall-package pytest -e '.[test]' -r tools/ci/requirements-optest.txt

export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
GPU_ID=0
AFTER_ROOT="$(pwd -P)"
RESULT_ROOT="$(mktemp -d "/tmp/flagsparse-optest-${FLAGSPARSE_BACKEND}.XXXXXX")"
printf '结果目录 %s\n' "$RESULT_ROOT"

git rev-parse HEAD > "$RESULT_ROOT/after_commit.txt"
git diff --stat HEAD > "$RESULT_ROOT/after_diff.txt"
git diff --binary HEAD > "$RESULT_ROOT/after.patch"
flagos-gpu-check --format json | tee "$RESULT_ROOT/gpu_info.json"
python - <<'PY' | tee "$RESULT_ROOT/runtime_info.txt"
import torch
import triton
import flagsparse as fs
from flagsparse.sparse_operations import _common as runtime

print("flagsparse:", fs.__file__, fs.__version__)
print("torch:", torch.__version__)
print("triton:", triton.__version__)
print("backend:", runtime._backend_name())
print("device_type:", runtime._accel_device_type())
assert runtime._accel_module().is_available(), "accelerator unavailable"
assert not runtime._accel_fallback_reason(), runtime._accel_fallback_reason()
device_name = getattr(runtime._accel_module(), "get_device_name", None)
if callable(device_name):
    print("device_name:", device_name(0))
print("optest vendor:", fs.vendor_name)
print("optest device:", fs.device)
PY
```

如果真实设备与选择的后端不符，先检查厂商环境和卡号。对于直接 pytest，设备可见变量通常将选定的物理卡映射为逻辑 0 号卡。使用 optest 调度器时，按 `flagos-gpu-check` 和厂商文档选择 `--gpus` 的物理设备编号，核对实际子进程的设备名称。

## 3. 普通 optest 入口验证

普通模式应清除 Delivery 专用环境变量，也应使用本机基线，以便确认真实的 core 测量能力。

```bash
unset FLAGSPARSE_OPTEST_DELIVERY_DIR FLAGSPARSE_OPTEST_BENCHMARK_INPUT
unset FLAGSPARSE_OPTEST_MATRIX_TIMEOUT FLAGSPARSE_OPTEST_CORE_ONLY
unset FLAGSPARSE_OPTEST_SCALED_BASELINE

# 查看收集的用例，应收集 17 项
python -m pytest benchmark/ --collect-only -q | tee "$RESULT_ROOT/core_collect.log"

# 模拟中央 CI 单算子调用，Scatter 原来会出现 NotFound
python -m pytest benchmark/ -m scatter --level core --record json \
  --output "$RESULT_ROOT/scatter.json" \
  --basetemp "$RESULT_ROOT/scatter_tmp" |& tee "$RESULT_ROOT/scatter.log"

# 执行全部标准性能用例
python -m pytest benchmark/ --level core --record json \
  --output "$RESULT_ROOT/core.json" \
  --basetemp "$RESULT_ROOT/core_tmp" |& tee "$RESULT_ROOT/core.log"

# The MUSA core tests use C API against muSPARSE for 16 mapped FP32/NON cases.
# SELL SpMV lacks an FP32 muSPARSE baseline, so this enables H800 scaling
# for that remaining core case.
export FLAGSPARSE_OPTEST_SCALED_BASELINE='{"reference":"conf/h800_reference.json","card":"musa-s5000","reference_peaks":"h800-sxm"}'
python -m pytest benchmark/ --level core --record json \
  --output "$RESULT_ROOT/core_h800.json" \
  --basetemp "$RESULT_ROOT/core_h800_tmp" |& tee "$RESULT_ROOT/core_h800.log"
```

自 2026-12-23 起，交付清单移除 Gather/Scatter 的 f64、c64，以及 CSR/COO SpMV、CSR/COO SpMM 和 CSR SDDMM 的 f64 原始规格，调整为 96 项。旧 105 项实测结果保留为历史记录。

2027 Q1 在上述 96 项基础上增加 12 项，共 108 项。新增 2 项 SpMV、7 项 SpMM、1 项 SDDMM 和 2 项 SpSV。CSR 和 COO 的 SpSV 均使用 FP32、int32 索引、下三角、非单位对角和非转置，只对方阵计时。历史 H800 数据不覆盖这 12 项，缺少可用基线时请记录原因。

普通 core 配置主要使用 FP32、int32 和 NON 单规格，非 MUSA 后端继续使用各自的 Python 基准路径。MUSA core 对 16 个父算子选择对应的 C API FP32/NON 变体与 muSPARSE 比较，单算子 marker 仅执行选中的 C API 变体。SpMM 使用 C API 的 N=8 配置，SDDMM 使用 K=16 和 K=64，GEMVI 使用 C API 的四种矩阵形状。SpMV SELL 的 FP32 C API 变体缺少 muSPARSE 基线，启用 H800 折算时使用 wave.mtx 做 Python/H800 对比；不启用时该项会跳过。结果中的 C API speedup 与 SELL 的 H800 speedup 均在各自实际计时配置下解释。

各后端的真实性能路由能力不同。CUDA、ROCm、MACA、MUSA、Iluvatar 使用各自的通用或厂商基准脚本；Ascend 当前有 17 个已配置的测量路由，XPU 有 7 个 PyTorch 基线路由，GCU 主要使用能力探测。XPU 与 GCU 的新增交付项使用各算子的矩阵基准脚本。实际通过数量取决于本机支持的算子与有效性能基线，未配置测量路由的标准性能用例会明确跳过。

检查 `core.json`，同时查看 pytest 的退出码和 `core_tmp` 下各算子的 CSV、原始 JSON、stdout/stderr。可以用下面的脚本汇总。

```bash
python - "$RESULT_ROOT/core.json" <<'PY' | tee "$RESULT_ROOT/core_check.txt"
import json
import math
import sys
from collections import Counter
from pathlib import Path
from run_flagsparse_pytest import load_operator_catalog

report = json.loads(Path(sys.argv[1]).read_text())
expected = {entry["id"] for entry in load_operator_catalog(Path("conf/operators.yaml"))}
print("Expected:", len(expected), "Reported:", len(report))
print("Status counts:", dict(Counter(v["result"] for v in report.values())))
print("Missing operator IDs:", sorted(expected - set(report)))
print("Unexpected operator IDs:", sorted(set(report) - expected))
bad = []
measured = 0
for op, item in sorted(report.items()):
    status = item["result"]
    if status != "passed":
        print(op, status, item.get("reason"))
        continue
    rows = [row for group in item.get("details", []) for row in group.get("result", [])]
    measured += len(rows)
    if not rows:
        bad.append((op, "missing details"))
    for row in rows:
        if not all(
            isinstance(row.get(key), (int, float))
            and math.isfinite(row[key]) and row[key] > 0
            for key in ("latency", "latency_base", "speedup")
        ):
            bad.append((op, row.get("shape_detail"), "invalid measurement"))
print("Measured cases:", measured)
print("Invalid measurements:", bad)
if expected != set(report) or bad:
    raise SystemExit(1)
PY
```

JSON 中的 17 个交付父算子各有一个独立 key。通过的性能 case 应含有正数且有限的 `latency`、`latency_base` 和 `speedup`（时延单位为毫秒），并可追溯到实际的设备基线。缺少基线导致的 `Skipped`、实现错误导致的 `Failed` 都应保留原因。

### 官方 flagos-optest 调度

在官方 optest 已注册 FlagSparse 的环境中，可以验证完整的精度及性能调度。

```bash
flagos-optest --gpus "$GPU_ID" --quick --ops scatter,geam_csr \
  --dump-output --output-dir "$RESULT_ROOT/optest_smoke"
```

如果官方 CLI 报 `No FlagOS library detected`，检查 optest 的 `src/flagos_optest/run_tests.py` 中 `_KNOWN_LIBS` 是否已添加 `("flagsparse", "FlagSparse")`。本次 FlagSparse 已提供 `vendor_name` 与 `device` 属性。对于尚未合入这条注册的 optest 版本，可用项目的普通 wrapper 验证相同的调度流程。

```bash
python -m tools.run_optest --gpus "$GPU_ID" --quick --ops scatter,geam_csr \
  --dump-output --output-dir "$RESULT_ROOT/optest_wrapper_smoke"
```

## 4. 合并前后标准性能 A/B 测试

使用隔离 worktree 获取改造前版本，待测版本保持在当前目录。

```bash
git worktree add --detach "$RESULT_ROOT/before_src" ba3ba7d
BEFORE_ROOT="$RESULT_ROOT/before_src"

# 仅保留厂商 SDK 额外需要的 Python 路径，去掉其他 FlagSparse 源码路径。
# 无额外路径需求时留空。
VENDOR_PYTHONPATH=""

run_core_ab() (
    local source_root="$1"
    local label="$2"
    local run_dir="$RESULT_ROOT/core_ab/$label"
    mkdir -p "$run_dir"
    cd "$source_root" || return
    export PYTHONPATH="$PWD/src:$PWD${VENDOR_PYTHONPATH:+:$VENDOR_PYTHONPATH}"
    python -m pytest benchmark/ -m 'gather or spmv_csr or spmm_csr' \
      --level core --record json --output "$run_dir/benchmark.json" \
      --basetemp "$run_dir/tmp" |& tee "$run_dir/run.log"
)

# 交替顺序，重复三轮
run_core_ab "$BEFORE_ROOT" before-1
run_core_ab "$AFTER_ROOT" after-1
run_core_ab "$AFTER_ROOT" after-2
run_core_ab "$BEFORE_ROOT" before-2
run_core_ab "$BEFORE_ROOT" before-3
run_core_ab "$AFTER_ROOT" after-3
```

比较双方相同 dtype、索引类型、op、矩阵/输入大小、算法及计时口径的实际测量行，并分别取重复测量中位数。对于使用不同 core 输入的后端，请将无法对齐的记录标为 N/A，然后使用下面的 Delivery A/B 对比或对应的独立 benchmark 进行同规格复测。

原版普通入口的 CSR SpMV/SpMM 还会追加交付变体。新版普通入口缩小到 core 规格，因此直接比较整个报告的平均加速比会受到统计范围变化的影响。应同时记录原始算子时延、基线时延和加速比。

变动百分比计算为 `(after_latency / before_latency - 1) * 100%`，正值表示实际耗时增加。

## 5. 108 个 Delivery 变体回归测试

建议先使用相同的单矩阵 `wave.mtx` 进行 A/B 验证。以下创建包含该矩阵的临时目录，可兼容 MUSA 的 C API runner。两版都使用同一目录。

```bash
MATRIX_DIR="$RESULT_ROOT/matrices"
mkdir -p "$MATRIX_DIR"
ln -s "$AFTER_ROOT/tests/data/wave.mtx" "$MATRIX_DIR/wave.mtx"

run_delivery_ab() (
    local source_root="$1"
    local label="$2"
    local run_dir="$RESULT_ROOT/delivery_$label"
    mkdir -p "$run_dir"
    cd "$source_root" || return
    export PYTHONPATH="$PWD/src:$PWD${VENDOR_PYTHONPATH:+:$VENDOR_PYTHONPATH}"
    python -m tools.run_optest --delivery --gpus "$GPU_ID" --quick \
      --benchmark-input "$MATRIX_DIR" --timeout 3600 --dump-output \
      --output-dir "$run_dir" |& tee "$run_dir/run.log"
)

run_delivery_ab "$BEFORE_ROOT" before
run_delivery_ab "$AFTER_ROOT" after
```

MUSA 交付保持通过既有 split/C API 流程。各后端已有的 SDK、基线策略、timeout 或特定 dtype 设置按[交付调试手册](README.md)及各后端文档处理，前后两版使用相同配置。确需启用 H800 折算基线时，两边使用相同的参考文件、目标卡和配置，并保留基线来源标记。H800 折算用于现有交付政策，必须与本机实测基线区分。

如果本轮只对比 Python 性能入口，可以使用以下命令进行性能单阶段测试（用于中央 optest Python 路径，MUSA 的正式交付仍按既有 C API 路径验证）。

```bash
run_delivery_perf_ab() (
    local source_root="$1"
    local label="$2"
    local run_dir="$RESULT_ROOT/delivery_perf_$label"
    mkdir -p "$run_dir/phase"
    cd "$source_root" || return
    export PYTHONPATH="$PWD/src:$PWD${VENDOR_PYTHONPATH:+:$VENDOR_PYTHONPATH}"
    export FLAGSPARSE_OPTEST_DELIVERY_DIR="$run_dir/phase"
    export FLAGSPARSE_OPTEST_BENCHMARK_INPUT="$MATRIX_DIR/wave.mtx"
    export FLAGSPARSE_OPTEST_MATRIX_TIMEOUT=3600
    python -m pytest benchmark/ --level core --record json \
      --output "$run_dir/benchmark.json" --basetemp "$run_dir/tmp" \
      |& tee "$run_dir/run.log"
)

run_delivery_perf_ab "$BEFORE_ROOT" before
run_delivery_perf_ab "$AFTER_ROOT" after
```

完整交付 wrapper 的 `summary.json` 应包含 108 个变体 ID，并附带 `parent_summary.json`、性能结果和日志。性能单阶段的 `benchmark.json` 按 17 个交付父算子记录，`phase/` 下包含用于变体投影的完整记录。

比较交付 summary 中相同变体 ID、dtype、shape 的 `gems`（FlagSparse 时延）、`base`（参考时延）和 `speedup`。如果有缺测或基线来源发生变化，请单独列出。以下脚本可导出完整交付的同 case 对比 CSV。

```bash
python - "$RESULT_ROOT/delivery_before/summary.json" \
  "$RESULT_ROOT/delivery_after/summary.json" \
  "$RESULT_ROOT/delivery_compare.csv" <<'PY'
import csv
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

def read(path):
    report = json.loads(Path(path).read_text())
    states = {op: v["performance"]["status"] for op, v in report["result"].items()}
    rows = {}
    for op, entry in report["result"].items():
        for dtype, group in entry["performance"].get("data", {}).items():
            for shape, case in group.get("details", {}).items():
                rows[(op, dtype, shape)] = case
    return states, rows

def positive(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0

def delta(before, after):
    return (after / before - 1) * 100 if positive(before) and positive(after) else None

before_states, before = read(sys.argv[1])
after_states, after = read(sys.argv[2])
print("Before:", dict(Counter(before_states.values())))
print("After:", dict(Counter(after_states.values())))
print("Before-only cases:", len(before.keys() - after.keys()))
print("After-only cases:", len(after.keys() - before.keys()))
fields = [
    "variant", "dtype", "shape", "before_status", "after_status",
    "before_ms", "after_ms", "latency_delta_pct",
    "before_baseline_ms", "after_baseline_ms", "baseline_delta_pct",
    "before_speedup", "after_speedup",
]
deltas = []
with Path(sys.argv[3]).open("w", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(fields)
    for op, dtype, shape in sorted(before.keys() | after.keys()):
        a = before.get((op, dtype, shape), {})
        b = after.get((op, dtype, shape), {})
        change = delta(a.get("gems"), b.get("gems"))
        if change is not None and all(s == "Passed" for s in (
            before_states.get(op), after_states.get(op)
        )) and all(
            str(row.get("status") or row.get("matrix_status") or "PASS").upper() in {"PASS", "PASSED", "OK", "SUCCESS"}
            for row in (a, b)
        ):
            deltas.append(change)
        writer.writerow([
            op, dtype, shape, before_states.get(op), after_states.get(op),
            a.get("gems"), b.get("gems"), change,
            a.get("base"), b.get("base"), delta(a.get("base"), b.get("base")),
            a.get("speedup"), b.get("speedup"),
        ])
print("Comparable passing cases:", len(deltas))
if deltas:
    print("Median latency change (%):", statistics.median(deltas))
PY
```

首次出现明显的性能波动时，先对齐两边的输入、基线和计时边界，再增加 warmup/iters 或重复批次，分别观察 FlagSparse 和参考库的耗时。短算子的墙钟耗时包含 Python 调用及发射开销，支持设备事件或 Graph 计时的后端可参考本机已有基准工具做额外复测。

## 6. CUDA 实测参考

NVIDIA RTX 5090，PyTorch 2.9.0+cu128，Triton 3.6.0。本次改造前为 `ba3ba7d`，改造后为包含标准入口及运行时属性的工作区快照。

| 原有 core 用例 | 修改前延迟中位数（μs） | 修改后延迟中位数（μs） | 变化 |
|---|---:|---:|---:|
| Gather FP32 | 1.037 | 1.037 | +0.02% |
| CSR SpMV FP32 | 34.016 | 33.909 | -0.31% |
| CSR SpMM FP32 | 57.349 | 57.001 | -0.61% |

- 注册范围收窄后的 CUDA 标准性能测试 15 项全部通过，共 15 条有效测量；完整 105 项变体通过 Delivery 模式运行。
- 前后两版 `wave.mtx` Delivery 性能回归均为 105/105 通过，180 条实测 case 可逐项配对。配对延迟相对变化的中位数为 +0.13%，单轮墙钟计时存在波动。
- 对明显波动的 Axpby、SpVV、SELL SpMV、SDDMM 等执行了长计时和 CUDA Graph 复测。Graph 的 11 个代表性用例前后三轮中位数变化范围为 -0.26% 至 +1.59%。
- 普通 CSR SpMV 报告中的 FP32 平均加速比由 1.338x 变为 1.648x，源于 core 统计范围调整。对齐原 FP32 用例时的算子延迟变化为 -0.31%。

以上结果为 CUDA 参考。其他后端请提交对应设备上的真实测量。

## 7. 提交结果

请打包 `RESULT_ROOT` 下的环境信息、版本记录、收集日志、普通 core JSON、Delivery 前后 summary、性能 CSV、比较 CSV，以及失败或跳过用例的 stdout/stderr。对于缺少本机基线的用例，说明厂商接口、数据类型或后端测量路由的限制。

| 项目 | 本机结果 |
|---|---|
| 厂商及卡型号、设备 ID | |
| Torch、Triton/FlagTree、SDK、驱动版本 | |
| 修改前/后 commit ID 或补丁 | |
| 普通入口收集数量 | |
| 普通性能 Passed / Skipped / Failed / NotFound 数量 | |
| 是否仅注册 17 个交付父算子 | |
| 原有三个 core 用例时延前后对比 | |
| Delivery 前后通过数量（当前 108 项） | |
| 对齐测量数量、延迟变化、重复测试结果 | |
| 基线缺失或折算情况 | |
| 待处理问题及对应日志路径 | |

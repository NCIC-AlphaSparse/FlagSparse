# 调试手册：交付变体注册表（现为 105 个），上机要做什么

## FlagOS optest 验证

已在 NVIDIA RTX 5090 上用 `wave.mtx` 验证全部 105 个交付变体，精度和性能各 105 项通过，共记录 397 组性能测量。当前仓库的 [optest 工作流](../../.github/workflows/optest.yml)配置为在 NVIDIA runner 上使用 10 个交付矩阵。

2026-11-21 在 Iluvatar BI-V150 上启用 `--h800-reference` 运行全部 105 项。精度和性能各有 96 项通过、9 项缺测，严格模式退出码为 1。 [Iluvatar 实测记录](ILUVATAR.md#optest-验证)

### 测试环境和设备

先按各后端主文档准备厂商 Torch、Triton 或 FlagTree，以及测试需要的基线库。在厂商 Python 环境中，从仓库根目录安装 optest 和公共测试依赖。NVIDIA CUDA 12 使用 `.[test,nvidia]`，其余厂商先使用 `.[test]`。 [NVIDIA 安装说明](../../README_cn.md#flagos-optest-快速验证)

```bash
uv pip install --reinstall-package pytest -e '.[test]' -r tools/ci/requirements-optest.txt
flagos-gpu-check --format json
```

核对 `vendor`、`device` 和 `runtime`，从 `available_gpus` 取一个设备编号传给 `--gpus`。各示例用指定卡号说明跑法，执行时以本机探测结果为准。`FLAGOS_GPU_VENDOR` 与 `FLAGSPARSE_BACKEND` 的对应关系见 [optest 启动入口](../../tools/run_optest.py)。

### 跑法和结果检查

- 首轮用 `--ops` 指定一个或两个交付变体。下面的命令用 `--benchmark-input tests/data/wave.mtx` 做单矩阵验证。MUSA 请按本页后面的后端入口传包含 `.mtx` 的目录。定向通过后，省略 `--ops` 和 `--benchmark-input` 即可运行 105 个变体和清单中的 10 个矩阵。
- 在 `summary.json` 核对 `env.flagsparse.vendor`、`env.flagsparse.device` 和 `result` 下的变体 ID。通过时两个阶段的 `status` 均为 `Passed`，`accuracy.passed` 大于 0，`performance.data` 有有效的 FlagSparse 时延。全量结果应包含清单中的 105 个 ID。 [交付清单](../../conf/operators.yaml)
- `parent_summary.json` 及父算子目录保留原始测试报告。传 `--dump-output` 可保存 stdout/stderr。优先用这些日志区分设备探测、精度参考、编译和性能基线问题。
- optest 通过 Python benchmark 验证性能。MUSA 交付性能优先采用 C API/CTest 测量及其 muSPARSE 基线，未测量的变体按 split runner 规则使用 Python 结果。可加 `--h800-reference` 补充缺失基线，默认使用仓库的 `conf/h800_reference.json`。`--vendor-card` 指定目标卡，`--reference-peaks` 指定参考卡峰值表。折算只补缺失项，保留有效本机基线，交付汇总标注 `h800_scaled` 或 `h800_pytorch_scaled`。

```bash
python -m tools.run_optest --delivery --gpus 0 --quick \
  --benchmark-input tests/data/wave.mtx --dump-output \
  --output-dir pytest_results_optest_delivery_wave
flagos-psum-html pytest_results_optest_delivery_wave \
  -o pytest_results_optest_delivery_wave/result.html
```

### 各后端验证入口

| 厂商 | optest 验证 |
|---|---|
| NVIDIA | 上面的单矩阵命令已在 RTX 5090 上通过 |
| 海光 DCU | [DCU](DCU.md#optest-验证) |
| 沐曦 MACA | [MACA](MACA.md#optest-验证) |
| 摩尔线程 MUSA | [MUSA](MUSA.md#optest-验证) |
| 天数智芯 Iluvatar | [Iluvatar](ILUVATAR.md#optest-验证) |
| 昇腾 Ascend | [Ascend](ASCEND.md#optest-验证) |
| 昆仑芯 XPU | 待验证。按 [XPU 环境自检](../XPU.md) 确认插件及设备可用，核对 `kunlunxin → xpu`，先用上述命令加 `--ops gather_f32_int` |
| 燧原 GCU | 待验证。核对 `enflame → gcu` 和 `torch_gcu` 设备可用性，先用上述命令加 `--ops gather_f32_int`，记录精度结果及性能能力探测状态 |

## 统一命令（2026-11-03 起，所有后端同一行）

```bash
setsid timeout -s KILL 43200 python3 -u run_flagsparse_delivery.py --gpus 0 > delivery_105.log 2>&1 < /dev/null &
```

`run_flagsparse_delivery.py` 用包自己的识别逻辑判断后端（`_common._backend_name()`；设了 `FLAGSPARSE_BACKEND` 就以它
为准），再按文件里的 `PROFILES` 组出命令。以前写在各后端命令行上的差异都搬进了这张表，取值和 11-02 那版命令一样：

| 后端 | 运行器 | `--h800-reference` | 其他 |
|---|---|---|---|
| CUDA | `run_flagsparse_pytest.py --delivery-only` | 不带（分母就是 cuSPARSE） | — |
| DCU（rocm） | 同上 | 不带 | — |
| MACA（metax） | 同上 | 带 | `--timeout 4500`、`sddmm_csr=--no-cusparse` |
| MUSA（mthreads） | `run_flagsparse_split_delivery.py` | 带 | 性能取自 C API |
| Iluvatar | `run_flagsparse_pytest.py --delivery-only` | 带 | `FLAGSPARSE_BACKEND=iluvatar`、`FLAGSPARSE_ILUVATAR_VENDOR=cupy_cusparse`、挡 fp64 的 `-k`、各脚本 dtype 限制 |
| 昇腾 | 同上 | 带 | `FLAGSPARSE_BACKEND=ascend`、`FLAGSPARSE_ASCEND_VENDOR=torch` |

- 公共参数：`--phase both --mode normal --delivery-only --benchmark-input tests/data --benchmark-warmup 5
  --benchmark-iters 20 --timeout 3600`。`tests/data` 里就是 git 里的 10 个交付矩阵。
- **有意的改动只有一处**：DCU、MACA、Iluvatar 原来用 `--ops` 列 15 个算子，现在统一用 `--delivery-only`。选到的算子
  一样，但交付收窄参数会生效。以前 DCU 的 spmv_csr 因为没收窄，把 7 种算法一起平均了（DCU.md“交付口径问题”）。
  各后端自己的 `--op-benchmark-args` 排在收窄参数后面，仍然以它为准。
- **因机器而异的只有环境准备**：昇腾先 source `set_env.sh`，MUSA 设 `MUSA_HOME`，DCU 用 `HIP_VISIBLE_DEVICES` 选卡。
  卡号用 `--gpus`（物理卡号，逗号分隔，默认取 `FLAGSPARSE_GPUS`，没有就是 0）。多卡如 `--gpus 0,1,2,3`：15 个算子按卡轮流
  分配、每张卡一个子进程并行跑；MUSA 的 C API 那一半用第一张卡。DCU 暂时只用一张卡（用 `HIP_VISIBLE_DEVICES` 选卡、
  `--gpus 0`），原因见 DCU.md。
- **自动做的事**：结果目录取 `results_<后端>_105_<日期_时分>`，目录已存在就拒绝（不往旧目录里补跑）；每次运行建一个
  独立的 TMPDIR；跑完把 `delivery_table.py --show-baseline` 的输出打在日志末尾，并写进 `<结果目录>/delivery_table.txt`。
- 识别不到可用的加速器（例如昇腾没 source 环境，这时 `_backend_name()` 会回退成 cuda）就直接报错退出，不会拿 CUDA 的
  配置去跑。识别错了可以用 `--backend <名字>` 或 `FLAGSPARSE_BACKEND` 指定。`--dry-run` 只打印解析出的命令，不运行。
- 改配置表时，`tests/ci/test_delivery_entrypoint.py` 会检查：生成的每个参数在对应运行器里都存在、
  `--op-benchmark-args` 点名的都是交付父算子、带 `--h800-reference` 的后端都有卡型。

## 2026-11-02：注册表扩到 105 个变体，各后端复测计划

### 这次改了什么

`conf/operators.yaml` 的 `delivery_variants:` 从 65 个扩到 105 个。新增的 40 个是第三批变体，见
[`../NEW_OPERATORS_BATCH3.md`](../NEW_OPERATORS_BATCH3.md)，按文档顺序排在列表末尾。新增的父算子有两个：
`gemvi`、`geam_csr`。另外有几处改动会影响原有算子的行为：

- **新算子**：`flagsparse_gemvi`（稠密矩阵 × 稀疏向量）和 `flagsparse_geam_csr`（C = αA + βB）。两个都是纯 Triton，
  昇腾上走 torch_npu。
- **混合精度路径支持转置**：`mixed_spmx.py` 新增一组原子散加 kernel，按 `y[col] += v·x[row]` 计算 Aᵀx 和 AᵀB。
  f16/i8 的累加类型是 f32/i32，用到 f32 和 int32 的 `tl.atomic_add`。以前这里会抛 `NotImplementedError`。
- **COO 支持"实矩阵 × 复向量"**：f32 矩阵 × c32 向量，同样走散加 kernel。
- **新增参数**：`spvv`、`spmm_csc`、`sddmm_csr` 加了 `out_dtype`；`spmm_coo` 加了 `op_b`。
- **spgemm 支持 complex64**：哈希路径新增 complex64 填充 kernel，用 TLE 共享内存。不用 TLE 的后端（MUSA、
  Iluvatar、MACA）走 ESC，结果对，但很慢（CUDA 上 ESC 只有 cuSPARSE 的约 0.1 倍）。
- **基准**：
  - 新脚本：`tests/test_gemvi.py`（合成数据）、`tests/test_geam_csr.py`。
  - spgemm 的 c32 行：`tests/test_spgemm.py` 只在包含 float32 的那个进程里追加。
  - 其余新变体：由 `tests/q4_variant_bench.py` 追加。
- **新基线只在 CUDA 上有**：gemvi、csrgeam2、通用 SpGEMM 三个 cuSPARSE 基线加在 `tests/cusparse_generic_baseline.py`。
  其他后端照旧走 `skip_reason()`，跳过厂商列。
- **C API 也补齐了 40 个新变体**（只影响走 split 的 MUSA）：新增 `flagsparseGemvi[_bufferSize]` 和
  `flagsparseCsrgeam2_bufferSizeExt` / `flagsparseXcsrgeam2Nnz` / `flagsparseCsrgeam2` 两组接口，SpMV / SpMM 加了
  混合精度转置、CSC 混合、COO `i8f32` / `f32c32`、bf16、c32 trans/conj_trans、CSC / COO 转置等路由，spvv、axpby、
  spgemm 加了新类型。注册表里 105 个都是 `capi: true`。split 的 C API 基准族多了 `gemvi`、`geam`，自动带上。
  gemvi / csrgeam2 的厂商基线只在 CUDA 上接了，其他后端是 `NoBaseline`。
- **H800 参照只覆盖前 65 个**：新增的 40 个在 H800 上没跑过，所以 `--h800-reference` 补不上它们。一个变体如果在
  本机既没有厂商基线、也没有可用的 PyTorch 基线，交付表里就没有加速比，这是预期的。

### CUDA（RTX 5090）上的结果

结果目录是 `pytest_results_105_cuda_20261102`：10 个交付矩阵，warmup 5、iters 20，耗时 21 分钟。

- 105 个变体都在，0 missing。
- 性能 105/105 Passed。
- 精度 104 个 Passed，1 个 Skipped，是 `sddmm_csr_f32_int_non_non_row`。原因是 Iluvatar 专用测试的跳过原因
  "BI-V layout specialization" 没登记，现在已加进 `EXPECTED_ACCURACY_SKIP_REASONS`，按原产物重新投影是 Passed。
- 加速比（几何平均）：原 65 个 0.991，新 40 个 0.778。0.8 倍以下的变体有 40 个，大多是向量类和 CSC，以及
  混合精度的 COO。

C API split（`results_cuda_split_105_20261102_v2`，同样 10 个交付矩阵，约 1 小时）：

- 精度 105/105 Passed，0 missing；性能 46 Passed、54 NoBaseline、5 Failed。NoBaseline 是因为 C API 没给 axpby、
  spvv、CSC、SELL、混合精度、f16 接厂商基线，原 65 个里同类变体也是这样。
- C API 加速比几何平均：原 65 个 0.834（34 个有基线），新 40 个 1.071（12 个有基线）。
- C API SpMV 原来只有 cuSPARSE 的 0.02–0.4 倍，原因是 CUDA 上每行启动一个 program（耗时随行数涨，不随 nnz）。
  现在 CUDA 的实数 CSR/COO 走 row_tile、c32 在 alpha=1/beta=0 时走 Python 的复数 row_tile，10 矩阵几何平均：
  csr f32 1.17、f64 1.14，coo f32 1.00、f64 1.07，c32 csr 0.77、coo 0.70。MUSA 和其他后端的路由没变。
- 5 个 Failed 是 `capi/tools/write_summary.py` 改了规则之后如实报出来的：一个变体只要有一行没过 C API 的精度门槛，
  性能就记 Failed（和 `run_flagsparse_pytest.py` 的规则一致）。以前这一行被直接丢掉，剩下的行照常算
  NoBaseline。这 5 个当时都没有厂商基线：`spmv_csc_f32_int_trans`、`spmv_csc_c32_int_conj`、`spmv_csr_f32c32_int_trans`、
  `spmm_csc_f32_int_trans_non_row`（ASIC_680ks）和 `spmm_csc_c32_int_non_non_row`（cfd2）。严格误差比 1.0–1.36，
  放宽后约 0.01，但规范 6.3.1 的放宽要厂商基线来证明矩阵两边都难，没有基线就只能判失败。交付精度（pytest）都是 Passed。
- 2026-11-03 起 C API 在 CUDA 上给 CSC（SpMV/SpMM，cuSPARSE 的 CSC 描述符）和混合精度 SpMV（f16f32、bf16、
  bf16f32、i8f32、i8i32、f32c32，cuSPARSE 的 x/y/compute 三类型）接了 cuSPARSE 基线
  （`capi/ctest/baseline/_template.inc` 的 `FS_SP_CSC`、`FS_SP_MIXED_SPMV`，只在 `cuda/baseline.cpp` 打开；
  hipSPARSE/mcSPARSE 照旧带原因拒绝，muSPARSE 的 CSC 路径不变）。10 个交付矩阵复测这 5 个：
  - `spmv_csr_f32c32_int_trans` 0.997、`spmm_csc_f32_int_trans_non_row` 0.791：Passed。压线的行 cuSPARSE 自己也没过严格门槛，
    按 6.3.1 记 pass_relaxed。
  - `spmv_csc_f32_int_trans`、`spmv_csc_c32_int_conj`（ASIC_680ks，误差比 1.36，cuSPARSE 0.07）和
    `spmm_csc_c32_int_non_non_row`（cfd2，1.17，cuSPARSE 0.75）仍是 Failed：同一行 cuSPARSE 是过的，是我们自己的精度差距。
    `spmm_csc_f32_int_non_non_row` 在 cfd2 上压线（1.36，cuSPARSE 0.90），这一轮也是 Failed。
  - 接上基线后才看到 C API 的 CSC 很慢（summary 口径）：SpMV CSC 是 cuSPARSE 的 0.24–0.50 倍（amazon0601 非转置
    2.08 ms 对 0.04 ms），SpMM CSC 非转置约 0.15 倍。Python 那边 CSC 早就改成委托给 CSR（0.326→0.909），C API 还是逐列 kernel。
  - f16 SpMV/SpMM 仍是 NoBaseline：cuSPARSE 不接受 fp16 计算类型（status 10），要改成 fp32 计算，alpha/beta 的宽度也要跟着改。
- split 在 CUDA 上不能带 `--h800-reference`（会报 "no card known" 退出），这个参数只给非 CUDA 后端用。
- 105 个变体的列表写进了仓库根目录 `Q4算子列表.xlsx` 的 `delivery_105` 工作表（前 65 个已交付，后 40 个新增）。

在 CUDA 上用 `FLAGSPARSE_BACKEND` 模拟各后端的派发，跑 85 个 q4 变体加上 gemvi/geam 的边界用例：

- MACA、MUSA、Iluvatar 都是 216/216。
- DCU 有 10 个失败，报错都是 `row_tile: unverified capabilities for rocm/120`：8 个是以前记过的那 4 个变体，
  另外 2 个是新加的 `spmv_csr_bf16_int_non`。这是 CUDA 卡上模拟不出 gfx 架构造成的，不是代码 bug。

这些都不是真机结果。

### 所有后端都要注意的

1. **统一用上面那一行命令**。它带 `--delivery-only`，算子按注册表选，包括 `gemvi`、`geam_csr`，不会再因为 `--ops`
   列表过时而漏掉算子。
2. **结果目录用新名字**：入口自动取 `results_<后端>_105_<日期_时分>`，不要往 65 变体的旧目录里补跑。
3. **新代码第一次在真机上跑**，最该先看的是：
   - 原子散加 kernel：f32 和 int32 的 `tl.atomic_add`。
   - spgemm c32 在 ESC 路径上用到的复数 torch 运算。
   - 3 个 bf16 变体：`spmv_csr_bf16_int_non`、`spmv_csr_bf16f32_int_non`、`spmm_csr_bf16f32_int_non_non_row`。
4. 跑完把 `<结果目录>/delivery_table.txt`（就是 `delivery_table.py --show-baseline` 的输出）完整贴回来。每个后端文件的
   "2026-11-02 复测计划"一节列了这个后端要单独确认的项目。

### 各后端的复测计划

| 后端 | 文件 | 这轮最主要的风险或缺口 |
|---|---|---|
| 海光 DCU | [`DCU.md`](DCU.md) | 新变体都没有厂商基线（hipSPARSE 没接），只有 PyTorch 列；bf16 走 row_tile |
| 沐曦 MACA | [`MACA.md`](MACA.md) | 没有厂商库；spgemm c32 走 ESC；SDDMM 的 PyTorch 参考会被校验拦下 |
| 摩尔 MUSA | [`MUSA.md`](MUSA.md) | split 的性能取自 C API；40 个新变体的 C API 路由是 11-02 新加的，第一次在 MUSA 上跑；C API 没测到的由 Python 那一半补位（要带 `--h800-reference`）；gemvi/geam 没有 muSPARSE 基线 |
| 天数 Iluvatar | [`ILUVATAR.md`](ILUVATAR.md) | bf16 支持未知；spgemm c32 走 ESC；`torch.sparse` 会静默算错 |
| 昇腾 Ascend | [`ASCEND.md`](ASCEND.md) | `ASCEND_Q4_VARIANTS` 没扩：16 个变体没有精度结果，约 29 个没有性能结果；gemvi/geam 的性能命令 11-03 已接上（复用通用脚本），第一次在 NPU 上跑 |

## 背景（2026-10-08，CUDA 机器上完成）

`conf/operators.yaml` 的 `delivery_variants:` 从 20 项合并成了 65 项（原 20 个交付变体 + q4 的 45 个
混合精度/int8/转置/布局变体），不再分"交付"和"q4"两部分。一条 runner 命令能跑全部 65 个：

```bash
python3 run_flagsparse_pytest.py \
  --ops gather,scatter,axpby,spvv,spmv_sell,spmv_csr,spmv_coo,spmv_csc,spmm_csr,spmm_coo,spmm_csc,spgemm_csr,sddmm_csr \
  --phase both --benchmark-input tests/data
```

跑完用 `python3 tools/delivery_table.py <结果目录>` 看汇总，第一行就是 `N registered variants, M
missing`，`M` 应该是 0。详细机制（`capi` 字段怎么算的、H800 无基线判定、两个之前的 crash bug）见
`flagsparse-65-unified-registry` 和 `ascend-45-variant-wiring` 两条记忆，这里不重复。

**这一轮全程只在 CUDA（RTX 5090）机器上做的**：65/65 accuracy Passed、65/65 performance Passed、0
missing，真实矩阵（`tests/data` 10 个交付矩阵，warmup 5、iters 20）。**MACA / MUSA / DCU / Iluvatar /
Ascend 这 5 个后端，没有一个在真机上跑过这条命令**——下面每个文件回答"这个后端具体要验证什么、已知
风险点是什么、跑完要带回什么"。昆仑芯（XPU）不在这轮范围内，没有单独文件。

## 分工（和 `docs/<BACKEND>.md` 不重复）

- **[`LOW_SPEEDUP.md`](LOW_SPEEDUP.md)**：加速比低于 0.8 的变体的现状、和 H800 自身比值的对照、按优先级的优化建议（2026-10-24，基于天数结果），天数的实测调优记录，以及下一轮天数优化方向（2026-10-25：转置长尾、COO 混合精度、SpGEMM、SELL 等 7 个方向）。
- **[`ILUVATAR_SELL_COO_PLAN.md`](ILUVATAR_SELL_COO_PLAN.md)**：天数 SpMV SELL / COO 的详细优化计划（2026-10-25）：先用 5 个探针定位瓶颈，再在 prepare 里重编码成 SELL-C-σ 或 nnz 均分格式，含逐项预期、排期和验收。

- `docs/<BACKEND>.md`（原有）：环境怎么搭、交付怎么跑、这台卡的已知限制——背景资料，不随这次改动变化。
- `docs/debug/<BACKEND>.md`（本目录）：**这次"20→65合并"这件事**，该后端还缺什么验证、要上机做什么、
  带回来的数据怎么判断对不对。只管这一件事，不要在这里重复 `docs/<BACKEND>.md` 已经写过的环境搭建内容。
- **交给 Codex 的 prompt 也在这里**：每个文件末尾"交给 Codex 的 prompt"一节，后端名和路径已经填好，
  整段贴给代理就能开工（DCU 要先换掉 `<卡号>`）。
- **改动台账也在这里**：每个文件末尾的"实机改动记录"一节，取代了 2026-10-08 停用的 `modified/` 目录。
  在实机上改了任何文件，都按那一节的格式追加一条，和代码改动放在同一个 commit 里推上来。

## 四个后端共同的任务（MACA / MUSA / DCU / Iluvatar）

这四个后端走的是**同一套机制**：和 CUDA 共用 `test_spmv_csr.py` 等脚本（`FLAGSPARSE_BACKEND` 切换
dispatch），q4 变体的厂商基线测量（`tests/q4_variant_bench.py`）会先查
`tests/cusparse_generic_baseline.py` 的 `skip_reason()`，非 CUDA 后端按设计应该优雅跳过厂商基线、不
崩溃。四个文件内容结构一样，只是各自的已知风险点不同，见各自文件。

**2026-10-08 补充了一轮 CUDA 上的后端模拟验证**（设 `FLAGSPARSE_BACKEND=<metax|mthreads|rocm|
iluvatar>` 环境变量，让 Triton 内核在这台 CUDA 卡上真实按对应后端的分支跑，再对 CPU golden 校验 45
个 q4 变体）：**MACA / MUSA / Iluvatar 三个 91/91 全过**，证明分支调度的逻辑本身（不含性能调优、不
含真实硬件能力）是对的。**DCU(ROCm) 有 4 个变体（`spmv_csr_f16_int_non`/`c32_int_non`/
`f32_int_trans`/`c32_int_conj`）在模拟下报错**，但追到根因是 ROCm 专属的 `row_tile` 算法要求
Triton 驱动真实报出 `backend=="hip"`/`arch` 以 `"gfx"` 开头——这个值绑定真实硅片，CUDA 卡上无论怎么
设环境变量都测不出来，是模拟方法本身的结构性盲区，不是这次合并引入的代码 bug；补测时把能力门槛
改成 gfx936 的已验证值，让 `row_tile` 真实执行，91/91 全过（细节和"如果真机也报这个错该怎么办"见
[`DCU.md`](DCU.md) 对应小节）。四个后端模拟下的全量 `tests/pytest` 里，65 变体涉及的 13 个算子
全部通过；DCU 模拟另有 `spsv_coo`/`spsv_csr` 的复数用例失败，SpSV 不在 65 个变体内、本次也没改动它。**这仍然都不是真机实测**——只是比纯代码审查更强的一
层证据（内核真的执行了，不只是读代码猜）；真机验证的要求不变，见下面各文件。

**共同的验证步骤**：

1. 照 `docs/<BACKEND>.md` 把环境配好、过一遍环境自检。
2. 跑本目录对应文件里给的命令。**不要直接用上面那条通用命令**：各后端文件里的版本在它的基础上补了这张卡
   必需的参数（外层 KILL 限时、`--timeout`、MACA 的 `sddmm_csr=--no-cusparse`、天数挡 fp64 的 `-k` 和
   各脚本的 dtype 限制），都沿用自各自 `docs/<BACKEND>.md` 里已经实机跑通的 20 变体交付命令。
3. `python3 tools/delivery_table.py <结果目录>`，把完整输出（尤其是不是 `0 missing` 这一行）贴回来。
4. 如果有 `FAIL` 或非 0 的 `missing`，把对应变体名和 `<结果目录>/<算子>/performance.csv`（或
   `accuracy_result.json`）里那一行的 `reason`/`error` 字段一起带回来，不要只说"跑挂了"。

## spmv_csr 交付加速比的口径（2026-10-08 修正，影响所有后端）

DCU 实测时发现：runner 给 spmv_csr 跑的是 `--alg compare`，7 种算法各写一行，交付表把它们**算术平均**，
不是调用方实际走的那条路径。修正前的数字：BW1000 报 `0.207x`/`0.236x`（生产路径 `row_tile` 实为
`0.738x`/`0.795x`），CUDA 报 `0.379x`/`0.423x`（生产路径 `legacy_segbin` 重跑为 `0.912x`/`0.827x`）。
runner 现在默认 `--alg auto`，交付投影只认 `alg_requested=auto` 的行，有失败行时变体判 FAIL（以前会被
平均值掩盖）。**修正前各后端交付报告里的 `spmv_csr_f32/f64_int_non` 加速比都不能直接用**，要么重跑，要么
从原始 `performance.csv` 里只取各自生产路径那个算法的行。其余 63 个变体不受影响（CUDA 原始结果按新规则
重新投影，只有这两个变了）。

## C API 现在覆盖全部 65 个变体（2026-10-08）

`origin/q4` 在 MUSA 上做完并实测过的 C API 工作（45 个新变体、muSPARSE 基线扩展、MUSA 专用 gather 路径）已经
移植进 main，CUDA 上端到端跑通：split 一次出全部 65 个，精度 65/65，性能 34 个有 cuSPARSE 加速比、31 个
`NoBaseline`。这对 MUSA 最重要（交付性能取自 C API），细节、MUSA 专属未在 CUDA 上测过的路径、以及 q4 当时的
MUSA 实测表见 [`MUSA.md`](MUSA.md)。另外注意口径变化：`spmm_csr/coo_f32/f64_int_non_non_row` 在 C API 里以前
其实测的是列主序，现在按名字测行主序，数字会变。

## 昇腾（Ascend）的任务不一样，范围和工作量都更大

昇腾这边今天已经做了一部分代码级别的准备工作（`axpby`/`spvv`/`spmv_sell` 的路由、修了一个真实的
`spmv_coo` 共轭 bug、把 45 个变体的内核派发 correctness 在 CUDA 上模拟验证了一遍），但还有明确的、
分优先级的剩余工作需要在真实 NPU 上做，不是简单"跑一遍命令看结果"——见 `docs/debug/ASCEND.md`，
这是本轮剩余工作量最大的一个文件，建议先看。

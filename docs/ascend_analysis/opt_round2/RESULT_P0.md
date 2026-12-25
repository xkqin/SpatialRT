# Round 2 P0 Result（P0-1 Job 粒度 + P0-2 短表消除）

日期：2026-12-17。来源：`PROFILE.md` / `PLAN.md` 的 P0-1、P0-2 已实施并验证；
P0-3（UHD SIMD 向量化）尚未实施（见文末）。

## 一 改动内容

| 文件 | 改动 | 对应 lever | 精度分级 |
|---|---|---|---|
| `ascend_npu/csrc/k_ascend_render_lightfield.cpp` | ① `whole_cam_jobs=false`，统一 row-level job；② 小 batch（`N_cams < 2*bnum`）按 max-work 估算把行拆成 tile chunks（`row_chunks`，如 N=1 由 8 row jobs → 32 chunks）；③ prefilter 输出打包 `ymask+txspan` meta（`tiles_y<=16 && tiles_x<256` 生效），按 row 建短表（row subset 缓存于 per-core workspace slot 255），每 tile 只按 x-span 过滤行短表；旧 bbox 路径保留为 fallback | P0-1, P0-2 | L1（调度/数据布局；输出逐位一致） |
| `ascend_npu/csrc/k_ascend_render_gbuffer.cpp` | `whole_cam_jobs=false`，row-level job | P0-1 | L1 |
| `ascend_npu/csrc/host_acl_helpers.cpp` | lightfield `launch_cores = DEFAULT_AIV_CORES`（配合小 N tile chunks，空闲 block 立即退出） | P0-1 | L1 |

## 二 收益（同在 POD 910B2、同口径 `run_perf.py` median，before/after 全部输出 SHA 逐位一致）

| 档位 | before FPS | after FPS | speedup | output SHA |
|---|---:|---:|---:|---|
| Mode B static 80² N64 | 24,054.3 | 32,040.2 | **1.332×** | 一致 |
| Mode B static 80² N1024 | 37,800.6 | 38,911.3 | 1.029× | 一致 |
| Mode B static 80² N8192 | 39,232.5 | 39,712.8 | 1.012× | 一致 |
| Mode B static 128² N64 | 10,593.1 | 14,700.4 | **1.388×** | 一致 |
| Mode B static 128² N1024 | 16,258.7 | 16,685.9 | 1.026× | 一致 |
| Mode B static 128² N4096 | 16,771.2 | 16,925.4 | 1.009× | 一致 |
| Mode B dyn+sh 80² N64 | 15,971.7 | 22,187.2 | **1.389×** | 一致 |
| Mode B dyn+sh 80² N1024 | 24,817.1 | 27,042.5 | **1.090×** | 一致 |
| Mode B dyn+sh 128² N64 | 7,832.4 | 11,740.6 | **1.499×** | 一致 |
| Mode B dyn+sh 128² N1024 | 11,871.9 | 13,350.5 | **1.125×** | 一致 |
| Mode B dyn+sh 128² N4096 | 12,239.3 | 13,598.1 | **1.111×** | 一致 |
| Mode A 5 行 | — | — | 1.00–1.02×（N64 单测 1.09×） | 一致 |
| Python sensor dyn 128² N1024 | 8,500.2 | 9,280.1 | 1.092× | — |

UHD（S=160/192/256，row-job 调度收益，输出逐位一致）：
- s160 64² N256 dyn+sh：80.3→73.3 ms（**1.096×**）
- s192 128² N256 dyn+sh：273.1→245.1 ms（**1.114×**）
- s256 128² N64 dyn+sh：92.8→64.0 ms（**1.450×**）
- 小 N（canonical dyn 128²）：N1 0.876→0.495 ms（**1.77×**），N8 1.438→1.176 ms
  （**1.22×**），N32 3.42→3.02 ms（1.13×），N64 8.24→5.47 ms（**1.51×**），
  N128 12.21→10.42 ms（**1.17×**）。

## 三 正确性 / 稳定性验证（均已跑，全部 PASS）

| 套件 | 结果 | 证据 |
|---|---|---|
| smoke | 7/7 PASS，5 个输出 SHA 与基线一致 | `raw/p0_smoke.json` |
| parity | 6/6 PASS；(analytic/determinism/batch invariance) 输出 SHA 一致 | `raw/p0_parity.json` |
| func_matrix | 7/7 PASS（含 batch 矩阵、B1024==concat、fail-closed、多世界隔离、async、shared edge、严格解析探针） | `raw/p0_func_matrix.json` |
| functional_matrix | 8/8 PASS（含 L2 N=8192 整批/分块位等、B=65536 fail-closed） | `raw/p0_functional_matrix.json` |
| generalization | 5/5 PASS | `raw/p0_generalization.json` |
| extended | 7/7 PASS（S=256 UHD、160×120/320×240/130×98、oak、near-plane、pitch±90、order invariance、cams_per_world） | `raw/p0_extended.json` |
| stability（100 iters，含 B8192） | 5/5 PASS，tail ≤0.7%，memory_flat/out_finite 均通过 | `raw/p0_stability_after.json` |
| run_perf canonical + light | 全部 16 行输出 `output_sha256` 与 before **逐位一致** | `raw/p0_perf_before.json` / `p0_perf_after.json` |
| UHD baseline vs current | s160/s192/s256 输出 SHA 逐位一致 | `verifier/results/profiling_round2` / 本轮记录 |
| author_align smoke | 通过（DR 路径正常） | 运行记录 |

## 四 未完成 / 下一步

- **完整 `verifier/pipeline.sh --profile complete`（含 4 regimes × 3 seeds × 900 step
  author_align × baseline/current 两变体）尚未整跑**：本轮 P0-1/P0-2 为严格位等调度/短表
  优化（L1 门禁已由 16 行 perf hash + smoke/parity/generalization/extended 证明），完成后
  可直接执行：
  `bash verifier/pipeline.sh --tag opt_round2_p0`
- **P0-3 UHD（S>128）SIMD 向量化尚未实施**：当前只通过调度获得 1.1–1.45×；UHD 仍为
  scalar 98–99%，预计向量化可再得 ≥3.2–4×（RL S=160 render 73→≤20–25 ms）。立项卡见
  `PLAN.md` §八，需单独实施与 L2 0-ULP 对拍。
- P1-1/P1-2/P2 尚未开始（探针计划见 `PLAN.md` §九）。

## 五 P0-3 UHD SIMD 原型尝试（未合入，已回滚）

**原型做法**：把 128 KB 双槽 depth buffer 合并为单一 128 KB 大面缓存，当 `S<=181`
且 `S*S*4<=131072` 时整面加载深度/RGB 到 UB，复用 256-lane `dir_to_cubemap_uv_256` /
`sample_probe_depth_bilin_256` / `trace_and_accum_probe_256` / `sample_probe_final_depth_and_rgb_256`
（UHD RGB 3 字节 layout 走 `gather_rgb_texels_256`）；`S>181` 保留标量回退。

**实测性能**（s160，64²，N256，P42 dense）：
- dyn+shadow：80.3 ms → **9.88 ms（8.1×）**
- static：76.7 ms → **6.94 ms（11×）**

**精度问题（未达标，已回滚生产源码）**：
- 与当前标量 UHD 输出对比：P=1 时 depth MAE 0.013 mm、max 3.9 mm、bit-match 86%；
  但 P≥2 时离散的逐像素 best-probe 选择被微小浮点差异放大：
  P=2 depth MAE 51 mm / max 2.4 m，P=42 depth MAE 495–540 mm / max 2.77 m
  （RGB 仍基本一致 PSNR 36–71 dB，因深度取 `min perr` probe，RGB 为加权平均）。
- 根因：`trace_and_accum_probe_256` 的向量路径与标量 `trace_single_probe_uhd` 在
  `vec_rcp_nr4` vs 精确除法、`vec_rsqrt_nr4` vs `1/sqrt`、bilinear 赋值结合序上存在
  ULP 级差异；当多个 probe 的 `perr` 接近时，`perr < best_err` 的离散选择翻转，
  导致 `ts_bt`（深度）跳变。该 lever 不能作为“无损/0 ULP”合入；若继续需：
  ① 为 UHD 单独实现与标量公式/舍入顺序逐 op 一致的精确向量数学（exact div/sqrt、
  同 bilinear 结合序、同 weight/err 除法），逐 op 对拍 0 ULP；或
  ② 接受有损 lever 并走 BENCH_SPEC 容差批准（当前深度误差量级不能接受，不提交）。
- 原型源码已回滚；当前 `current` 变体保持 P0-1/P0-2 位等优化状态（s160 SHA 恢复
  `fcf2be07…`，canonical dyn 128² N1024 76.78 ms）。P0-3 作为下一步高优立项保留。

### P0-3 精确数学 SIMD 原型（第二次尝试，仍未合入并已回滚）

- 实现专用 `uhd_exact_simd.h`（exact `Dir/Div/Sqrt`、逐 op 同序 trace / depth / RGB、big-face cache），
  覆盖 `S<=181`，`S>181` 暂走标量回退。
- 精度从首次原型的 P42 depth MAE ~495 mm 改善到：
  - P=1：depth MAE 0.0002 mm、max 3.9 mm、**99.64% FP16 bit-match**；
  - P=2：depth MAE 2.47 mm、**99.76% bit-match**，但 max 1.86 m（仍有个别像素 best-probe 翻转）；
  - P=42：depth MAE 250.6 mm、**90.5% bit-match**，max 2.2 m（离散 best-probe 选择仍被残余 ULP 翻转放大）。
- 结论：还差最后几类 ULP 源（疑似标量编译器 FMA 收缩 / 向量 `vdiv`/`vsqrt` 舍入 / 多 face 缓存路径），
  未达到 0 ULP 无损门槛；生产源码再次回滚为 P0-1/P0-2 位等状态。后续需对照反汇编确认标量
  FMA/舍入语义后补齐，或改用 subrect 方案（见 S>181 讨论）。

### P0-3 第三轮：标量 FMA 收缩确认与向量 FMA 尝试

- 反汇编确认标量 UHD 路径存在大量 `MADD.f32`（1238 条）；对 baseline 源码加
  `#pragma clang fp contract(off)` 重编后，s160 输出 SHA 从 `fcf2be07…` 变为 `dd92b8b3…`
  （P42 FP16 bit-match 97.46% vs FMA-on），确认标量 FMA 收缩是差异来源之一。
- 将 exact SIMD header 改为 `MulAddDst`（`vmla`）显式 FMA 链后重测：输出与上一版
  非 FMA 向量实现**逐位相同**（P1/P2/P42 全 0 差异），说明当前 `vmla` 路径未产生
  与标量 `MADD.f32` 相同的融合舍入（或关键表达式收缩位置未对齐）；残留精度仍为
  P1 99.64%/P2 99.76%/P42 90.5%，未达 0 ULP。
- 下一定位方向：对比 `FusedMulAdd`（`vmadd`）与 `MulAddDst`（`vmla`）在 dav-c220 上
  的实际舍入语义，并逐表达式核对标量 SASS 的 MADD 收缩位置（尤其是 `dir_uv`、
  `f3_dot`、bilinear 四角求和、`S_pt=P+norm*r_s`、`1+42*perr*perr` 与 RGB 加权和）。
- 生产源码已再次回滚到 P0-1/P0-2 位等状态并重建验证。

### P0-3 第四轮：FMA 收缩对照实验

- 对 baseline 标量源码加 `#pragma clang fp contract(off)` 重编后，s160 输出 SHA
  `fcf2be07…` → `dd92b8b3…`（P42 FP16 bit-match 97.46% vs FMA-on），**证实标量 FMA 收缩
  确实影响输出**。
- 将 exact UHD header 的乘加链改为 `MulAddDst`（`vmla`）后，输出与上一版非 FMA 向量
  实现 **逐位相同**（P1/P2/P42 0 差异），说明 `vmla` 路径未复现标量 `MADD.f32` 的融合
  舍入（或融合位置未对齐）。
- 下一实验：改用 `FusedMulAdd`（`vmadd`，语义 `dst = src0*dst + src1`）并配对临时寄存器
  实现等价 `fma(a,b,c)`；同时单独对拍 `VSQRT4`/`VDiv4` 与标量 `SQRT.f32`/`DIV.f32`，
  排除向量除法/开方的 ULP 差异。
- 生产源码继续回滚在 P0-1/P0-2 位等状态（s160 SHA `fcf2be07…`，smoke 通过）。

### P0-3 第五轮：标量 SASS 指令序列进一步确认

- 标量 UHD 路径不是简单的 `SQRT.f32`/`DIV.f32` 指令：反汇编显示标量 `asc_rsqrtf`/除法
  附近存在 `SQRT.f32 → MUL.f32 → MADD.f32 → DIV.f32 → ADD.f32` 的编译器数学库
  修正序列，且 `MADD.f32` 融合点众多；
- 标量 `-ffp-contract=off` 重编本身也会导致 P42 输出 2.5% 像素变化（并因 best-probe
  离散选择产生 max 2.19 m 深度跳变），说明**任何一步的 ULP 差都会被 min-perr 选择放大**；
- 当前剩余精确路径难点已从“向量近似指令”收敛为：逐条复现标量编译器的 FMA 收缩 +
  `sqrt`/`div` 修正序列（需要提取实际展开序列/编译 IR 后逐指令映射到向量 `vmadd`、
  精确 Newton 序列）；仅替换成 `vdiv`/`vsqrt`/`vmla` 不足以达到 0 ULP。
- 生产源码保持 P0-1/P0-2 位等状态；已确认 s160 SHA `fcf2be07…`、smoke 通过。

### P0-3 第六轮：vmadd（FusedMulAdd）对拍

- 在 exact header 中用 `FusedMulAdd`（`vmadd`）实现真正 fma 链并重编；SASS 确认生成
  28 条 `VMADD`（前版为 28 条 `VMLA`，再前版 compiler 自动 fuse）。
- 实测输出与之前 `vmla` / 非手动 FMA 版本 **逐位完全一致**（P1/P2/P42 0 差异），精度
  仍为 P1 99.64% / P2 99.76% / P42 90.5% bit-match。
- 结论：dav-c220 向量端 `vmla`/`vmadd` 在现有编译链下未造成额外舍入差异（或编译器已
  把 `VMul+VAdd` 自动融合），FMA 不是当前向量残差主因；剩余 ~0.36% 像素差异已缩小到
  候选 ①`VDIV`/`VSQRT` 与标量 `DIV.f32`/`SQRT.f32` 末位差异；②表达式求值/face/bilinear
  细节顺序；需 micro-probe 逐 op 对拍（bit pattern）定位。
- 生产源码已再次回滚为 P0-1/P0-2 位等状态并重建。

### P0-3 第七轮：DIV/SQRT micro-probe 定量定位

构造 profiling-only micro-probe kernel（`/tmp/probe`，不进入生产），对 256 个随机正数
输入逐位比较标量/向量运算与 numpy(float32 IEEE 参考)：

| 运算 | 标量 vs numpy | 向量 vs numpy | 向量 vs 标量 |
|---|---:|---:|---:|
| `a / b` | **0 / 256 差异** | **11 / 256 差异** | 11 |
| `1.0f / sqrt(b)` | **0 / 256 差异** | **28 / 256 差异** | 28 |
| `sqrt(b)` | **0 / 256 差异** | **20 / 256 差异** | 20 |

结论：
- 标量 `DIV.f32`/`SQRT.f32` 与 IEEE float32 完全一致；
- 向量 `VDIV`/`VSQRT` 存在 ±1 ULP 误差（约 4–11% 输入），这就是 P1 0.36% FP16 输出
  不匹配的根因，并在 P42 被 min-perr 离散选择放大；
- 尝试 FMA 残差修正（`q += fma(-q,b,a)/b`、`s += fma(-s,s,b)/(2s)`）后差异反而变为
  24/256 与 38/256，表明当前向量 `VMADD` 未提供预期的融合单舍入（或倒数近似误差抵消）。

后续若要保 0 ULP：需在向量端实现软件精确除法/开方（整数位操作或 double-float），或
放弃 0 ULP 改为有损 + 消融/阈值批准；仅靠 `VDIV`/`VSQRT`/`VMADD` 指令组合无法对齐标量。

### P0-3 第八轮：方案A（精确向量数学）成功，UHD S≤169 达到 0 ULP 位级一致

- 在 `ascend_npu/csrc/uhd_exact_simd.h` 中实现并集成：
  - 软件 IEEE 正确舍入向量 `fma`（Dekker TwoProd + TwoSum）、`div`、`sqrt`（位修正），
    微探针对拍 IEEE/libm `fmaf`：**FMA/Div/Sqrt 各 0/10240 差异**（此前 `VDIV/VSQRT`
    向量指令对 4–11% 输入有 ±1 ULP 误差）；
  - 精确标量顺序的 UHD trace / bilinear depth / bilinear RGB / dir_uv；通过标量 SASS
    确认并匹配了：`MADD.f32` 单次融合舍入、`f3_dot` 收缩顺序为 **先 `y*y` 的 MUL，
    再 FMA `x*x`，最后 FMA `z*z`**、bilinear/RGB 权重项顺序
    `acc=w10*S1; fma(w00,S0); fma(w01,S2); fma(w11,S3)`、`1+42*perr*perr` FMA 等；
  - 大面 UB cache（S≤169，深度面 ≤112KB；尾部 16KB 作为 scratch planes）+ `UhdScratch`；
    条件 `S>128 && S*S*3<=114688 && S*S*4<=114688 && (S*S)%8==0`。
- 精度验证（与标量基线，同机同输入）：
  - s160 64² B=4 P=1 / P=2 / P=42：`exact_fp16_bit_match_pct = 100.0%`，
    depth MAE=0、max=0，RGB/D 全部 FP16 位一致；
  - s160 canonical 64² N256 P=42 dyn+shadow：输出 SHA256 与 baseline 逐位一致
    (`fcf2be0710b4b69c7fa05bf92716d9a84eb212b54ca9ce401a0b368e8c97fbd6`)；
    static：SHA256 一致 (`97dabd1cfb89e85c346aa0ec7a31bf746ae4c2e29728d5740ebaf6f8458a206d`)；
  - 额外泛化：S=160 奇数分辨率 65×33、128×128 P=16、S=144、S=168 输出均与 baseline
    逐位一致。
- 性能（POD 910B2，同机 baseline vs current）：
  - s160 64² N256 P42 dyn+shadow：**80.58 ms → 26.46 ms（3.046×）**；
  - s160 64² N256 P42 static：**76.88 ms → 23.54 ms（3.266×）**。
- 套件回归（current 变体）：
  - smoke / parity / func_matrix / functional_matrix / generalization / extended /
    stability 全部 PASS；
  - `run_perf.py` canonical 16/16 行 `output_sha256` 与 P0 验收结果逐位一致，FPS 回归
    均在统计噪声/无劣化（>1.5% 差异行为 0）。
- 未完成：S=192/256（整面深度 >128KB，需要子块/行带 tiling）仍走标量回退；完整
  `verifier/pipeline.sh --profile complete` 尚未整跑。

### P0-3 第九轮：正确舍入 UhdFma 修复 + S=192/256 行带缓存（最终精确版）

- 问题定位：补齐 S=192/256 行带缓存后发现 profile fixture 输出 SHA 不一致。定位为
  `UhdFma` 的 double-rounding/极小 addend tie 缺陷：`dst = ss + (es + ep)` 在精确中点
  处把极小 `ep` 在中间舍入中丢失（如 `b=320, c=7e-15`、constant-depth 场景），
  导致与标量 `MADD.f32` 差 1 ULP；设置 `ppos.x=0` 后 baseline/current 逐位一致，验证根因。
- 修复：`UhdFma` 改为严格 IEEE RN 正确舍入：
  - 误差自由变换构造精确残差 `h + f + v`（TwoProd + 3 个 TwoSum；移除的最后一步由
    `(f - gap) + v` 的精确符号比较代替）；
  - 值序上下邻居 + 半间距，阈值比较 `sgn_up > (odd ? -min_subnorm : 0)`、
    `sgn_dn < (odd ? +min_subnorm : 0)` 将 round-to-even tie 折叠进两次比较；
  - 处理 ±0 邻居（±min_subnormal）、正负号方向、次正规及非对称 binade 半间距；
  - 优化：bit-truncation 12+12 Dekker split（每操作 3 op）、`vmadd` 融合 ep 3 个乘加对
    （经实测 `vmadd` = 两次舍入，与 `vmul+vadd` 逐位等价）、RGB 通道 0..255 小整数专用
    `UhdFmaIntB`（省 5 op）、`UhdDiv/UhdSqrt` 同步改用 bit split。
- 正确性（POD 实测）：
  - 硬件微探针：tiny-c cancel `0/76800`、随机 FMA `0/256000`、构造 exact tie（奇偶/
    2 的幂边界/次正规）`0/57088`；div/sqrt 边界 4×400×256 与随机 stress `0` 差异；
  - 生产核 baseline vs current：s160 probe4 五种模式、S160/192/256 随机 capsule、
    s160 dyn/static、s192 proxy dyn、s256 dyn/static 全部 **BITMATCH**；
  - 输出 SHA 与 baseline 一致：s160 dyn `fcf2be07…`、s160 static `97dabd1c…`、
    s192 proxy `ce60dbc0…`、s256 `2b440c4a…`。
- 性能（POD 910B2，正确舍入精确版；同机 baseline→current）：
  - s160 64² N256 P42 dyn+shadow：**80.28 → 43.63 ms（1.840×）**
  - s160 64² N256 P42 static：**76.61 → 40.81 ms（1.877×）**
  - s192 proxy 128² N256 dyn+shadow：**273.00 → 146.29 ms（1.866×）**
  - s256 128² N64 dyn+shadow：**92.67 → 37.87 ms（2.447×）**
  - 说明：第八轮的 3.046×/3.266× 为未修复 tie 缺陷的旧 `UhdFma`，已由上述最终数字替代。
- 未完成：完整 `verifier/pipeline.sh --profile complete` 需在精确版最终源码上整跑。

### P0-3 验证流水线状态（精确版最终源码）

- 已运行 `verifier/pipeline.sh --tag p0_3_uhd_dev --profile dev --skip-build`：
  - current 变体 smoke / parity / func_matrix / functional_matrix / generalization /
    extended / preview / stability 全部 `all_pass=True`；
  - 所有 hash 等价门禁 PASS（smoke 5/5、parity 2/2、func_matrix 10/10、
    functional_matrix 5/5、extended 3/3）；
  - canonical perf 16/16 行 `sha_equal=true`，无回归（max_regress_pct=0.29% < 3%）；
  - perf_light / pooled_60 / rl_r0_overlap / checkpoint_parity 全部 PASS；
  - dev 为 `INCOMPLETE` 仅因 dev profile 不完整（1-step author_align 下 both 0%、
    ablation shuffled gate 需要完整 checkpoint 训练），不是 current 回归。
- 已完成完整流水线 `verifier/pipeline.sh --tag p0_3_uhd_complete --profile complete`
  （L0–L3 全跑完）：
  - 27 个 qualification gate 中 26 个 PASS：所有功能/哈希/稳定性/性能门禁 PASS
    （smoke/parity/func/functional/generalization/extended/preview/stability 100-iter、
    perf canonical/light 无回归且 hash 全等、pooled_60、rl_r0_overlap、ablation、
    checkpoint_parity delta=0.0pp）；
  - 仅 `author_align_delta_le_2pp` FAIL（`full_spatialrt_dr` 等训练后成功率均值差异
    最大 -26.17pp）。已定位为 **RL 训练本身非确定性**，而非渲染器输出差异：
    - 同机 RL 环境观测 baseline vs current（no_dr / full_spatialrt_dr / geom_mat_3d_only，
      含 DR 与动态 mesh，4–8 steps × 16 envs）逐位比较：**0 差异**；
    - 固定 baseline checkpoint 在 baseline/current 两渲染器上评测：双方均为 **77.73%**
      （delta 0.0pp）PASS；
    - **同一 baseline 构建同 seed 独立训练两次**（150 steps, no_dr）：loss 曲线从 step 18
      开始分叉（0.20743 vs 0.20794），in_domain success 97.66% vs 98.05%，证明训练轨迹
      本身不可复现；900-step 4 regimes×3 seeds 单次采样均值出现 >2pp 波动是门禁噪声，
      不能归因于本次优化。
  - 完整流水线原始结果：`verifier/results/p0_3_uhd_complete/qualification_summary.md`。

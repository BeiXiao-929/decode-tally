# triton_ops —— 三个访存受限算子的融合实现

## 定位

Decode 阶段每生成一个 token 都要把全部权重读一遍，算术强度约 1 FLOP/Byte，
离 Roofline 拐点（**本机 42.7** FLOP/Byte，见 docs/roofline_report.md）差 1.6 个数量级。
所以这一层不优化 FLOPs，只做一件事：**把中间张量的 HBM 往返和 kernel 发射次数压掉**。

三个算子对应三个真实插入点（vLLM 模型文件里的位置）：

| 算子 | 插入点 | 每层调用次数（7B/28 层） | 理论访存降幅 |
|---|---|---|---|
| `fused_add_rmsnorm` | 各模型 `RMSNorm.forward` | 每层 2 次（attn 前 + mlp 前） | 20%（严格口径）/ 33%（文档口径） |
| `fused_rope` | `rotary_emb` 应用处 | 每层 1 次 | N=1 加速 **4.71×**（发射 9.9→1.6，发射主导） |
| `fused_swiglu` | `act_fn` 与 `down_proj` 之间 | 每层 1 次 | 40% |

## 文件职责

| 文件 | 职责 | 状态 |
|---|---|---|
| `reference.py` | PyTorch 参考实现 + **未融合基线** + 访存账本 | 可用 |
| `rmsnorm_residual.py` | Fused Residual Add + RMSNorm（Triton） | 可跑（含 CPU 回退） |
| `rope.py` | Fused RoPE，position_ids 进 kernel，避免额外 gather | 可跑 |
| `swiglu.py` | Fused SwiGLU，消掉 silu 中间张量 | 可跑 |
| `test_precision.py` | 精度对拍（含五种边界值）+ reference 层自检 | 可用 |
| `benchmark.py` | 形状扫描、有效带宽、kernel 计数 | 可用 |

## 一键命令

```bash
# 精度（无卡只跑 reference 层，有卡跑全部）
pytest triton_ops/test_precision.py -q
pytest triton_ops/test_precision.py -q -m triton        # 只跑 GPU 用例

# 性能：N 取 1/8/32/128，M=1 是 Decode 的真实场景
python -m triton_ops.benchmark --n-list 1,8,32,128
python -m triton_ops.benchmark --quick --no-kernel-count
```

## 结果表（实测，RTX 4060 Laptop 8GB / fp16 / warmup 20 / iters 200 / flush L2）

<!-- AUTO:ops-detail -->
| 算子 | N | baseline ms | fused ms | speedup | baseline GB/s | fused GB/s | kernel 数（前 → 后） |
|---|---|---|---|---|---|---|---|
| rmsnorm | 1 | 0.02355 | 0.00717 | 3.29 | 1.7 | 4.6 | 7.4 → 1.2 |
| rmsnorm | 8 | 0.02458 | 0.00819 | 3.00 | 13.3 | 32.0 | 7.4 → 1.2 |
| rmsnorm | 32 | 0.03277 | 0.01024 | 3.20 | 40.0 | 102.4 | 7.4 → 1.2 |
| rmsnorm | 128 | 0.05734 | 0.02149 | 2.67 | 91.4 | 195.2 | 7.4 → 1.2 |
| rope | 1 | 0.03379 | 0.00717 | 4.71 | 1.1 | 2.0 | 9.9 → 1.6 |
| rope | 8 | 0.03584 | 0.00717 | 5.00 | 8.1 | 16.3 | 9.9 → 1.6 |
| rope | 32 | 0.03482 | 0.01024 | 3.40 | 33.2 | 45.6 | 9.9 → 1.6 |
| rope | 128 | 0.05939 | 0.02142 | 2.77 | 77.8 | 87.2 | 9.9 → 1.6 |
| swiglu 11008 | 1 | 0.00834 | 0.00614 | 1.36 | 13.2 | 10.7 | 2.2 → 1.1 |
| swiglu 11008 | 8 | 0.01126 | 0.00907 | 1.24 | 78.2 | 58.2 | 2.2 → 1.1 |
| swiglu 11008 | 32 | 0.02054 | 0.01741 | 1.18 | 171.5 | 121.4 | 2.2 → 1.1 |
| swiglu 11008 | 128 | 0.05990 | 0.04707 | 1.27 | 235.2 | 179.6 | 2.2 → 1.1 |
| swiglu 18944 | 1 | 0.00922 | 0.00614 | 1.50 | 20.6 | 18.5 | 2.2 → 1.1 |
| swiglu 18944 | 8 | 0.01331 | 0.00922 | 1.44 | 113.8 | 98.7 | 2.2 → 1.1 |
| swiglu 18944 | 32 | 0.03277 | 0.02662 | 1.23 | 185.0 | 136.6 | 2.2 → 1.1 |
| swiglu 18944 | 128 | 0.09523 | 0.07885 | 1.21 | 254.6 | 184.5 | 2.2 → 1.1 |
<!-- /AUTO:ops-detail -->

> `kernel 数`是**发射次数**，不是 kernel 时间：WSL2 的 CUPTI 不上报 kernel 活动，
> 但 API 层是通的，所以用 nsys 的 `cuda_api_sum` 数「每次调用发了几次 launch」——
> Runtime `cudaLaunchKernel`（PyTorch 走这条）+ Driver `cuLaunchKernel`（Triton 走这条）
> 必须相加，只数一个会漏掉一半。逐算子独立进程跑，否则次数无法归属。
> 该列与 N 无关（统计对象是发射，不是数据量），故四行相同。

**四条必须一起读的判读**

1. **N=1 不能用来谈带宽。** rmsnorm 的 fused 只有 4.6 GB/s，是峰值的 1.7%——32 KB 的活儿根本喂不饱 HBM，时间全花在发射与延迟上。这一列只在 N≥32 之后有物理意义。
2. **speedup 随 N 下降，但降不到理论值。** rmsnorm 从 3.29 降到 2.67（N=128），仍高于字节比 5/4=1.25，说明发射开销始终占主导；swiglu 从 1.36/1.50 收敛到 1.27/1.21，反而低于字节比 5/3=1.67，说明单位带宽效率掉了。
3. **fused 的 GB/s 低于 baseline 不是 bug。** swiglu 18944 N=128：254.6 → 184.5。PyTorch 的 elementwise 用 float4 向量化、已跑到 255 GB/s（峰值 272 的 94%），而本仓库的 Triton kernel 是标量 load（185 GB/s，68%）。收益全部来自字节数下降，没有效率红利——这就是 TODO 里「向量化」这一项的量化依据。
4. **这张表跨轮不可比，引用必须带轮次。** 单次耗时只有 6–7 µs，`cudaEvent` 的分辨率
   本身就在这个量级。2026-11-29 在另一台机器复跑同一份代码：rmsnorm 的 B=1 三列
   逐位相同（0.02355 / 0.00717 / 3.29×），但 rope 的 fused 从 7.17 µs 掉到 6.14（倍数
   4.71 → 5.50），swiglu18944 从 6.14 µs 涨到 7.06（1.50 → 1.31）。同一轮里三个算子
   表现分化，是计时噪声而不是实现差异。
   ⇒ 写「4.71×」时必须能说出是哪一轮；`make fill` 会把整张表换成最新一轮的数字，
   正文却不会跟着改，两边一错就自相矛盾。想让它可重复，得给 benchmark 加 `--repeats`
   取最优（gemm 那边就是这么做的），当前没有。

> 回填规则：只填 `triton_ops/benchmark.py` 实际写出的 CSV 里的数字，且必须注明
> 卡型 / dtype / N / warmup / 是否 flush L2。没有实测的位置留 `__FILL__`。

## 访存账本的两个口径（必须写进报告，否则对不上预期会误判实现有 bug）

`reference.bytes_add_rmsnorm` 同时给出两个理论降幅：

- **严格 HBM 口径**：baseline 5E → fused 4E = **20%**。E = N·H，weight 只有 H 个元素
  且常驻 L2，不计入主账。
- **文档口径**：baseline 6E → fused 4E = **33%**。把 weight 的按行重复读取也计入。

设计文档写的是 33%，实测大概率落在 20%–28% 之间（差额是 launch 开销与尾块）。
如果按 33% 去验收，会得出「实现不达标」的错误结论；**验收用 20% 作为下限，解释差额时引用文档口径**。
这一条是刻意写在这里的：它正是「用数据说话」和「套别人的结论」的分界线。

## 已知坑

- **`chunk` 后 `.contiguous()` 会拷贝**：`fused_swiglu_packed` 目前因此白融合了一次，
  TODO 里已标注需改成 stride 直读。
- **fp16 的 cos/sin 表会掉精度**：`build_tables(dtype=fp16)` 只用于性能测试，
  精度对拍请用 fp32 表（测试里就是这么写的）。
- **首轮 NaN 检查**：swiglu 在 gate=-100 时 silu 应为 0，若用 `exp` 直接算会溢出，
  测试 `test_fused_swiglu_extremes_do_not_nan` 就是守这条线。
- **不要用 `torch.nn.functional.rms_norm` 当基线**：它是单 kernel 融合实现，
  拿它当基线等于自己打自己，且会让收益凭空消失。

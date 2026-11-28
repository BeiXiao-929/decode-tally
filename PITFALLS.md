# PITFALLS —— 反例、失效边界与回退条件

主 README 只给结论，这一份专门收「会出错的做法」。标「设计级」的是推演，不是本机实测。

## 一、四个反例（写下来是为了不再踩）

1. **设计级 · 只在 eager 下测通就宣布可上线** → CUDA Graph replay 时若 kernel 里读了
   每次变化的标量（如 `position_ids` 的地址），图里抓到的是第一次的值，B 越大越错。
   `vllm_integration/test_cuda_graph.py` 按这个失败模式写了用例，但**未在 vLLM 内执行**。
2. **一次性挂三个算子** → 精度或性能回归时无法定位是哪个算子，必须回退到单算子闭环。
3. **用 `torch.nn.functional.rms_norm` 当基线** → 它本身就是融合实现，
   收益会凭空消失，看起来像「我的融合没用」。（本仓库的基线逐条串写：
   `add` → `pow`/`mean` → `rsqrt` → 两次 `mul`，见 `triton_ops/reference.py`。）
4. **用文本反推输入长度** → ±3% 抖动，足以吞掉 B=1 场景 5%–15% 的结论。

## 二、已知失效边界

- 收益随 batch 上升而收窄（N=128 时 2.67×/2.77×/1.21×，比 N=1 的 3.29×/4.71×/1.50× 明显收缩），
  因为 batch 一大就进入带宽受限区，PyTorch 自己的 elementwise 已接近峰值；KV 打满时可能接近 0。
- 小 hidden（<1024）时 Triton 生成的 PTX 不如手写，收益可能为负。
- 算子**只在 PyTorch 层面对拍验证过**（`pytest triton_ops/test_precision.py`）。
  面向 vLLM `0.6.3.post1` + Qwen2.5/Llama3 结构写了接入代码，但**没有在 vLLM 内跑过**：
  服务在 WSL 之外，patch 注入不进去。MLA、滑动窗口未覆盖。
- RoPE 只支持 rotate-half + `rotary_dim == head_dim`；部分旋转模型需扩展。
- 端到端只有 4B AWQ 能上机（7B/8B 的 fp16 权重 15–16 GB，8 GB 显存装不下）。

## 三、什么时候该回退

| 现象 | 判断 | 动作 |
|---|---|---|
| 融合后**变慢** | 新增 kernel 的固定开销超过省下的访存 | 回退到不融合；先量 launch 次数，别先调 tile |
| 收益从 3× 掉到个位数百分点 | 进入带宽受限区（batch 大 / KV 长） | 保留融合但改口径：只报字节数与带宽效率，不报倍数 |
| CUDA Graph 内外结果不一致 | kernel 读了每步变化的标量 | 标量入参改走图外，或该位置不做融合 |
| `spread` > 5% | 频率漂移或热污染，不是 kernel 差异 | 重跑同轮对比，不换结论 |

## 四、前置阻断项：ncu 权限

`ncu` 采集需要硬件计数器权限，WSL2 下报 `ERR_NVGPUCTRPERM`（已实测，非预估）。
三条备选：Linux 双系统（推荐）/ 云单卡按小时 / Windows 原生 ncu。

不通过就没有硬件计数器证据——所以本仓库改用**间接论证**（`-Xptxas -v` 的寄存器数、
SMEM 吞吐的物理上限、nsys 的 API 层 launch 计数），`cuda_gemm/ncu_collect.sh` 会探测并直接失败。
缺哪几张图、用什么替代，见 [docs/data_availability.md](docs/data_availability.md)。

"""common —— 跨模块共用的复现基础设施（环境指纹、计时、结果落盘）。

设计约束：
- 只被 triton_ops / vllm_integration / benchmarks / profiling 单向引用，
  不反向依赖任何业务模块，保证任何一层出问题都不阻塞其他层。
- 所有函数在无 GPU 环境下必须降级运行，不允许抛异常（smoke 目标依赖这一点）。

注意：这里**不做任何 re-export**。曾经写过
`from common.env import collect as collect_env`，结果 `python -m common.env`
会触发 "found in sys.modules after import of package" 的 RuntimeWarning
（包初始化先导入了 env，再由 -m 执行一次）。各处一律显式
`from common.env import ...` / `from common import io`。
"""

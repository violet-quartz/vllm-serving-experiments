# vLLM 大模型服务部署实验

本仓库基于 vLLM 引擎部署大模型服务，并围绕推理优化开展一系列实验，旨在实践常见的推理优化方法并观察其实际效果。

## 1 实验列表

| 实验 | 说明 | 文档 |
| --- | --- | --- |
| 001 性能估算与实测 | 估算 Qwen3-8B（BF16）在 H100 SXM 80GB 上的 decode 耗时、吞吐量和 KV Cache 占用，并设计 vLLM 压测进行对照 | [实验笔记](experiments/001_perf_estimation_and_measure/notes.md) |
| 并发性能压测 | 压测不同并发下的服务性能数据 | [experiments/exp_concurrency_performance.md](experiments/exp_concurrency_performance.md) |
| fp8 量化模型对比 | 对比模型量化前后的性能、精度与能耗 | [experiments/exp_quantized_model.md](experiments/exp_quantized_model.md) |
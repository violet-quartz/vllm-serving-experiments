# Experiment 001 — 

## 理论估算

### 选定模型和卡

GPU: H100 SXM 80GB
HBM Bandwidth: 3.35 TB/s

Model: Qwen3-8B, BF16

| 参数 | Qwen3-8B |
|---|---:|
| Total Parameters | 8.2B |
| Non-Embedding Parameters | 6.95B |
| Transformer Layers | 36 |
| Hidden Size | 4096 |
| Q Heads / KV Heads | 32 / 8 |
| Head Dimension | 128 |
| Intermediate Size | 12288 |

### batch=1 时， decode 的 TPOT 估算

模型进行 decode 时，当 batch = 1 时，应该是 memory_bound， 因此 TPOT 可以用 数据搬运量 / HBM bandwith 去估算。

数据搬运量：
- 模型权重，无需包括 Input Embedding Parameters 
Qwen3-8B 的 tie_word_embeddings=false，意味着 Input Embedding 和 Output LM Head 是两套独立参数，Output LM Head 的参数是需要读的，Qwen3-8B 的 Non-Embedding Parameters 是除去 Input Embedding 和 Output LM Head 之外的参数，真正需要读取的参数量为 
8.2B - vocab_size * hidden_size = 7.57B

7.57 * 10^9 * 2 bytes = 15.14 GB
- KV cache = layer_num * batch_size * seq_len * 2 * KV_Heads * Head_Dimension * 2 bytes = 36 * batch_size * seq_len * 2 * 8 * 128 * 2 bytes = batch_size * seq_len * 147456 bytes

当 batch = 1 时，假设 seq_len = 4096，则

数据搬运量 / HBM bandwith = （模型非 embedding 权重 + kv cache）/ (3.35TB/s) = 4.70ms

所以当 batch=1 时，理论估算 TPOT 为 4.33ms。
这个估算值忽略了以下要素：
1. 忽略了新 Token 的 KV 写入、Activation 读写以及其他临时数据
2. 实际能达到的 HBM 带宽占峰值的百分之几
3. KV 读写和权重读取可能与计算、其他内存活动发生重叠
4. kernel launch 以及 CPU 调度开销

### batch size 增大到多少时，decode 阶段会从 memory-bound 转为 compute-bound

随着 batch size 的增加，decode 阶段的计算量增加，可以通过计算算术强度(Arithmetic Intensity)估计一下何时会从 memory-bound 转为 compute-bound。

AI = FLOPs / Bytes Transferred

当 AI < Peak FLOPS / Peak Bandwidth 时，通常处于 Memory-bound 区域，反之可能进入 Compute-bound 区域。

对于 H100 SXM 80GB，

| 指标 | 理论峰值 |
|---|---:|
| BF16 Tensor Core（Dense） | 989 TFLOPS |
| HBM Bandwidth | 3.35 TB/s |

BF16 Tensor Core 临界 AI = 295 FLOPs/Byte

在模型推理过程中，有 GEMM 部分，也有 Attention 部分，我们分开来看。

对于 GEMM 部分，Y = XW，其中 W.shape=[K, N], X.shape=[batch_size, K]，
- 矩阵乘法的计算量： batch_size * 2 * K * N FLOPs
- HBM Bytes： 2 * K * N + 2 * batch_size * K + 2 * batch_size * N Bytes
AI = (batch_size * K * N) / (K * N + batch_size * K + batch_size * N)

当 batch_size 较小时，batch_size * K + batch_size * N 要远小于 K * N，所以 AI 约等于 batch_size，所以可以近似说当 batch_size 到达 295 时，从 memory-bound 转向 compute-bound。

对于 Qwen3-8B 中的 MLP，K=4096，N=12288，带入公式

(batch_size * 4096 * 12288) / (4096 * 12288 + batch_size * 4096 + batch_size * 12288) = 295 

batch_size≈326.34

所以，对于 GEMM 部分，当 batch_size 超过 326 时，从 memory bound 转为 compute bound。

对于 Decode 的 Attention 部分，Q.shape=[1,head_dim], K 和 V 的 shape 为 [seq_len, head_dim]，
- Attention 主要两次矩阵乘法的计算量：2 * head_dim * seq_len + 2 * head_dim * seq_len = 4 * head_dim * seq_len

FLOPs of Attention = 4 * batch_size * seq_len * Q_heads * head_dim 

- HBM Bytes：
Batch 中的每个请求都有自己的 KV Cache
2 * 2 * batch_size * KV_heads * seq_len * head_dim Bytes

AI = (4 * batch_size * seq_len * Q_heads * head_dim) / (2 * 2 * batch_size * KV_heads * seq_len * head_dim) = 4 FLOPs/Byte

Attention 部分的算术强度与 batch_size 无关，随着 batch_size 的增大，attention 部分仍然是 memory-bound。

### 估算 batch size 的最大理论值

上面我们算出，对于 GEMM 部分，当 batch_size 超过 326 时，从 memory bound 转为 compute bound。

假设 seq_len = 4096, 单个 request 的 KV cache 量为 = 2 * 2 * 36 * 8 * 4096 * 128 = 0.604 GB，

当 batch_size = 326 时，总的 KV cache 量 ≈ 226 GB，超过显存容量。所以我们需要在考虑显存容量的情况下，估算最大并发数的理论值。

H100 显存 80GB，设 gpu_memory_utilization 为 0.9，激活值和 CUDA Graph 开销粗略按模型权重的 12.5% （10%-15%）估计，

KV cache 可用的显存 = 80GB * gpu_memory_utilization - 模型权重 * 1.125 = 80 * 0.9 - 8.2 * 2 * 1.125 = 53.55 GB

已知 seq_len=4096时，单个 request 的 KV cache 量为 0.604GB，所以 batch size 的最大理论值为 53.55 / 0.604，约等于 88。 


### 吞吐量估算


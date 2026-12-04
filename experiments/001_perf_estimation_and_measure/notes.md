# Experiment 001 — 性能估算与实测

## 1. 目标

在给定的 GPU 和模型下，对吞吐量、TPOT、KV Cache 占用等指标进行理论估算，之后进行实际压测，对比理论值和实测值。

## 2. 环境

- GPU: H100 SXM 80GB （HBM Bandwidth: 3.35 TB/s）
- Model: Qwen3-8B, BF16

| 参数 | Qwen3-8B |
|---|---:|
| Total Parameters | 8.2B |
| Non-Embedding Parameters | 6.95B |
| Transformer Layers | 36 |
| Hidden Size | 4096 |
| Q Heads / KV Heads | 32 / 8 |
| Head Dimension | 128 |
| Intermediate Size | 12288 |

## 3. 理论估算
### 3.1 batch=1 时， decode 的 TPOT 估算

模型进行 decode 时，当 batch = 1 时，应该是 memory_bound， 因此 TPOT 可以用 数据搬运量 / HBM bandwith 去估算。

数据搬运量：
- 模型权重，无需包括 Input Embedding Parameters 
Qwen3-8B 的 tie_word_embeddings=false，意味着 Input Embedding 和 Output LM Head 是两套独立参数，Output LM Head 的参数是需要读的，Qwen3-8B 的 Non-Embedding Parameters 是除去 Input Embedding 和 Output LM Head 之外的参数，真正需要读取的参数量为 
8.2B - vocab_size * hidden_size = 7.57B

7.57 * 10^9 * 2 bytes = 15.14 GB
- KV cache = layer_num * batch_size * seq_len * 2 * KV_Heads * Head_Dimension * 2 bytes = 36 * batch_size * seq_len * 2 * 8 * 128 * 2 bytes = batch_size * seq_len * 147456 bytes

当 batch = 1 时，假设 seq_len = 4096，则

数据搬运量 / HBM bandwith = （模型非 embedding 权重 + kv cache）/ (3.35TB/s) = 4.70ms

所以当 batch=1 时，理论估算 TPOT 为 4.70ms。
这个估算值忽略了以下要素：
1. 忽略了新 Token 的 KV 写入、Activation 读写以及其他临时数据
2. 实际能达到的 HBM 带宽占峰值的百分之几
3. KV 读写和权重读取可能与计算、其他内存活动发生重叠
4. kernel launch 以及 CPU 调度开销

### 3.2 batch size 增大到多少时，decode 阶段会从 memory-bound 转为 compute-bound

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

可以看到 4 实际上是 GQA 的分组大小 (Group Size), GQA 提高 Attention Arithmetic Intensity 的本质就是增加 KV 数据的复用程度。类似的技术还有 MLA（通过压缩和跨 Head 共享 KV）、投机解码（通过多个 Query Token 复用 KV Cache）、前缀共享（跨 Request 复用 KV Cache）。


### 3.3 估算 batch size 的最大理论值

上面我们算出，对于 GEMM 部分，当 batch_size 超过 326 时，从 memory bound 转为 compute bound。

假设 seq_len = 4096, 单个 request 的 KV cache 量为 = 2 * 2 * 36 * 8 * 4096 * 128 = 0.604 GB，

当 batch_size = 326 时，总的 KV cache 量 ≈ 197 GB，超过显存容量。所以我们需要在考虑显存容量的情况下，估算最大并发数的理论值。

H100 显存 80GB，设 gpu_memory_utilization 为 0.9，激活值和 CUDA Graph 开销粗略按模型权重的 12.5% （10%-15%）估计，

KV cache 可用的显存 = 80GB * gpu_memory_utilization - 模型权重 * 1.125 = 80 * 0.9 - 8.2 * 2 * 1.125 = 53.55 GB

已知 seq_len=4096时，单个 request 的 KV cache 量为 0.604GB，所以 batch size 的最大理论值为 53.55 / 0.604，约等于 88。 


### 3.4 吞吐量估算

给定 GPU 为 H100 SXM 80GB， 模型为 Qwen3-8B，通过我们上面的推导可以看出，在 batch size 达到理论最大并发 88 时，仍然是 memory-bound 的，所以 decode 阶段的单步耗时模型可以用下面的公式近似：

$$
T(b) \approx \frac{W + b \cdot s \cdot \text{kv\_per\_token}}{BW}
$$

即“数据量 / 显存带宽”，其中 W 为模型权重（去掉 embedding 参数）数据量，b 为 batch size，s 为 seq_len，s * kv_per_token 为每个请求的 KV Cache 读取量，BW 为显存带宽。

进一步的，可以用下面的公式计算吞吐量

$$
\frac{b}{T(b)}
$$

估算使用 $W = 15.14\,\text{GB}$、$s = 4096$、每 token 的 KV Cache 读取量 147456 bytes，以及 $BW = 3.35\,\text{TB/s}$。吞吐按舍入前的单步耗时计算。


| Batch size $b$ | 单步耗时（ms） | TPOT（ms/token） | 吞吐量（tokens/s） | KV Cache 占用（GB） |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4.70 | 4.70 | 212.78 | 0.604 |
| 8 | 5.96 | 5.96 | 1341.89 | 4.832 |
| 32 | 10.29 | 10.29 | 3110.19 | 19.327 |
| 64 | 16.06 | 16.06 | 3985.52 | 38.655 |
| 88（理论最大并发） | 20.39 | 20.39 | 4316.87 | 53.150 |

表中的 TPOT 指同一请求相邻输出 token 之间的平均耗时。每个请求在一次 decode step 中生成 1 个 token，因此这里的 TPOT 等于单步耗时 $T(b)$。整个 batch 的吞吐量仍按 $b/T(b)$ 计算。KV Cache 占用按 $b \cdot 4096 \cdot 147456$ 字节计算，使用十进制 GB（$1\,\text{GB} = 10^9$ 字节）。

随着 batch 的增大，吞吐量（决定成本）增大，但是 TPOT （决定用户体验）也在变大，成本和用户体验存在 tradeoff。

![Qwen3-8B 在 H100 SXM 80GB 上的理论 decode 吞吐曲线，圆点对应表中的五个 batch size](theoretical_decode_throughput.png)

可以看到随着 batch_size 的增大，吞吐曲线变平。

$$
\operatorname{Throughput}(b) \approx
\frac{b \cdot BW}{W + b \cdot s \cdot \text{kv\_per\_token}}
$$

当 Batch 很小时，b * s * kv_per_token << W，吞吐量近似随 Batch 线性增长。

$$
\operatorname{Throughput}(b) \approx \frac{b \cdot BW}{W}
$$

当 Batch 很大时，b * s * kv_per_token >> W， 吞吐量接近饱和，这时的主要瓶颈从权重读取转向 KV Cache 读取。

$$
\operatorname{Throughput}(b) \approx \frac{BW}{s \cdot \text{kv\_per\_token}}
$$


## 4. 压测实验设计

### 4.1 输入输出长度

上面我们在理论推算中，设定 decode 阶段 seq_len 为 4096，得到的 decode 阶段的吞吐，在实际压测实验中如何模拟这个值？

用 4032 个输入 token + 128 个输出 token 对齐笔记里的 seq_len=4096。首个输出 token 由 prefill 产生，之后的 127 次 decode forward 所见的上下文长度从 4033 增长到 4159，平均恰好是 4096。

但是上面这种设置难以达到我们估算的吞吐量，因为上面的估算的是纯 Decode 阶段的理论吞吐量，而实际 Serving 的 GPU 时间还需要分配给 Prefill。

#### 4.1.1 一个请求的 Prefill 需要多少 FLOPs

已知

| 参数 | 数值 |
|---|---:|
| 输入长度 S | 4032 |
| 输出长度 O | 128 |
| Transformer 层数 L | 36 |
| Hidden size H | 4096 |
| Transformer 主体参数量 P | 约 6.95B |
| 精度 | BF16 |

F_prefill = F_linear + F_attention

对于模型中的 Linear 层，每个权重参数参与一次乘法和一次加法。

F_linear ≈ 2PS ≈ 56.04 TFLOPs

这里使用 Transformer 主体参数量，而不是完整的 8.2B 参数量，因为：
- Input Embedding 是查表操作。
- 普通生成场景下，Prefill 通常只需要对最后一个位置计算完整 LM Head logits。
- LM Head 最后一个位置的计算量相对整个 Prefill 很小。

之前我们推导过，Decode 中一个 Query 对 s 个历史 Token 执行 Attention，计算量为 4sH，
而 Prefill 中，每个 Token 都需要执行 Attention。

由于是 Causal Attention，

- 第一个 Token 关注 1 个 Token
- 第二个 Token 关注 2 个 Token
- 第 S 个 Token 关注 S 个 Token

所以， 

F_attention_per_layer = 4 * H * (1 + 2 + ... + S) = 2HS(S+1)

F_attention = 2LHS(S+1) ≈ 4.80 TFLOPs

F_prefill = F_linear + F_attention ≈ 56.04 + 4.80 = 60.84 TFLOPS

这里暂时忽略 RMSNorm、RoPE、Softmax、SwiGLU 等辅助计算，以及实际 Kernel 的 padding 等额外计算量.

#### 4.1.2 b=88 时，考虑 Prefill 后吞吐量是多少？

首先我们计算单个请求的 GPU 时间：

Prefill 阶段总计算量，F_prefill_batch = b * F_prefill = 88 * 60.84 TFLOPs

假设 H100 的有效算力仍然是 500 TFLOP/s，

Prefill 的计算时间 T_prefill_batch = F_prefill_batch / 500 = 10.708 s

将这段 GPU 时间摊到 88 个请求上，

T_prefill_amortized = T_prefill_batch / b = 10.708 / 88  = 121.7ms

Decode 阶段，单步耗时 20.39 ms，一个请求生成 128 个 token，需要执行 127 次普通 Decode，

T_decode_latency = 127 * 20.39 ≈ 2590 ms

将这段 GPU 时间摊到 88 个 请求上，

T_decode_amortized = T_decode_latency / 88 ≈ 29.43 ms

单个请求吐出 128 token 的 GPU 时间成本：

T_amortized = T_prefill_amortized + T_decode_amortized = 151.13 ms

因此，计入 prefill 成本后吞吐量为

Throughput = 128 / 0.15113 = 847 tokens/s

需要注意，847 tokens/s 也不是严格的吞吐量上限。Chunked Prefill 可以把计算密集型 Prefill 和访存密集型 Decode 放在同一个 Batch 中执行，两者的成本不一定完全相加。

但这个估算已经足以说明，直接拿当前负载的端到端输出吞吐量与纯 Decode 的 4316 tokens/s 比较是不合理的。

#### 4.1.3 如何调整方案与理论估算进行对照

不再直接比较端到端 Output Throughput，而是比较 TPOT

对于单个请求：TPOT = (E2EL - TTFT) / (O - 1)

由于减去了 TTFT，当前请求自身的 Prefill 耗时通常不再计入 TPOT。

但是请求的 TPOT 仍会受其他请求的 prefill 干扰。vLLM V1 默认在可用时启用 chunked prefill。调度器先安排 decode，再用剩余 token 预算放入 prefill chunk，因此同一步仍可能混跑，拉长该步的 token 间隔。

一次提交 b 个请求，测量期间不补新请求。用逐步日志筛选 prefill 请求数为 0、decode 请求数为 b 的迭代，取这些步的平均耗时对照表中的 T(b)。

### 4.2 压测方法

通过 --max-concurrency 控制并发数。

```shell
vllm bench serve \
  --backend vllm \
  --endpoint /v1/completions \
  --model Qwen/Qwen3-8B \
  --dataset-name random \
  --random-input-len 4032 \
  --random-output-len 128 \
  --random-range-ratio 0 \
  --ignore-eos \
  --max-concurrency 32 --num-prompts 32 --request-rate inf
```


### 4.3 对照方法

每档一次提交目标 batch size 个请求，测量期间不补新请求。启用 `--enable-logging-iteration-details`，选取逐步日志中 prefill 请求数为 0、decode 请求数稳定的迭代。记录实际 decode batch size、有效步数和平均上下文长度。完整的一批 127 次 decode 的平均上下文长度为 4096。如果只截取其中一段，用该段实际平均上下文长度重算理论值。如果没有形成目标并发的纯 decode 窗口，就在备注中记录原因。若有较低并发的稳定窗口，按实际 batch size 重算理论值。

| 理论值 | 对应的实测指标 |
| --- | --- |
| Batch size $b$ | 逐步日志中的 decode 请求数（generation requests），以纯 decode 窗口为准。 |
| 单步耗时 $T(b)$ | 同一窗口内的服务端 decode 迭代平均耗时。 |
| 单请求 TPOT | 同一窗口内，同一请求相邻输出 token 的时间间隔（ITL）均值。用流式时间戳计算时，两个 token 都须落在该窗口内，并同时记录 p95 ITL。 |
| 吞吐量 $b/T(b)$ | 同一窗口内生成的 token 总数除以该窗口的总耗时。整场输出吞吐单独记录，用于描述包含 prefill 和调度的端到端表现。 |
| KV Cache 占用 | 用服务端已用 KV blocks × 每 block 字节数，或用 `vllm:kv_cache_usage_perc` × 实际 KV 池容量，估算同一窗口的平均占用。容量判断另看峰值占用。实测值可能包含 block 取整和其他缓存占用。 |
| 最大 batch size | 试验中能稳定形成纯 decode 窗口且未发生 preemption 的最大实测 batch size，按实测峰值上下文长度核对 KV 容量。 |

等待队列峰值和 preemption 计数增量按整轮压测记录。逐步日志用于确认哪些迭代混入了 chunked prefill，混合迭代应从纯 decode 统计中剔除。


### 4.4 实测指标如何读

测时看 /metrics 的 Running 和 Waiting，压测前后比较 Preemption 计数器。要确认理论曲线里的 b，再看逐步日志里的 generation requests。

服务端的周期性 INFO 日志也会输出 Running、Waiting 和 KV cache usage。测 b=88 时，Running=88 只能确认调度器里有 88 个活跃请求。要确认同一步确实有 88 条序列在 decode，可在支持该选项的版本里启动服务时加 --enable-logging-iteration-details，找 context requests 为 0、generation requests 为 88 的迭代。


## 5 实测结果表

| 目标 batch size | 实际 decode batch size | 有效步数 | 平均上下文长度 | 平均单步耗时（ms） | 单请求 TPOT（ms/token） | p95 ITL（ms） | 纯 decode 吞吐量（tokens/s） | KV 占用均值 / 峰值（GB） | 等待队列峰值 | Preemption 增量 | 备注 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | | | | | | | | | | | |
| 8 | | | | | | | | | | | |
| 32 | | | | | | | | | | | |
| 64 | | | | | | | | | | | |
| 88 | | | | | | | | | | | |
| 96 | | | | | | | | | | | |
| 128 | | | | | | | | | | | |



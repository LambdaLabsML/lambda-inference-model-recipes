# moonshotai/Kimi-K3 — 16×B200 (multi-node vLLM)

Deploy **Kimi K3** (2.8T-param MXFP4 MoE, Kimi Delta Attention + Gated MLA, 1M context)
on **16× NVIDIA B200** — two 8×B200 nodes served as **one replica** with `TP=8` inside
each node and `PP=2` across the two nodes, using vLLM's native multi-node launcher (no
Ray/LWS). The ~1.56 TB checkpoint (96 shards) fits on no single node, hence the two-node
replica.

> This recipe targets plain B200 nodes with **no cross-node NVLink** (InfiniBand/RoCE
> between nodes). The vendor's recommended substrate is 8×B300 or GB300 NVL72; on a single
> NVLink domain you'd use `TP=16` instead. Everything here runs from `kubectl`.

## Prerequisites

- **2 GPU nodes, 8× NVIDIA B200 each** (16 GPUs), one Kubernetes cluster, fast node-to-node
  RDMA (InfiniBand or RoCE).
- **NVIDIA GPU Operator + Network Operator** (GPU node labels + an RDMA device plugin).
- A **ReadWriteMany** storage class with **~1.9 TB** free for the checkpoint.
- The pre-release image **`vllm/vllm-openai:kimi-k3`** (min vLLM 0.27.0).

## Adapt to your cluster

Every cluster-specific value is marked `# EDIT:` in the manifests. The essentials:

| Where | Field | Set to |
|---|---|---|
| `manifests/10-model-cache.yaml` | `storageClassName` | your RWX storage class |
| `manifests/30-vllm-serve.yaml` | `nodeSelector: nvidia.com/gpu.product` | your B200 node label |
| `manifests/30-vllm-serve.yaml` | `resources … rdma/…` | your RDMA device-plugin resource name |
| `manifests/30-vllm-serve.yaml` | `NCCL_IB_HCA` | your fast RDMA HCAs (e.g. `ibstat`) |
| `manifests/30-vllm-serve.yaml` | `replicas` / `podAntiAffinity` | assumes exactly 2 nodes × 8 GPUs |

## Deploy

```bash
kubectl apply -f manifests/00-namespace.yaml
kubectl apply -f manifests/10-model-cache.yaml      # ~1.9 TB RWX PVC
kubectl apply -f manifests/20-model-download.yaml   # snapshot_download, verifies 96 shards
kubectl apply -f manifests/30-vllm-serve.yaml       # 2-pod StatefulSet + headless + API Service
kubectl -n kimi-k3 rollout status statefulset/kimi-k3 --timeout=60m
```

The serving init container blocks on the download marker
(`/models/Kimi-K3/.download-complete-96shards`), so all four can be applied up front.
Only **rank-0** (`kimi-k3-0`) serves the OpenAI API; the `kimi-k3` ClusterIP Service
routes to it. Rank-1 is a `--headless` worker.

## Verify

```bash
kubectl -n kimi-k3 port-forward svc/kimi-k3 8000:8000 &
curl -s http://localhost:8000/v1/models        # expect "kimi-k3"
```

## Benchmark

Runs in-cluster from a no-GPU client pod (mounts the model PVC read-only for the tokenizer):

```bash
kubectl apply -f manifests/40-benchmark-client.yaml
kubectl -n kimi-k3 cp run-kimi-bench.sh kimi-k3-benchmark-client:/tmp/run-kimi-bench.sh
kubectl -n kimi-k3 exec kimi-k3-benchmark-client -- bash /tmp/run-kimi-bench.sh smoke
kubectl -n kimi-k3 exec kimi-k3-benchmark-client -- bash /tmp/run-kimi-bench.sh baseline
kubectl -n kimi-k3 cp kimi-k3-benchmark-client:/results ./results
```

`run-kimi-bench.sh` presets: `smoke` (4 prompts, warmup) and `baseline` (600 prompts ×
32k in / 2k out, conc 128). The Lambda card's headline number uses the standard 8k in /
2k out, 512 prompts, conc 32 workload.

### Reference result (standard workload, this recipe)

16× B200, TP8+PP2, no speculative decoding, CUDA graphs on — 8192 in / 2048 out, 512
prompts, 32 concurrent:

| Gen. throughput | Per-user gen. | Total throughput | TTFT (mean) | TPOT (mean) | ITL (mean) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 298.33 tok/s | 9.32 tok/s | 1,491.65 tok/s | 9,425.53 ms | 102.66 ms | 102.61 ms |

## Why TP8+PP2 (and the off-NVLink flags)

On plain B200 there is no cross-node NVLink, so a 16-way tensor-parallel all-reduce every
layer would traverse InfiniBand and stall. `PP=2` crosses the node boundary once per token
(point-to-point) while `TP=8` keeps all-reduces on each node's NVLink. The image's default
Blackwell profile assumes an NVL72 single-NVLink domain, so three NVL72-only paths must be
disabled or the group deadlocks on the first collective (all set in `30-vllm-serve.yaml`):

| Setting | Why |
|---|---|
| `VLLM_USE_V2_MODEL_RUNNER=0` | v2 runner crashes under load + OOMs (~130 GiB/GPU) here; `0` → stable, ~96.5 GiB/GPU |
| `VLLM_ALLREDUCE_USE_FLASHINFER=0` | else FlashInfer selects the MNNVL all-reduce and hangs (no cross-node NVLink) |
| `VLLM_ENABLE_K3_LATENT_MOE_TAIL_FUSION=0` | latent-MoE tail fusion needs CUDA symmetric memory (NVL72 domain) |
| `--disable-custom-all-reduce` | custom all-reduce is NVLink-only |
| `--distributed-timeout-seconds 3600` | NCCL watchdog otherwise kills the long 2-node weight load / warmup |
| `--kernel-config '{"enable_cutedsl_warmup":false,"enable_jit_warmup":false}'` | skips a ~24-min warmup spin; kernels JIT on first request |
| `NCCL_IB_HCA` + `IPC_LOCK` capability | steer NCCL to the fast IB rails; IPC_LOCK is required for RDMA memory registration |

## Files

```
manifests/     00 namespace · 10 model-cache PVC · 20 model-download Job · 30 vLLM serve · 40 bench client
diagnostics/   60 single-node TP8 fit test · 70 standalone 16-rank NCCL all-reduce test
run-kimi-bench.sh
```

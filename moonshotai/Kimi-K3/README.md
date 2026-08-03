# moonshotai/Kimi-K3 — two-node NVIDIA HGX B200 deployment

Deploy **Kimi K3** (2.8T-param MXFP4 MoE, Kimi Delta Attention + Gated MLA, 1M context)
on two **NVIDIA HGX B200 systems** (eight NVIDIA Blackwell GPUs each), served as **one
text-only replica** with `TP=8` inside each node and `PP=2` across nodes. The deployment
uses vLLM's native multi-node launcher (no Ray/LWS). The ~1.56 TB checkpoint (96 shards)
fits on no single node.

> This recipe targets Lambda Managed Kubernetes on a 1-Click Cluster, with no cross-node
> NVLink. Nodes communicate over InfiniBand. NVIDIA HGX B300 or NVIDIA GB300 NVL72 systems
> use a different topology; this recipe is specifically the off-NVLink B200 path.

## Prerequisites

- **2 NVIDIA HGX B200 nodes** (16 GPUs) with fast node-to-node RDMA.
- **NVIDIA GPU Operator + NVIDIA Network Operator**. Lambda installs both.
- **~1.9 TB** free in the `lambda-nfs-retain` ReadWriteMany storage class.
- The pre-release image **`vllm/vllm-openai:kimi-k3`** (min vLLM 0.27.0).

## Lambda defaults and other clusters

The manifests are ready for Lambda Managed Kubernetes. Change these only for another
cluster:

| Where | Field | Set to |
|---|---|---|
| `manifests/10-model-cache.yaml` | `storageClassName` | an RWX storage class |
| `manifests/30-vllm-serve.yaml` | `nodeSelector: nvidia.com/gpu.product` | your B200 node label |
| serve + diagnostic manifests | `rdma/rdma_shared_device_a` | your RDMA device-plugin resource |
| serve + diagnostic manifests | `NCCL_IB_HCA` | your fast RDMA HCAs |

The topology assumes exactly two nodes with eight GPUs each. Do not change `replicas`, TP,
or PP independently.

## Deploy

```bash
kubectl apply -f manifests/00-namespace.yaml
kubectl apply -f manifests/10-model-cache.yaml      # ~1.9 TB RWX PVC
kubectl apply -f manifests/20-model-download.yaml   # snapshot_download, verifies 96 shards
kubectl apply -f manifests/30-vllm-serve.yaml       # 2-pod StatefulSet + headless + API Service
kubectl -n kimi-k3 rollout status statefulset/kimi-k3 --timeout=120m
```

The download is pinned to Hugging Face revision
`9f62e4e9fffbd0a83ddd60e1c209d828994b3569`. The serving init container blocks on its
revision-keyed completion marker, so all four manifests can be applied up front.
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
kubectl -n kimi-k3 exec kimi-k3-benchmark-client -- bash /tmp/run-kimi-bench.sh benchmark
kubectl -n kimi-k3 cp kimi-k3-benchmark-client:/results ./results
```

`benchmark` reproduces the published workload: 8192 input tokens, 2048 output tokens, 512
prompts, unlimited request rate, and at most 32 concurrent requests. `smoke` uses the same
input and output lengths with four prompts and at most four concurrent requests.

### Reference result (standard workload, this recipe)

Two HGX B200 systems, TP8+PP2, no speculative decoding, CUDA graphs on — 8192 in /
2048 out, 512 prompts, unlimited request rate, 32 maximum concurrent requests:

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

## Troubleshooting

Use the standalone 16-rank all-reduce to distinguish an RDMA/NCCL problem from a vLLM or
recipe problem. It uses the same image, RDMA resource, and rail selection as serving but
does not run vLLM or require the model download:

```bash
kubectl apply -f diagnostics/70-nccl-allreduce.yaml
kubectl -n kimi-k3 logs -f statefulset/kimi-k3-nccl
kubectl delete -f diagnostics/70-nccl-allreduce.yaml
```

## Files

```
manifests/     00 namespace · 10 model-cache PVC · 20 model-download Job · 30 vLLM serve · 40 bench client
diagnostics/   70 standalone 16-rank NCCL all-reduce fabric test
run-kimi-bench.sh
```

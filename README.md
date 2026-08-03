# lambda-inference-model-recipes

More advanced recipes for lambda inference-models — https://lambda.ai/inference-models

Reproducible, `kubectl`-only deployment recipes for serving open-weights models on Lambda
NVIDIA Blackwell hardware. Each recipe is a self-contained set of Kubernetes manifests plus
a benchmark harness, templatized so you can adapt it to your own cluster (storage class,
GPU node labels, RDMA fabric).

Recipes are namespaced by their Hugging Face model id, matching the model's inference page slug:

```
<org>/<model>/
├── README.md          # deploy + adapt + benchmark
├── manifests/         # kubectl apply, in order
├── diagnostics/       # optional bring-up / fabric tests
└── run-*-bench.sh
```

## Recipes

| Model | Hardware | Notes |
|---|---|---|
| [`moonshotai/Kimi-K3`](moonshotai/Kimi-K3) | 16× B200 (2 nodes) | 2.8T MXFP4 MoE; multi-node vLLM `TP=8`+`PP=2`, no NVLink between nodes |

## Conventions

- **`kubectl` only** — no bespoke CLIs. Cluster-specific values are marked `# EDIT:` in every manifest.
- **Adapt before applying** — defaults match Lambda's fabric; see each recipe's "Adapt to your cluster".
- **Pinned images** — recipes reference specific (often pre-release) vLLM images; check the recipe README.

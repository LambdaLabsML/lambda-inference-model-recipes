#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
KUBECTL="${KUBECTL:-kubectl}"

wait_for_group() {
  local namespace="$1"
  "${KUBECTL}" -n "${namespace}" rollout status statefulset/kimi-k3 --timeout=120m
}

render_empty() {
  # The overlay intentionally reuses the production StatefulSet as its base.
  "${KUBECTL}" kustomize "${ROOT_DIR}/empty-test" \
    --load-restrictor LoadRestrictionsNone
}

verify_empty_api() {
  "${KUBECTL}" -n kimi-k3-empty exec -i kimi-k3-0 -c vllm -- /usr/bin/python3 -S - <<'PY'
import json
import urllib.request

models = json.load(urllib.request.urlopen("http://localhost:8000/v1/models", timeout=10))
assert any(model["id"] == "kimi-k3" for model in models["data"]), models

request = urllib.request.Request(
    "http://localhost:8000/v1/completions",
    data=json.dumps({
        "model": "kimi-k3",
        "prompt": "test",
        "max_tokens": 256,
        "ignore_eos": True,
    }).encode(),
    headers={"Content-Type": "application/json"},
)
response = json.load(urllib.request.urlopen(request, timeout=600))
assert response.get("choices"), response
assert response["usage"]["completion_tokens"] == 256, response["usage"]
print("EMPTY_WEIGHT_TEST_PASS")
PY
}

verify_no_restarts() {
  local restarts
  restarts="$("${KUBECTL}" -n kimi-k3-empty get pods \
    -l app.kubernetes.io/name=kimi-k3-vllm \
    -o jsonpath='{range .items[*]}{.metadata.name}={.status.containerStatuses[0].restartCount}{"\n"}{end}')"
  printf '%s\n' "${restarts}"
  if grep -Eq '=[1-9][0-9]*$' <<<"${restarts}"; then
    echo "empty-weight test failed: a vLLM container restarted" >&2
    return 1
  fi
}

case "${1:-}" in
  setup)
    "${KUBECTL}" apply --dry-run=client \
      -f "${ROOT_DIR}/manifests/00-namespace.yaml" \
      -f "${ROOT_DIR}/manifests/10-model-cache.yaml"
    "${KUBECTL}" apply -f "${ROOT_DIR}/manifests/00-namespace.yaml"
    "${KUBECTL}" apply --dry-run=server \
      -f "${ROOT_DIR}/manifests/10-model-cache.yaml"
    "${KUBECTL}" apply -f "${ROOT_DIR}/manifests/10-model-cache.yaml"
    ;;
  test-empty)
    render_empty | "${KUBECTL}" apply --dry-run=client -f -
    "${KUBECTL}" apply -f "${ROOT_DIR}/empty-test/namespace.yaml"
    render_empty | "${KUBECTL}" apply --dry-run=server -f -
    render_empty | "${KUBECTL}" apply -f -
    wait_for_group kimi-k3-empty
    verify_no_restarts
    verify_empty_api
    verify_no_restarts
    ;;
  clean-empty)
    "${KUBECTL}" delete namespace kimi-k3-empty --ignore-not-found
    ;;
  run-full)
    "${KUBECTL}" delete namespace kimi-k3-empty --ignore-not-found
    "${KUBECTL}" apply -f "${ROOT_DIR}/manifests/20-model-download.yaml"
    "${KUBECTL}" -n kimi-k3 wait --for=condition=complete \
      job/kimi-k3-model-download-9f62e4e9 --timeout=48h
    "${KUBECTL}" apply --dry-run=server \
      -f "${ROOT_DIR}/manifests/30-vllm-serve.yaml" \
      -f "${ROOT_DIR}/manifests/40-benchmark-client.yaml"
    "${KUBECTL}" apply -f "${ROOT_DIR}/manifests/30-vllm-serve.yaml"
    "${KUBECTL}" apply -f "${ROOT_DIR}/manifests/40-benchmark-client.yaml"
    wait_for_group kimi-k3
    ;;
  *)
    echo "usage: $0 {setup|test-empty|clean-empty|run-full}" >&2
    exit 2
    ;;
esac

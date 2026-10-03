#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
ENV_FILE="${HOME}/.codex/.env"

if [[ -f "$ENV_FILE" ]]; then
  set -a
  source "$ENV_FILE"
  set +a
fi

for dataset in cora citeseer; do
  if [[ "$dataset" == "cora" ]]; then
    name="Cora"
  else
    name="CiteSeer"
  fi
  target="$PROJECT_DIR/data/$name/raw"
  mkdir -p "$target"
  for suffix in x tx allx y ty ally graph test.index; do
    file="ind.${dataset}.${suffix}"
    [[ -s "$target/$file" ]] && continue
    curl --fail --location --retry 3 --connect-timeout 10 --max-time 120 \
      "https://github.com/kimiyoung/planetoid/raw/master/data/$file" \
      --output "$target/$file"
  done
done

python -c "from torch_geometric.datasets import Planetoid; [Planetoid('$PROJECT_DIR/data', name) for name in ('Cora', 'CiteSeer')]"
echo "Cora and CiteSeer are ready under $PROJECT_DIR/data"

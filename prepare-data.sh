#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$ROOT/data"

(cd "$DATA_DIR" && sha256sum -c planetoid.sha256)
if [[ "${1:-}" == "--small-only" ]]; then
  exit 0
fi
if [[ "${1:-}" == "--link-only" ]]; then
  SRC_DIR="${2:-}"
  if [[ -z "$SRC_DIR" || ! -d "$SRC_DIR" ]]; then
    echo "Usage: bash prepare-data.sh --link-only <existing_data_dir>" >&2
    exit 1
  fi
  SRC_ABS="$(cd "$SRC_DIR" && pwd)"
  for ds in xxxogbn-arxiv xxxflickr xxxreddit; do
    if [[ ! -d "$SRC_ABS/$ds" ]]; then
      echo "Missing directory: $SRC_ABS/$ds" >&2
      exit 1
    fi
    ln -sfn "$SRC_ABS/$ds" "$DATA_DIR/$ds"
  done
elif [[ "${1:-}" == "--check-only" ]]; then
  :
else
  cat <<'EOF'
Cora 與 Citeseer 原始檔已內附於 data/xxx/data/。
若已有現成大型資料集目錄，請執行：
  bash prepare-data.sh --link-only /path/to/data

若需從外部下載，請依序取得以下目錄並放置於 data/ 下再執行 --check-only：
  - data/xxxogbn-arxiv/ : https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv (adj_full.npz, class_map.json, feats.npy, role.json)
  - data/xxxflickr/     : https://github.com/ChandlerBang/GCond#datasets
  - data/xxxreddit/     : https://github.com/ChandlerBang/GCond#datasets
EOF
  exit 0
fi

echo "Verifying dataset SHA-256 checksums..."
(cd "$DATA_DIR" && sha256sum -c datasets.sha256)
echo "ALL_DATASET_CHECKSUMS_OK"

#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-$ROOT/.venv-cu128/bin/python}"

if [[ ! -x "$PY" ]]; then
  echo "Python not found at $PY. Run 'bash setup-env.sh' or pass PYTHON=/path/to/python." >&2
  exit 1
fi

MODE="${1:-}"
shift || true

cd "$ROOT/fastgdd"
case "$MODE" in
  --recompute-only)
    "$PY" analyze.py "$@"
    "$PY" plot_report.py
    ;;
  --smoke-only)
    if [[ $# -gt 0 ]]; then
      "$PY" runner.py --stage smoke --datasets "$@"
    else
      "$PY" runner.py --stage smoke
    fi
    ;;
  --formal)
    "$PY" runner.py --stage formal "$@"
    "$PY" analyze.py
    "$PY" plot_report.py
    ;;
  *)
    cat <<'EOF'
Usage:
  bash run.sh --recompute-only          # Recompute results.json, report.md, fig_summary.png from logs/
  bash run.sh --smoke-only [DATASETS]   # Run numerical & gradient audits (e.g. cora)
  bash run.sh --formal [--force]        # Run 5-dataset x 5-seed benchmark and rebuild report
EOF
    exit 1
    ;;
esac

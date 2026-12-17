#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-$ROOT/.venv-cu128/bin/python}"

if [[ -z "${PYTHON:-}" && ! -x "$PY" && ( "${1:-}" == "--recompute-only" || "${1:-}" == "--slides" ) ]]; then
  PY="$(command -v python3 || command -v python || true)"
fi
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
  --original)
    "$PY" eval_original.py "$@"
    ;;
  --convergence)
    "$PY" convergence_check.py "$@"
    ;;
  --slides)
    if ! "$PY" -c "import pptx" 2>/dev/null; then
      echo "python-pptx is required for --slides. Install with: $PY -m pip install python-pptx" >&2
      exit 1
    fi
    "$PY" build_v2_slides.py
    ;;
  *)
    cat <<'EOF'
Usage:
  bash run.sh --recompute-only          # Recompute results.json, report.md, fig_summary.png from logs/
  bash run.sh --slides                  # Rebuild FastClustGDD_Group2_v2.pptx (requires python-pptx)
  bash run.sh --smoke-only [DATASETS]   # Run numerical & gradient audits (e.g. cora)
  bash run.sh --formal [--force]        # Run 5-dataset x 5-seed benchmark and rebuild report
  bash run.sh --original                # Run upstream distillation with shared GCN evaluation
  bash run.sh --original --compare-identity  # Paired adjacency control, separate JSON
  bash run.sh --convergence             # Run 600 vs 300 epoch convergence check
EOF
    exit 1
    ;;
esac

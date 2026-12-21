#!/usr/bin/env bash

set -euo pipefail

if (($# == 1)) && [[ "$1" == "-h" || "$1" == "--help" ]]; then
  cat <<'EOF'
Usage: doctr.sh INPUT [--output JSON] [--config FILE]
       doctr.sh --stop-server [--config FILE]

Recognize text in an image or PDF with the locally configured docTR models.
Print the recognized text and optionally write the complete result to JSON.

  INPUT           Path to an image or PDF
  --output JSON   Write the complete docTR result, including word coordinates
  --config FILE   Use a different configuration file
  --stop-server   Stop the shared server if no other client is using it
  -h, --help      Show this help

Relative input, output and config paths are resolved from the current directory.
The default configuration and model cache are located in the docTR project.
Install or update the local environment from the project directory with: uv sync
EOF
  exit 0
fi



PROJECT_DIR="$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")"
PYTHON="$PROJECT_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  printf 'Error: docTR environment not found. Run: uv sync --project "%s"\n' "$PROJECT_DIR" >&2
  exit 1
fi

exec "$PYTHON" "$PROJECT_DIR/main.py" "$@"

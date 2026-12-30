#!/usr/bin/env bash
# Pushes the training kernel to Kaggle, shows its status or downloads its output.
set -euo pipefail
cd "$(dirname "$0")"
: "${KAGGLE_USERNAME:?set KAGGLE_USERNAME to your Kaggle username}"
kernel="$KAGGLE_USERNAME/reranker-training"
kaggle() { uvx kaggle@2.2.6 "$@"; }

case "${1:-}" in
    push)
        uv run python build.py --username "$KAGGLE_USERNAME" "${@:2}"
        kaggle kernels push -p build
        ;;
    status) kaggle kernels status "$kernel" ;;
    output) kaggle kernels output "$kernel" -p output -o ;;
    *)
        echo "usage: KAGGLE_USERNAME=name kaggle/run.sh push [build options] | status | output" >&2
        exit 2
        ;;
esac

#!/usr/bin/env bash
# Sync bit_manipulation raw data from the home GPU server (192.168.1.65).
#
# Usage:
#   bash bit_manipulation_plan/scripts/sync_from_home.sh
#
# Override host / paths via env vars:
#   HOME_HOST=kd@1.2.3.4 TRAIN_PATH=/path/to/train.csv \
#     bash bit_manipulation_plan/scripts/sync_from_home.sh
set -euo pipefail

HOME_HOST="${HOME_HOST:-kd@192.168.1.65}"
FAILS_PATH="${FAILS_PATH:-/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl}"
TRAIN_PATH="${TRAIN_PATH:-/home/kd/Desktop/proj/kaggle/nemotron/dataset/train.csv}"

DEST="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
mkdir -p "$DEST"

echo "Pulling $FAILS_PATH ..."
scp -q "$HOME_HOST:$FAILS_PATH" "$DEST/failed_predictions.jsonl"

echo "Pulling $TRAIN_PATH ..."
scp -q "$HOME_HOST:$TRAIN_PATH" "$DEST/train_full.csv"

echo "Synced:"
ls -lh "$DEST"

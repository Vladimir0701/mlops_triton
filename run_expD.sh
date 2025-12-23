#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="perf_results"
SDK_IMAGE="nvcr.io/nvidia/tritonserver:24.09-py3-sdk"
SERVER_URL="triton:8000"

mkdir -p "$OUT_DIR"

TRITON_CID="$(docker compose ps -q triton)"
if [[ -z "${TRITON_CID}" ]]; then
  echo "ERROR: triton container not found (docker compose ps -q triton пустой)"
  exit 1
fi

NETWORK="$(docker inspect "$TRITON_CID" --format '{{range $k,$v := .NetworkSettings.Networks}}{{$k}}{{end}}')"
if [[ -z "${NETWORK}" ]]; then
  echo "ERROR: не смог определить network у контейнера triton"
  exit 1
fi

echo "TRITON_CID=$TRITON_CID"
echo "NETWORK=$NETWORK"
echo

# Берем имя входа модели из Triton HTTP API (через localhost, порт проброшен)
get_input_name () {
  local model="$1"
  local name
  name="$(curl -s "http://localhost:8000/v2/models/${model}/config" | jq -r '.input[0].name // empty')"
  if [[ -z "$name" || "$name" == "null" ]]; then
    # дефолтный запасной вариант
    name="images"
  fi
  echo "$name"
}

MODELS=("yolo_det" "yolo_seg" "yolo_ensemble")
BATCHES=(1 4 8 16)

for M in "${MODELS[@]}"; do
  INP="$(get_input_name "$M")"
  echo "=== MODEL: $M  input=$INP ==="

  for B in "${BATCHES[@]}"; do
    CSV="/out/expD_${M}_b${B}_c1-8.csv"
    LOG="${OUT_DIR}/expD_${M}_b${B}_c1-8.log"
    HOST_CSV="${OUT_DIR}/expD_${M}_b${B}_c1-8.csv"

    echo "  -> batch=$B"
    docker run --rm --pull=never --network "$NETWORK" \
      -v "$(pwd)/${OUT_DIR}:/out" \
      "$SDK_IMAGE" perf_analyzer \
        -m "$M" -i http -u "$SERVER_URL" \
        -b "$B" --concurrency-range 1:8 \
        --shape "${INP}:3,640,640" --input-data zero \
        --shared-memory=none \
        --measurement-interval 20000 \
        --stability-percentage 20 \
        --max-trials 20 \
        -f "$CSV" \
      > "$LOG" 2>&1 || true

    if [[ -f "$HOST_CSV" ]]; then
      echo "     OK: $(ls -lh "$HOST_CSV" | awk '{print $5, $9}')"
    else
      echo "     FAIL: CSV не создался. Последние строки лога:"
      tail -n 40 "$LOG" || true
    fi
  done

  echo
done

echo "DONE. Результаты в ${OUT_DIR}/"

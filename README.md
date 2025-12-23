## Все наши эксперименты (A / B / C / D)



### Проверяем перед запусками

```
docker compose up -d triton
docker compose ps

curl -s http://localhost:8000/v2/health/ready; echo
curl -s -X POST http://localhost:8000/v2/repository/index | jq .
```

## Experiment A — yolo_det, batch=1, concurrency 1..4
```
NETWORK="mlops_triton_triton-network"
mkdir -p perf_results

docker run --rm --pull=never --network "$NETWORK" \
  -v "$(pwd)/perf_results:/out" \
  nvcr.io/nvidia/tritonserver:24.09-py3-sdk \
  perf_analyzer -m yolo_det -i grpc -u triton:8001 \
    -b 1 --concurrency-range 1:4 \
    --shape images:3,640,640 --input-data zero \
    --shared-memory=none \
    --measurement-interval 20000 --max-trials 20 \
    --stability-percentage 20 \
    -f "/out/expA_det_b1_c1-4.csv"
```

## Experiment B — yolo_det, batch=8, concurrency 1..8
```
NETWORK="mlops_triton_triton-network"
mkdir -p perf_results

docker run --rm --pull=never --network "$NETWORK" \
  -v "$(pwd)/perf_results:/out" \
  nvcr.io/nvidia/tritonserver:24.09-py3-sdk \
  perf_analyzer -m yolo_det -i grpc -u triton:8001 \
    -b 8 --concurrency-range 1:8 \
    --shape images:3,640,640 --input-data zero \
    --shared-memory=none \
    --measurement-interval 20000 --max-trials 20 \
    --stability-percentage 20 \
    -f "/out/expB_det_b8_c1-8.csv"
```

## Experiment C — yolo_seg, batch ∈ {1,4,8,16}, concurrency 1..8
```
NETWORK="mlops_triton_triton-network"
mkdir -p perf_results

for B in 1 4 8 16; do
  docker run --rm --pull=never --network "$NETWORK" \
    -v "$(pwd)/perf_results:/out" \
    nvcr.io/nvidia/tritonserver:24.09-py3-sdk \
    perf_analyzer -m yolo_seg -i grpc -u triton:8001 \
      -b "$B" --concurrency-range 1:8 \
      --shape images:3,640,640 --input-data zero \
      --shared-memory=none \
      --measurement-interval 20000 --max-trials 20 \
      --stability-percentage 20 \
      -f "/out/expC_seg_b${B}_c1-8.csv"
done
```

## Experiment D — yolo_det + yolo_seg + yolo_ensemble, batch ∈ {1,4,8,16}, concurrency 1..8

В нашем окружении perf_analyzer иногда падал из-за памяти (Exit=137 / OOM).
Поэтому решили остановить api, чтобы освободить RAM.

### Останавливаем API на время эксперимента D

```
docker compose stop api
```

### Запускаем
```
set -euo pipefail

NETWORK="mlops_triton_triton-network"
SDK_IMAGE="nvcr.io/nvidia/tritonserver:24.09-py3-sdk"
OUT_DIR="perf_results"

MEAS="20000"          # если unstable — ставим 60000
MAX_TRIALS="20"
STAB="20"

mkdir -p "$OUT_DIR"

run_one () {
  local model="$1"
  local batch="$2"
  local input="$3"   # для читаемости, в perf_analyzer это shape по images

  local OUT="${OUT_DIR}/expD_${model}_b${batch}_c1-8.csv"
  local LOG="${OUT_DIR}/expD_${model}_b${batch}.log"

  echo "=== EXP D: ${model} batch=${batch} input=${input} ==="

  docker run --rm --pull=never --network "$NETWORK" \
    -v "$(pwd)/${OUT_DIR}:/out" \
    "$SDK_IMAGE" \
    perf_analyzer -m "$model" -i grpc -u triton:8001 \
      -b "$batch" --concurrency-range 1:8 \
      --shape images:3,640,640 --input-data zero \
      --shared-memory=none \
      --measurement-interval "$MEAS" --max-trials "$MAX_TRIALS" \
      --stability-percentage "$STAB" \
      -f "/out/$(basename "$OUT")" \
    > "$LOG" 2>&1

  local ec="$?"
  echo "EXIT=$ec"

  if [[ -f "$OUT" ]]; then
    echo "OK: $(ls -lh "$OUT" | awk '{print $5" "$9}')"
  else
    echo "FAIL: CSV не создался. Последние строки лога:"
    tail -n 60 "$LOG" || true
    return 2
  fi

  echo
}

run_one yolo_det 1  images
run_one yolo_det 4  images
run_one yolo_det 8  images
run_one yolo_det 16 images

run_one yolo_seg 1  images
run_one yolo_seg 4  images
run_one yolo_seg 8  images
run_one yolo_seg 16 images

run_one yolo_ensemble 1  images
run_one yolo_ensemble 4  images
run_one yolo_ensemble 8  images
run_one yolo_ensemble 16 images

docker compose start api || true

echo "DONE. Результаты в ${OUT_DIR}/"
```

### Обращение к инференс серверу
```
curl -X POST "http://localhost:8080/infer_batch" \
  -F "images=@assets/images/moto_2.jpg" \
  -F "images=@assets/images/auto.jpg" | jq . > output.json
```


### Визуализируем предсказания (в окружении)
```
python visualize_det.py ./assets/images/moto_2.jpg 
```

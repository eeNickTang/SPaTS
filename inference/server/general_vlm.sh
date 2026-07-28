MODEL_PATH="/root/data-fs/model/huggingface/guoxy25/Ocean-OCR/"
MODEL_NAME="ocean-ocr"
HOST=localhost
PORT=8010

CUDA_VISIBLE_DEVICES=0,1 vllm serve $MODEL_PATH \
  --served-model-name $MODEL_NAME \
  --trust-remote-code \
  --data-parallel-size 2 \
  --gpu-memory-utilization 0.9 \
  --max-model-len 8192 \
  --dtype bfloat16 \
  --host $HOST \
  --port $PORT
#!/bin/bash
set -u
PROJ="${PROJ:-$(cd "$(dirname "$0")/.." && pwd)}"
M=$PROJ/models
L=$PROJ/logs
mkdir -p "$M" "$L"
ALL="sdxl flux1_schnell flux2_klein_9b qwen_image_2.1 glm_image janus_pro_7b"
TARGETS=${@:-$ALL}

dl() {
    local name=$1 repo=$2; shift 2
    local inc=(); for p in "$@"; do inc+=(--include "$p"); done
    echo "[$(date +%T)] $name <- $repo"
    hf download "$repo" --local-dir "$M/$name" "${inc[@]}" >> "$L/download_$name.log" 2>&1 \
        && echo "[$(date +%T)] $name OK ($(du -sh $M/$name | cut -f1))" \
        || echo "[$(date +%T)] $name FAILED (see logs/download_$name.log)"
}

for t in $TARGETS; do case $t in
  sdxl)
    dl sdxl_base_1.0 stabilityai/stable-diffusion-xl-base-1.0 \
       "model_index.json" "LICENSE.md" "README.md" "scheduler/*" "tokenizer/*" "tokenizer_2/*" \
       "text_encoder/config.json" "text_encoder/model.fp16.safetensors" \
       "text_encoder_2/config.json" "text_encoder_2/model.fp16.safetensors" \
       "unet/config.json" "unet/diffusion_pytorch_model.fp16.safetensors" \
       "vae/*" ;;
  flux1_schnell)
    dl flux1_schnell black-forest-labs/FLUX.1-schnell \
       "model_index.json" "README.md" "scheduler/*" "text_encoder/*" "text_encoder_2/*" \
       "tokenizer/*" "tokenizer_2/*" "transformer/*" "vae/*" ;;
  flux2_klein_9b)
    dl flux2_klein_9b black-forest-labs/FLUX.2-klein-9B \
       "model_index.json" "LICENSE.md" "README.md" "scheduler/*" "text_encoder/*" \
       "tokenizer/*" "transformer/*" "vae/*" ;;
  qwen_image_2.1)
    dl qwen_image_2.1 Qwen/Qwen-Image-2.1 \
       "model_index.json" "LICENSE" "README.md" "processor/*" "scheduler/*" \
       "text_encoder/*" "transformer/*" "vae/*" ;;
  glm_image)
    dl glm_image zai-org/GLM-Image ;;
  janus_pro_7b)
    dl janus_pro_7b deepseek-community/Janus-Pro-7B ;;
  *) echo "unknown target $t" ;;
esac; done

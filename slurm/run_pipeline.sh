#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
SKIP_L3=0; SKIP_L4=0
for arg in "$@"; do
  case "$arg" in
    --skip-l3) SKIP_L3=1 ;;
    --skip-l4) SKIP_L4=1 ;;
    *) echo "unknown option: $arg"; exit 1 ;;
  esac
done

for g in sdxl flux1_schnell flux2_klein_9b qwen_image_2.1 glm_image janus_pro_7b; do
  n=$(ls outputs/generated/$g 2>/dev/null | grep -c '\.png$' || true)
  echo "$g: $n/500"
done

cpu() {
  local name=$1 dep=$2; shift 2
  sbatch --parsable -J "$name" ${dep:+--dependency=afterok:$dep} slurm/cpu.slurm "$@"
}
gpu() {
  local name=$1 dep=$2 gres=$3 t=$4; shift 4
  sbatch --parsable -J "$name" ${dep:+--dependency=afterok:$dep} --gres=$gres --time=$t slurm/gpu.slurm "$@"
}

a=$(cpu align "" scripts/04_align.py)
l12=$(cpu l1l2 "$a" scripts/06_attacks.py --levels L1 L2)
edits=$l12
if [[ $SKIP_L3 == 0 ]]; then
  edits=$(gpu l3 "$l12" gpu:a40:1 24:00:00 scripts/06_attacks.py --levels L3)
fi
if [[ $SKIP_L4 == 0 ]]; then
  p1=$(gpu pgd "$a" gpu:a30:1 08:00:00 scripts/11_pgd.py --targets npr univfd commfor)
  p2=$(gpu pgd_bfree1 "$a" gpu:a30:1 08:00:00 scripts/11_pgd.py --targets bfree --gens sdxl flux1_schnell)
  p3=$(gpu pgd_bfree2 "$a" gpu:a30:1 08:00:00 scripts/11_pgd.py --targets bfree --gens flux2_klein_9b qwen_image_2.1 --skip_reals)
  p4=$(gpu pgd_bfree3 "$a" gpu:a30:1 08:00:00 scripts/11_pgd.py --targets bfree --gens glm_image janus_pro_7b --skip_reals)
  p5=$(gpu pgd_e2s50 "$a" gpu:a30:1 08:00:00 scripts/11_pgd.py --targets npr univfd --eps 2 --steps 50 --tag _e2s50)
  p6=$(gpu pgd_e4s50 "$a" gpu:a30:1 08:00:00 scripts/11_pgd.py --targets npr univfd --eps 4 --steps 50 --tag _e4s50)
  edits="$edits:$p1:$p2:$p3:$p4:$p5:$p6"
fi
s=$(gpu score "$edits" gpu:a40:1 24:00:00 scripts/07_score.py)
q=$(gpu quality "$edits" gpu:a30:1 04:00:00 scripts/08b_quality.py)
r=$(gpu retrain "$s" gpu:a30:1 06:00:00 scripts/09_retrain.py)
an=$(cpu analyze "$s:$r" scripts/08_analyze.py)
echo "submitted: align=$a edits=$edits score=$s quality=$q retrain=$r analyze=$an"

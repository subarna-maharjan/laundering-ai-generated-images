#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p detectors/weights/clip detectors/weights/aide
cd detectors

clone() {
    local dir=$1 url=$2 commit=$3
    if [ ! -d "$dir/.git" ]; then
        git clone -q "$url" "$dir"
    fi
    git -C "$dir" checkout -q "$commit"
    echo "$dir @ $commit"
}

clone NPR-DeepfakeDetection https://github.com/chuangchuangtan/NPR-DeepfakeDetection.git 781ced3
clone UniversalFakeDetect   https://github.com/WisconsinAIVision/UniversalFakeDetect.git 030495a
clone AIDE                  https://github.com/shilinyan99/AIDE.git 6725b71
clone aeroblade             https://github.com/jonasricker/aeroblade.git 50fc2b2
clone B-Free                https://github.com/grip-unina/B-Free.git c6a9f89
clone Community-Forensics   https://github.com/JeongsooP/Community-Forensics.git ee5b71d

if [ ! -f weights/clip/ViT-L-14.pt ]; then
    wget -q -O weights/clip/ViT-L-14.pt \
        https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt
fi

if [ ! -f B-Free/code/weights/BFREE_dino2reg4/model_epoch_best.pth ]; then
    wget -q -O /tmp/BFREE_dino2reg4.zip https://www.grip.unina.it/download/prog/B-Free/weights/BFREE_dino2reg4.zip
    mkdir -p B-Free/code/weights
    unzip -q -o /tmp/BFREE_dino2reg4.zip -d B-Free/code/weights
    rm -f /tmp/BFREE_dino2reg4.zip
fi
echo "9cee26788b5dc628864fbc17984add4f  B-Free/code/weights/BFREE_dino2reg4/model_epoch_best.pth" | md5sum -c -

if [ ! -f weights/aide/sd14_train.pth ]; then
    echo
    echo "AIDE: download sd14_train.pth by hand from"
    echo "  https://drive.google.com/drive/folders/1qx76UFvDpgCxaPLBCmsA2WY-SSzeJrd4"
    echo "and place it at detectors/weights/aide/sd14_train.pth"
fi

echo
echo "Next, once sd14_train.pth is in place: python setup/prefetch_weights.py"

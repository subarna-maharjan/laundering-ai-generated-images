#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/coco
if [ ! -f data/coco/annotations/captions_val2017.json ]; then
    wget -q -O /tmp/annotations_trainval2017.zip http://images.cocodataset.org/annotations/annotations_trainval2017.zip
    unzip -q -o -j /tmp/annotations_trainval2017.zip annotations/captions_val2017.json annotations/instances_val2017.json -d data/coco/annotations
    rm -f /tmp/annotations_trainval2017.zip
fi
ls -la data/coco/annotations

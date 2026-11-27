#!/bin/bash
# Initialization weights for training (run from the repository root): the official Objects365 YOLO26 checkpoints
# (ultralytics/assets v8.4.0) converted to this repository's layout, plus the COCO-mapped "v2" detection init.
#   weights/yolo26{k}-objv1-150.pth   detection / pose / OBB / classification init
#   weights/yolo26{k}-objv1-seg.pth   instance segmentation init
#   weights/yolo26{k}_v2.pth          COCO detection / semantic / depth init (80 COCO rows of the 365-way classifier)
set -e
URL=https://github.com/ultralytics/assets/releases/download/v8.4.0
mkdir -p weights/official
for k in ${@:-n s m l x}; do
  for n in yolo26$k-objv1-150 yolo26$k-objv1-seg; do
    [ -s weights/official/$n.pt ] || curl -fL --retry 3 -o weights/official/$n.pt "$URL/$n.pt"
    python tools/convert_ultralytics.py weights/official/$n.pt weights/$n.pth
  done
  python tools/make_v2_init.py weights/yolo26$k-objv1-150.pth weights/yolo26${k}_v2.pth
done

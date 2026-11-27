"""
Convert an official ultralytics .pt checkpoint (e.g. yolo26s.pt, yolo26s-objv1-150.pt) into an mit_yolo weight file
{'model': state_dict, 'names': [...]} without needing the ultralytics package: ultralytics classes inside the
pickle are replaced by stub modules, which is enough to recover the parameter tree. Keys are renamed from the
layer-index layout (model.0 ... model.23) to backbone / neck / head names.

    python tools/convert_ultralytics.py weights/yolo26s.pt weights/yolo26s.pth
    python tools/convert_ultralytics.py weights/official/yolo26s-sem-ade20k.pt weights/yolo26s-sem-ade20k.pth --task semantic
    python tools/convert_ultralytics.py weights/official/yolo26s-depth.pt weights/yolo26s-depth.pth --task depth
    python tools/convert_ultralytics.py weights/official/yolo26s-pose.pt weights/yolo26s-pose.pth --task pose
    python tools/convert_ultralytics.py weights/official/yolo26s-obb.pt weights/yolo26s-obb.pth --task obb
    python tools/convert_ultralytics.py weights/official/yolo26s-cls.pt weights/yolo26s-cls.pth --task classify

--task semantic: the head is layer 17 (SemanticSegment, on the top-down neck layers 13 / 16) and keeps its own key
names; --task depth: the head is layer 23 (Depth), its unused third refinement block (refine.2, never trained: the
current head builds one block per fusion step) is dropped; --task pose: the Pose26 keypoint towers (cv4) and their
keypoint / sigma outputs map to the pose branches, flow_model to the RealNVP flow (its unused loc / cov buffers are
dropped); --task obb: the OBB26 angle towers (cv4) map to the angle branches; --task classify: layers 0-8 as in
detection, the C2PSA (layer 9, no SPPF) to its detection index backbone.stages.10, the Classify head (layer 10) to head.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from mit_yolo.utils.safe_pickle import ultralytics_pickle_module  # noqa: E402

# ultralytics layer index -> mit_yolo module prefix
NECK_LAYERS = {13: "neck.td_p4", 16: "neck.td_p3", 17: "neck.down_p3", 19: "neck.bu_p4", 20: "neck.down_p4",
               22: "neck.bu_p5"}
HEAD_BRANCHES = {"cv2": "o2m_box", "cv3": "o2m_cls", "one2one_cv2": "o2o_box", "one2one_cv3": "o2o_cls",
                 "cv4": "o2m_mask", "one2one_cv4": "o2o_mask", "proto": "proto"}  # last three: Segment26 / Proto26
POSE_BRANCHES = {"cv4": "o2m_pose", "cv4_kpts": "o2m_kpts", "cv4_sigma": "o2m_kpt_sigma", "one2one_cv4": "o2o_pose",
                 "one2one_cv4_kpts": "o2o_kpts", "one2one_cv4_sigma": "o2o_kpt_sigma", "flow_model": "flow"}


def rename_key(k, task="detect"):
    _, idx, rest = k.split(".", 2)
    idx = int(idx)
    if task == "classify":
        return f"backbone.stages.{idx}.{rest}" if idx <= 8 else f"backbone.stages.10.{rest}" if idx == 9 else f"head.{rest}"
    if idx <= 10:
        return f"backbone.stages.{idx}.{rest}"
    if task == "semantic" and idx == 17:
        return f"head.{rest}"
    if idx in NECK_LAYERS:
        return f"{NECK_LAYERS[idx]}.{rest}"
    assert idx == 23, k
    if task == "depth":
        return None if rest.startswith("refine.2.") else f"head.{rest}"
    branch, rest = rest.split(".", 1)
    if task == "obb" and branch in ("cv4", "one2one_cv4"):
        return f"head.{'o2o' if branch.startswith('one2one') else 'o2m'}_angle.{rest}"
    if task == "pose" and branch in POSE_BRANCHES:
        return None if branch == "flow_model" and rest in ("loc", "cov") else f"head.{POSE_BRANCHES[branch]}.{rest}"
    return f"head.{HEAD_BRANCHES[branch]}.{rest}" if branch in HEAD_BRANCHES else None  # e.g. mask branches


def convert(src, dst, task="detect"):
    ckpt = torch.load(src, map_location="cpu", weights_only=False, pickle_module=ultralytics_pickle_module)
    model = ckpt.get("ema") or ckpt["model"]
    state_dict, dropped = {}, set()
    for k, v in model.state_dict().items():
        name = rename_key(k, task)
        if name is None:  # not part of a detector (segmentation proto / mask coefficient branches)
            dropped.add(".".join(k.split(".")[:3]))
            continue
        state_dict[name] = v.float() if v.is_floating_point() else v
    if dropped:
        print(f"dropped non-detection modules: {sorted(dropped)}")
    names = model.__dict__.get("names")
    names = [names[i] for i in range(len(names))] if isinstance(names, dict) else names
    meta = {k: ckpt[k] for k in ("train_args", "train_metrics", "date", "version") if k in ckpt}
    torch.save({"model": state_dict, "names": names, "meta": meta}, dst)
    print(f"{src} -> {dst}: {len(state_dict)} tensors, {len(names or [])} classes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ultralytics .pt -> mit_yolo .pth")
    parser.add_argument("src")
    parser.add_argument("dst")
    parser.add_argument("--task", default="detect", choices=("detect", "semantic", "depth", "pose", "obb", "classify"))
    args = parser.parse_args()
    convert(args.src, args.dst, args.task)

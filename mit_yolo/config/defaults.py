"""
Default configuration. Every option the code reads is declared here; a run overrides a subset of them with a
YAML file (configs/*.yaml) and / or command line KEY VALUE pairs. The defaults are the official yolo26s COCO recipe.
"""

from .config_node import CfgNode as CN

_C = CN()

# ---------------------------------------------------------------------------- #
# Model
# ---------------------------------------------------------------------------- #
_C.MODEL = CN()
# YOLO26 (detect / segment / pose / obb), YOLO26-SEM, YOLO26-DEPTH, YOLO26-CLS
_C.MODEL.META_ARCHITECTURE = "YOLO26"
_C.MODEL.DEVICE = "cuda:0"
# Model scale: one of n, s, m, l, x
_C.MODEL.SCALE = "s"
# Initial weights ({"model": state_dict, "names": [...]}, e.g. written by tools/convert_ultralytics.py)
_C.MODEL.WEIGHT = "weights/yolo26s-objv1-150.pth"
_C.MODEL.NUM_CLASSES = 80
# "detect", "segment", "pose", "obb", "semantic", "depth" or "classify"
_C.MODEL.TASK = "detect"

_C.MODEL.HEAD = CN()
# One-to-many branch: top-k anchors per object
_C.MODEL.HEAD.O2M_TOPK = 10
# One-to-one branch: top-k candidates, then the best TOPK2 per object
_C.MODEL.HEAD.O2O_TOPK = 7
_C.MODEL.HEAD.O2O_TOPK2 = 1
# Task-aligned assigner exponents: score^ALPHA * IoU^BETA
_C.MODEL.HEAD.ALIGN_ALPHA = 0.5
_C.MODEL.HEAD.ALIGN_BETA = 6.0
# Weight of the o2m loss decays linearly from START to END over training; o2o gets 1 - w
_C.MODEL.HEAD.O2M_WEIGHT_START = 0.8
_C.MODEL.HEAD.O2M_WEIGHT_END = 0.1
# Loss gains
_C.MODEL.HEAD.BOX_LOSS_WEIGHT = 9.83241
_C.MODEL.HEAD.CLS_LOSS_WEIGHT = 0.64896
# Weight of the L1 loss on normalized box distances (the "dfl" gain; YOLO26 has no DFL)
_C.MODEL.HEAD.L1_LOSS_WEIGHT = 0.95824
# Consistency-gated o2m -> o2o class distillation: on the anchors where both assigners pick the same object, BCE of
# the o2o logits toward the (detached) o2m probabilities at temperature CAD_TEMPERATURE
_C.MODEL.HEAD.CAD_DISTILL = 0.0
_C.MODEL.HEAD.CAD_TEMPERATURE = 2.0
# Dense distillation from a frozen teacher of the same task (MODEL.TEACHER): every anchor of each student branch learns
# the class probabilities of the same anchor of the same teacher branch (o2m -> o2m, o2o -> o2o), BCE weighted by
# |p_s - p_t|^DENSE_KD_GAMMA and normalized by the confident teacher mass (p_t > 0.1). DENSE_KD_BOX: L1 on the box
# distances (stride units) where the teacher score > DENSE_KD_BOX_THR, weighted by that score. Each branch term is
# multiplied by the loss weight of its branch, the o2o term also by DENSE_KD_O2O (0 = distill the o2m branch only)
_C.MODEL.HEAD.DENSE_KD = 0.0
_C.MODEL.HEAD.DENSE_KD_GAMMA = 2.0
_C.MODEL.HEAD.DENSE_KD_BOX = 0.0
_C.MODEL.HEAD.DENSE_KD_BOX_THR = 0.1
_C.MODEL.HEAD.DENSE_KD_O2O = 1.0

_C.MODEL.TEACHER = CN()
# Frozen teacher weights (a finished model of the same task); empty = no teacher
_C.MODEL.TEACHER.WEIGHT = ""
_C.MODEL.TEACHER.NUM_CLASSES = 365
# Scale of the teacher (e.g. "s" for an n student); empty = the student scale
_C.MODEL.TEACHER.SCALE = ""
# More teachers of the same scale and class count: the teacher becomes their ensemble (o2m class probabilities and
# box distances averaged per anchor; the o2o branch comes from the first teacher)
_C.MODEL.TEACHER.EXTRA_WEIGHTS = []
# Also run every teacher on the horizontally flipped image and average its o2m outputs back onto the same anchors
_C.MODEL.TEACHER.FLIP_TTA = False

# ---------------------------------------------------------------------------- #
# Input
# ---------------------------------------------------------------------------- #
_C.INPUT = CN()
_C.INPUT.SIZE = 640
# Augmentation (probabilities / gains)
_C.INPUT.HSV_H = 0.01315
_C.INPUT.HSV_S = 0.35348
_C.INPUT.HSV_V = 0.19383
_C.INPUT.DEGREES = 0.00012
_C.INPUT.TRANSLATE = 0.27484
_C.INPUT.SCALE = 0.9
_C.INPUT.SHEAR = 0.00136
_C.INPUT.PERSPECTIVE = 0.00074
_C.INPUT.FLIPUD = 0.00653
_C.INPUT.FLIPLR = 0.30393
# Probability of keeping the BGR channel order instead of converting to RGB
_C.INPUT.BGR = 0.0
_C.INPUT.MOSAIC = 0.99182
_C.INPUT.MIXUP = 0.05
_C.INPUT.CUTMIX = 0.00082
# Fraction of non-overlapping, horizontally flipped objects pasted back into the image
_C.INPUT.COPY_PASTE = 0.40413

# ---------------------------------------------------------------------------- #
# Dataset
# ---------------------------------------------------------------------------- #
_C.DATASETS = CN()
_C.DATASETS.ROOT = "../datasets/coco"  # relative to the repository root (the working directory of every tool)
# "coco" (YOLO txt labels), "ade20k" (images/<split>/*.jpg + annotations/<split>/*.png), "nyu_depth"
# (images/<split>/*.jpg + depth/<split>/*.png in mm), "imagenet" (<split>/<class dir>/*.JPEG); TRAIN / TEST are the
# split directory names for the latter three
_C.DATASETS.TYPE = "coco"
_C.DATASETS.TRAIN = "train2017"
_C.DATASETS.TEST = "val2017"
# COCO annotation json for the official metric (relative to ROOT)
_C.DATASETS.TEST_JSON = "annotations/instances_val2017.json"
# Use only the first fraction of the training images (quick runs)
_C.DATASETS.TRAIN_FRACTION = 1.0
_C.DATASETS.CACHE_DIR = "cache"

# ---------------------------------------------------------------------------- #
# Instance segmentation (MODEL.TASK "segment")
# ---------------------------------------------------------------------------- #
_C.SEGMENT = CN()
_C.SEGMENT.NUM_MASKS = 32  # prototypes / coefficients per anchor
_C.SEGMENT.MASK_RATIO = 1  # ground-truth masks at input size / MASK_RATIO (the loss upsamples the prototypes to it)
_C.SEGMENT.SEM_LOSS = True  # BCE + Dice of the prototype module's auxiliary semantic branch (x BOX_LOSS_WEIGHT)

# ---------------------------------------------------------------------------- #
# Pose (MODEL.TASK "pose")
# ---------------------------------------------------------------------------- #
_C.POSE = CN()
_C.POSE.NUM_KEYPOINTS = 17  # (x, y, visibility) each
# horizontal flips swap left / right keypoints (COCO order)
_C.POSE.FLIP_IDX = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15)
_C.POSE.LOSS_WEIGHT = 12.0  # OKS keypoint loss gain
_C.POSE.KOBJ_WEIGHT = 1.0  # keypoint visibility BCE gain
_C.POSE.RLE_WEIGHT = 1.0  # residual log-likelihood (RealNVP flow) gain

# ---------------------------------------------------------------------------- #
# Oriented boxes (MODEL.TASK "obb"; labels: 4-corner polygons, e.g. split DOTA)
# ---------------------------------------------------------------------------- #
_C.OBB = CN()
_C.OBB.ANGLE_LOSS_WEIGHT = 1.0  # aspect-weighted sin^2(2 delta) angle loss gain
_C.OBB.POLYGON_POINTS = 100  # label polygons are resampled to this many points

# ---------------------------------------------------------------------------- #
# Classification (MODEL.TASK "classify"; DATASETS.TYPE "imagenet": <root>/<split>/<wnid>/)
# ---------------------------------------------------------------------------- #
_C.CLASSIFY = CN()
_C.CLASSIFY.DROPOUT = 0.0
_C.CLASSIFY.CROP_SCALE = (0.5, 1.0)  # RandomResizedCrop area range
_C.CLASSIFY.AUTO_AUGMENT = "randaugment"  # "randaugment" (torchvision defaults) or ""
_C.CLASSIFY.ERASING = 0.4  # RandomErasing probability
# distillation from a finished classifier (MODEL.TEACHER.WEIGHT): + KD_WEIGHT * T^2 * KL(teacher || student) of the
# temperature-T softmaxes, mean over the batch
_C.CLASSIFY.KD_WEIGHT = 0.0
_C.CLASSIFY.KD_T = 1.0

# ---------------------------------------------------------------------------- #
# Semantic segmentation (MODEL.TASK "semantic")
# ---------------------------------------------------------------------------- #
_C.SEMANTIC = CN()
_C.SEMANTIC.IGNORE_INDEX = 255
_C.SEMANTIC.DICE_WEIGHT = 1.0  # softmax Dice (smooth 1, mean over all classes, whole batch)
_C.SEMANTIC.AUX_WEIGHT = 0.4  # cross entropy of the training-only P4 auxiliary classifier
_C.SEMANTIC.TRAIN_RESIZE_SHORT = True  # training images: short side -> INPUT.SIZE (validation: long side)

# ---------------------------------------------------------------------------- #
# Monocular depth (MODEL.TASK "depth")
# ---------------------------------------------------------------------------- #
_C.DEPTH = CN()
_C.DEPTH.C_MID = 256
_C.DEPTH.DLOG = 1.0  # SILog gain
_C.DEPTH.DGRAD = 0.5  # multi-scale log-depth gradient L1 gain
_C.DEPTH.DLAM = 1.0  # SILog lambda (1 = scale invariant over the whole batch)
_C.DEPTH.GRAD_SCALES = 4
_C.DEPTH.SCALE = 1000.0  # depth PNG units per meter
_C.DEPTH.MAX_DEPTH = 100.0  # evaluation cap (m)
# distillation from a finished depth model (MODEL.TEACHER.WEIGHT): + KD_WEIGHT * L1 of the log depths at the output
# resolution (stride 4), mean over all pixels
_C.DEPTH.KD_WEIGHT = 0.0

_C.DATALOADER = CN()
_C.DATALOADER.NUM_WORKERS = 8
# Max images kept by each worker for mosaic partners
_C.DATALOADER.MOSAIC_BUFFER = 1000

# ---------------------------------------------------------------------------- #
# Solver
# ---------------------------------------------------------------------------- #
_C.SOLVER = CN()
# "MuSGD" or "MuAdamW" (Muon for the conv / linear weights, AdamW instead of SGD for their second component and for
# every other parameter; Adam lr = group lr x ADAM_LR_RATIO, beta1 = momentum)
_C.SOLVER.OPTIMIZER = "MuSGD"
_C.SOLVER.ADAM_LR_RATIO = 0.313
_C.SOLVER.ADAM_BETA2 = 0.999
_C.SOLVER.MAX_EPOCHS = 70
_C.SOLVER.IMS_PER_BATCH = 128
# Nominal batch size: weight decay is scaled by IMS_PER_BATCH / NOMINAL_BATCH_SIZE
_C.SOLVER.NOMINAL_BATCH_SIZE = 64
_C.SOLVER.BASE_LR = 0.00038
# Linear decay to BASE_LR * FINAL_LR_FACTOR at the last epoch
_C.SOLVER.FINAL_LR_FACTOR = 0.88219
_C.SOLVER.MOMENTUM = 0.94751
_C.SOLVER.WEIGHT_DECAY = 0.00027
# Classification head parameters train at BASE_LR * HEAD_LR_FACTOR
_C.SOLVER.HEAD_LR_FACTOR = 3.0
# MuSGD: conv / linear weights get MUON_WEIGHT * orthogonalized update + SGD_WEIGHT * SGD update
_C.SOLVER.MUON_WEIGHT = 0.2
_C.SOLVER.SGD_WEIGHT = 1.0
_C.SOLVER.WARMUP_EPOCHS = 0.98745
_C.SOLVER.WARMUP_MOMENTUM = 0.54064
_C.SOLVER.WARMUP_BIAS_LR = 0.05684
_C.SOLVER.CLIP_GRAD_NORM = 10.0
# Turn off mosaic / mixup / cutmix / copy-paste for the last N epochs
_C.SOLVER.CLOSE_MOSAIC_EPOCHS = 10
# "linear" or "flatcosine" (constant for FLAT_EPOCHS, then cosine to FINAL_LR_FACTOR)
_C.SOLVER.LR_SCHEDULER = "linear"
_C.SOLVER.FLAT_EPOCHS = 0
_C.SOLVER.EMA_DECAY = 0.9999
_C.SOLVER.EMA_TAU = 2000
# Sharpness-aware minimization from epoch SAM_START_EPOCH on (0-based; -1 = off): each step first moves the weights by
# SAM_RHO * d / ||d||, takes the gradient there, then steps from the original weights with it. SAM_GEOMETRY "euclid":
# d = the gradient; "optimizer": d = the optimizer's own momentum-free step for the gradient (Muon matrices:
# lr * (MUON_WEIGHT * polar(g) * scale + SGD_WEIGHT * g)). Only parameters under SAM_PREFIXES move (empty = all)
_C.SOLVER.SAM_RHO = 0.05
_C.SOLVER.SAM_START_EPOCH = -1
_C.SOLVER.SAM_GEOMETRY = "euclid"
_C.SOLVER.SAM_PREFIXES = ()
_C.SOLVER.AMP = True
_C.SOLVER.CHECKPOINT_PERIOD = 1

# ---------------------------------------------------------------------------- #
# Test
# ---------------------------------------------------------------------------- #
_C.TEST = CN()
_C.TEST.IMS_PER_BATCH = 256
_C.TEST.NUM_WORKERS = 16
_C.TEST.SCORE_THRESH = 0.001
_C.TEST.NMS_THRESH = 0.7
_C.TEST.DETECTIONS_PER_IMG = 300
# Evaluate every N epochs during training
_C.TEST.EVAL_PERIOD = 1
# Run the official COCO evaluation after training
_C.TEST.COCO_EVAL = True

# ---------------------------------------------------------------------------- #
# Misc
# ---------------------------------------------------------------------------- #
_C.OUTPUT_DIR = "runs/yolo26s_coco"
_C.SEED = 0
_C.DETERMINISTIC = True
_C.LOG_PERIOD = 50

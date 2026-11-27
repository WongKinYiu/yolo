from . import transforms as T


def build_classify_transforms(cfg, is_train):
    """ultralytics classify_augmentations / classify_transforms on PIL images -> (3, H, W) uint8 tensors.
    Train: RandomResizedCrop(SIZE, CLASSIFY.CROP_SCALE, 3/4..4/3) -> flips -> RandAugment -> RandomErasing (value 0);
    no colour jitter with an auto-augment policy. Test: shorter side -> SIZE, center crop SIZE x SIZE. Bilinear."""
    import torchvision.transforms as TV

    i, c = cfg.INPUT, cfg.CLASSIFY
    bilinear = TV.InterpolationMode.BILINEAR
    if not is_train:
        return TV.Compose([TV.Resize(i.SIZE, interpolation=bilinear), TV.CenterCrop(i.SIZE), TV.PILToTensor()])
    tfl = [TV.RandomResizedCrop(i.SIZE, scale=tuple(c.CROP_SCALE), ratio=(3 / 4, 4 / 3), interpolation=bilinear)]
    if i.FLIPLR > 0:
        tfl.append(TV.RandomHorizontalFlip(p=i.FLIPLR))
    if i.FLIPUD > 0:
        tfl.append(TV.RandomVerticalFlip(p=i.FLIPUD))
    assert c.AUTO_AUGMENT in ("randaugment", ""), c.AUTO_AUGMENT
    if c.AUTO_AUGMENT == "randaugment":
        tfl.append(TV.RandAugment(interpolation=bilinear))
    tfl.append(TV.PILToTensor())
    if c.ERASING > 0:
        tfl.append(TV.RandomErasing(p=c.ERASING, inplace=True))
    return TV.Compose(tfl)


def build_transforms(cfg, dataset, is_train=True, close_mosaic=False):
    """
    Train: [Mosaic -> CopyPaste -> RandomPerspective] -> MixUp -> CutMix -> HSV -> flips -> ToNetworkInput.
    The bracketed pre-transform is also applied to the extra images of MixUp / CutMix.
    close_mosaic=True builds the train pipeline used for the final epochs (no mosaic / copy-paste / mixup / cutmix).
    Test: LetterBox into the batch's rectangular shape -> ToNetworkInput.
    """
    task = cfg.MODEL.TASK
    if task == "classify":
        return build_classify_transforms(cfg, is_train)
    if not is_train:
        if task == "depth":  # validation images are stretched to INPUT.SIZE x INPUT.SIZE by the dataset
            return T.Compose([T.ToNetworkInput(bgr=0.0)])
        return T.Compose([T.LetterBox(), T.ToNetworkInput(bgr=0.0)])
    i = cfg.INPUT
    off = close_mosaic
    if task in ("semantic", "depth"):  # mosaic (semantic only) -> affine -> HSV -> flips
        mosaic = 0.0 if off or task == "depth" else i.MOSAIC
        return T.Compose([
            T.Mosaic(dataset, i.SIZE, mosaic),
            T.RandomPerspective(i.DEGREES, i.TRANSLATE, i.SCALE, i.SHEAR, i.PERSPECTIVE, i.SIZE),
            T.RandomHSV(i.HSV_H, i.HSV_S, i.HSV_V),
            T.RandomFlip(i.FLIPUD, vertical=True),
            T.RandomFlip(i.FLIPLR, vertical=False),
            T.ToNetworkInput(i.BGR),
        ])
    flip_idx = tuple(cfg.POSE.FLIP_IDX) if task == "pose" else None  # left / right keypoints swap on flips
    pre = T.Compose([
        T.Mosaic(dataset, i.SIZE, 0.0 if off else i.MOSAIC),
        T.CopyPaste(0.0 if off else i.COPY_PASTE),
        T.RandomPerspective(i.DEGREES, i.TRANSLATE, i.SCALE, i.SHEAR, i.PERSPECTIVE, i.SIZE),
    ])
    return T.Compose([
        pre,
        T.MixUp(dataset, pre, 0.0 if off else i.MIXUP),
        T.CutMix(dataset, pre, 0.0 if off else i.CUTMIX),
        T.RandomHSV(i.HSV_H, i.HSV_S, i.HSV_V),
        T.RandomFlip(i.FLIPUD, vertical=True, flip_idx=flip_idx),
        T.RandomFlip(i.FLIPLR, vertical=False, flip_idx=flip_idx),
        T.ToNetworkInput(i.BGR, overlap_mask_ratio=cfg.SEGMENT.MASK_RATIO if task == "segment" else 0),
    ])

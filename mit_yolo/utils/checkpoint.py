import logging
import os

import torch



class Checkpointer:
    """Saves / loads training state (model, EMA, optimizer, scaler, epoch) and plain weight files."""

    def __init__(self, model, optimizer=None, scaler=None, ema=None, save_dir="", logger=None):
        self.model = model
        self.optimizer = optimizer
        self.scaler = scaler
        self.ema = ema
        self.save_dir = save_dir
        self.logger = logger or logging.getLogger(__name__)

    def save(self, name, **kwargs):
        data = {"model": self.model.state_dict()}
        if self.ema is not None:
            data["ema"] = self.ema.ema.state_dict()
            data["ema_updates"] = self.ema.updates
        if self.optimizer is not None:
            data["optimizer"] = self.optimizer.state_dict()
        if self.scaler is not None:
            data["scaler"] = self.scaler.state_dict()
        data.update(kwargs)
        path = os.path.join(self.save_dir, f"{name}.pth")
        torch.save(data, path)
        with open(os.path.join(self.save_dir, "last_checkpoint"), "w") as f:
            f.write(os.path.basename(path))  # relative to save_dir, so the run folder can be moved

    def save_weights(self, name, state_dict, names, meta=None):
        """Plain {'model', 'names', 'meta'} weight file, loadable with weights_only=True."""
        path = os.path.join(self.save_dir, f"{name}.pth")
        torch.save({"model": {k: v.float() for k, v in state_dict.items()}, "names": list(names), "meta": meta or {}}, path)

    def has_checkpoint(self):
        return os.path.exists(os.path.join(self.save_dir, "last_checkpoint"))

    def resume(self):
        with open(os.path.join(self.save_dir, "last_checkpoint")) as f:
            path = os.path.join(self.save_dir, os.path.basename(f.read().strip()))
        self.logger.info(f"Resuming from {path}")
        data = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(data.pop("model"))
        if self.ema is not None:
            self.ema.ema.load_state_dict(data.pop("ema"))
            self.ema.updates = data.pop("ema_updates")
        if self.optimizer is not None:
            self.optimizer.load_state_dict(data.pop("optimizer"))
        if self.scaler is not None:
            self.scaler.load_state_dict(data.pop("scaler"))
        return data

    def load_weights(self, path, target_names):
        """
        Load a plain weight file. Tensors with matching shapes are copied; when the classifier width differs
        (Objects365 -> COCO) the classifier rows are copied by matching class name, the rest keep their init.
        """
        data = torch.load(path, map_location="cpu", weights_only=True)
        src, src_names = data["model"], data.get("names")
        dst = self.model.state_dict()
        remap = None
        if src_names is not None and len(src_names) != len(target_names):
            lookup = {str(v).strip().lower(): i for i, v in enumerate(src_names)}
            remap = torch.tensor([lookup.get(n.lower(), -1) for n in target_names])
        n_copy = n_remap = 0
        for k, v in dst.items():
            if k not in src:
                continue
            if src[k].shape == v.shape:
                v.copy_(src[k])
                n_copy += 1
            elif remap is not None and src[k].shape[1:] == v.shape[1:] and src[k].shape[0] == len(src_names):
                ok = remap >= 0
                v[ok] = src[k][remap[ok]].to(v.dtype)
                n_remap += 1
        msg = f"Loaded {n_copy}/{len(dst)} tensors from {path}"
        if remap is not None:
            msg += f"; remapped {n_remap} classifier tensors ({int((remap >= 0).sum())}/{len(target_names)} classes matched by name)"
        self.logger.info(msg)

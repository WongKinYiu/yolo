"""
Restricted unpickling. A pickle can name any importable callable and have it called while loading, so a cache or
checkpoint from an untrusted source could run arbitrary code. These loaders resolve only an explicit allowlist of
globals and raise pickle.UnpicklingError on anything else.

- load_cache: the label caches written by the datasets (dicts / lists / tuples of builtins and numpy arrays).
- UltralyticsUnpickler: official ultralytics .pt checkpoints. ultralytics classes become an empty nn.Module stub
  (only their tensors are read), and so do the torchvision preprocessing transforms a classifier checkpoint
  stores; torch modules / tensors / storages resolve normally, nothing else is allowed.
"""
import pickle

from torch import nn

_NUMPY = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
          ("numpy", "ndarray"), ("numpy", "dtype")}
_BUILTINS = {("builtins", "set"), ("__builtin__", "set"), ("builtins", "frozenset"), ("collections", "OrderedDict")}
_TORCH = {("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter"),
          ("torch._tensor", "_rebuild_from_type_v2"), ("torch", "Size"), ("torch", "Tensor"), ("torch", "device")}
_TORCH_STORAGES = {"FloatStorage", "HalfStorage", "BFloat16Storage", "DoubleStorage", "LongStorage", "IntStorage",
                   "ShortStorage", "CharStorage", "ByteStorage", "BoolStorage"}


class _CacheUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _NUMPY | _BUILTINS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"cache refers to {module}.{name}, which is not allowed")


def load_cache(f):
    return _CacheUnpickler(f).load()


class _Stub(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)


class UltralyticsUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] == "ultralytics" or module.startswith("torchvision.transforms"):
            return _Stub
        allowed = ((module, name) in _BUILTINS | _TORCH | _NUMPY
                   or (module == "torch" and name in _TORCH_STORAGES)
                   or (module.startswith("torch.nn.modules.") and isinstance(cls := super().find_class(module, name),
                                                                         type) and issubclass(cls, nn.Module)))
        if allowed:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"checkpoint refers to {module}.{name}, which is not allowed")


class ultralytics_pickle_module:
    """pickle_module for torch.load(..., weights_only=False, pickle_module=ultralytics_pickle_module)."""
    Unpickler = UltralyticsUnpickler
    load = staticmethod(lambda f, **kw: UltralyticsUnpickler(f, **kw).load())

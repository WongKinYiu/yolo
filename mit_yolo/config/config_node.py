"""A small yacs-style configuration node: attribute access, YAML / list merging with type checks, freezing."""

import copy
import os
from ast import literal_eval

import yaml


class CfgNode(dict):
    IMMUTABLE = "__immutable__"

    def __init__(self, init_dict=None):
        init_dict = init_dict or {}
        for k, v in init_dict.items():
            init_dict[k] = CfgNode(v) if isinstance(v, dict) else v
        super().__init__(init_dict)
        self.__dict__[CfgNode.IMMUTABLE] = False

    def __getattr__(self, name):
        if name in self:
            return self[name]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if self.__dict__[CfgNode.IMMUTABLE]:
            raise AttributeError(f"Attempted to set {name} to {value}, but CfgNode is immutable")
        self[name] = value

    def freeze(self):
        self._set_immutable(True)

    def defrost(self):
        self._set_immutable(False)

    def is_frozen(self):
        return self.__dict__[CfgNode.IMMUTABLE]

    def _set_immutable(self, is_immutable):
        self.__dict__[CfgNode.IMMUTABLE] = is_immutable
        for v in self.values():
            if isinstance(v, CfgNode):
                v._set_immutable(is_immutable)

    def clone(self):
        return copy.deepcopy(self)

    def merge_from_file(self, cfg_filename):
        """_BASE_: path of a config (relative to this file) merged first, as in Detectron2"""
        with open(cfg_filename) as f:
            data = yaml.safe_load(f) or {}
        base = data.pop("_BASE_", None)
        if base:
            self.merge_from_file(os.path.join(os.path.dirname(cfg_filename), base))
        self.merge_from_other_cfg(CfgNode(data))

    def merge_from_other_cfg(self, cfg_other):
        _merge_a_into_b(cfg_other, self, [])

    def merge_from_list(self, cfg_list):
        """e.g. ["SOLVER.BASE_LR", "0.01", "MODEL.DEVICE", "cuda:0"]"""
        assert len(cfg_list) % 2 == 0, f"Override list has odd length: {cfg_list}"
        for full_key, v in zip(cfg_list[0::2], cfg_list[1::2]):
            d = self
            *path, last = full_key.split(".")
            for k in path:
                assert k in d, f"Non-existent key: {full_key}"
                d = d[k]
            assert last in d, f"Non-existent key: {full_key}"
            d[last] = _check_and_coerce(_decode(v), d[last], full_key)

    def dump(self):
        def to_dict(n):
            return {k: to_dict(v) for k, v in n.items()} if isinstance(n, CfgNode) else n
        return yaml.safe_dump(to_dict(self), sort_keys=False)

    def __str__(self):
        return self.dump()


def _decode(v):
    if isinstance(v, dict):
        return CfgNode(v)
    if not isinstance(v, str):
        return v
    try:
        return literal_eval(v)
    except (ValueError, SyntaxError):
        return v


def _check_and_coerce(replacement, original, full_key):
    if type(original) is type(replacement) or original is None:
        return replacement
    if isinstance(original, float) and isinstance(replacement, int):
        return float(replacement)
    if isinstance(original, (tuple, list)) and isinstance(replacement, (tuple, list)):
        return type(original)(replacement)
    raise ValueError(f"Type mismatch ({type(original)} vs. {type(replacement)}) for config key: {full_key}")


def _merge_a_into_b(a, b, root):
    for k, v in a.items():
        full_key = ".".join(root + [k])
        if k not in b:
            raise KeyError(f"Non-existent config key: {full_key}")
        v = _decode(v)
        if isinstance(v, CfgNode):
            _merge_a_into_b(v, b[k], root + [k])
        else:
            b[k] = _check_and_coerce(v, b[k], full_key)

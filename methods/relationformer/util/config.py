"""YAML configuration with attribute access (``config.TRAIN.LR``)."""
import copy

import yaml


class Config(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e

    def __setattr__(self, name, value):
        self[name] = value

    def __deepcopy__(self, memo):
        return Config(copy.deepcopy(dict(self), memo))


def _wrap(obj):
    if isinstance(obj, dict):
        return Config({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


def to_dict(obj):
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_dict(v) for v in obj]
    return obj


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    # YAML 1.1 reads values like 1e-4 as strings
    return _wrap(_parse_numbers(cfg))


def _parse_numbers(obj):
    if isinstance(obj, dict):
        return {k: _parse_numbers(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_parse_numbers(v) for v in obj]
    if isinstance(obj, str):
        try:
            return float(obj) if any(c in obj.lower() for c in 'e.') and not obj.startswith('.') else obj
        except ValueError:
            return obj
    return obj

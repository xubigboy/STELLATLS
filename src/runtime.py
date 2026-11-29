"""Validated configuration and input preprocessing for NPZ entry points."""
import json
from pathlib import Path
import numpy as np
import torch
from src.models import MaturityOrdinalModel, TLSInstanceModel, TumorBedModel
from src.research import RAPIDTLS, GATETB, ORDMoE


def load_config(path):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    pre = config['preprocessing']
    if pre['input_range'] != 'zero_to_one' or pre['normalization'] not in ('none', 'imagenet'):
        raise ValueError('unsupported preprocessing; expected zero_to_one and none or imagenet')
    for key in ('base_threshold', 'objectness_gate'):
        if not 0 <= float(config['tls'][key]) <= 1: raise ValueError(f'invalid tls.{key}')
    if not 0 <= float(config['tumor_bed']['semantic_threshold']) <= 1: raise ValueError('invalid tumor threshold')
    if config['maturity']['final_prediction'] != 'categorical_argmax' or config['maturity']['quality_conditioned_probability_fusion']:
        raise ValueError('only categorical argmax without probability fusion is supported')
    return config


def image_tensor(images, config):
    a = np.asarray(images)
    if a.ndim != 4: raise ValueError('image data must be NHWC or NCHW')
    if a.shape[-1] == 3: a = np.moveaxis(a, -1, 1)
    if a.shape[1] != 3: raise ValueError('image data must have 3 RGB channels')
    if np.issubdtype(a.dtype, np.integer):
        if a.min(initial=0) < 0 or a.max(initial=0) > 255: raise ValueError('integer image values must be in [0,255]')
        a = a.astype(np.float32) / 255.0
    else:
        a = a.astype(np.float32)
        if not np.isfinite(a).all() or a.min(initial=0) < 0 or a.max(initial=0) > 1: raise ValueError('float image values must be finite and in [0,1]')
    x = torch.from_numpy(np.ascontiguousarray(a))
    pre = config['preprocessing']
    if pre['normalization'] == 'imagenet':
        mean = torch.tensor(pre['imagenet_mean']).view(1,3,1,1)
        std = torch.tensor(pre['imagenet_std']).view(1,3,1,1)
        if torch.any(std <= 0): raise ValueError('normalization standard deviations must be positive')
        x = (x - mean) / std
    return x


def make_model(task, variant):
    choices = {'research': {'tls': RAPIDTLS, 'tumor_bed': GATETB, 'maturity': ORDMoE}, 'compact': {'tls': TLSInstanceModel, 'tumor_bed': TumorBedModel, 'maturity': MaturityOrdinalModel}}
    return choices[variant][task]()


def load_checkpoint(model, path, task, variant):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(payload, dict) or 'model' not in payload: raise ValueError('checkpoint must contain model state_dict')
    if payload.get('task', task) != task or payload.get('variant', variant) != variant: raise ValueError('checkpoint task/variant mismatch')
    model.load_state_dict(payload['model'], strict=True)
    return payload


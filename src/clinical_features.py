"""Patient-level descriptors from measured TLS objects, not a WSI inference pipeline.

Areas are mm², coordinates and signed distances are micrometres. The caller must
supply areas and geometry obtained using the study's verified spatial workflow.
"""
from __future__ import annotations
import numpy as np

COMPARTMENTS = ('intratumoral', 'invasive_margin', 'peritumoral')
CLASSES = ('E-TLS', 'PFL-TLS', 'SFL-TLS')


def _positive(x):
    try:
        x = float(x)
        return x if np.isfinite(x) and x > 0 else np.nan
    except (TypeError, ValueError):
        return np.nan


def calculate_features(nodes, tissue_area_mm2, compartment_areas_mm2, *, spatial_evaluable):
    """Calculate candidate features using explicitly measured inputs.

    Nodes need maturity, compartment, area_mm2, signed_distance_um, x_um and
    y_um. Incomplete measurements produce NaN for affected features. Tissue
    and compartment areas must be measured independently in mm².
    """
    area = _positive(tissue_area_mm2)
    n = len(nodes)
    result = {'no_TLS_indicator': int(n == 0), 'spatial_evaluable': bool(spatial_evaluable)}
    classes = [node.get('maturity') for node in nodes]
    valid_classes = all(c in CLASSES for c in classes)
    for cls, name in [('E-TLS', 'e_tls_ratio'), ('SFL-TLS', 'sfl_tls_ratio')]:
        result[name] = (classes.count(cls) / n if n else 0.0) if valid_classes else np.nan
    areas = [node.get('area_mm2') for node in nodes]
    valid_areas = all(isinstance(a, (int, float, np.number)) and np.isfinite(a) and a >= 0 for a in areas)
    result['tls_area_fraction'] = sum(areas) / area if valid_areas and np.isfinite(area) else np.nan
    result['median_tls_area_mm2'] = float(np.median(areas)) if n and valid_areas else np.nan
    assigned = [node.get('compartment') for node in nodes]
    counts = np.array([assigned.count(c) for c in COMPARTMENTS], dtype=float)
    if counts.sum():
        probs = counts[counts > 0] / counts.sum()
        result['spatial_entropy'] = float(-(probs * np.log(probs)).sum() / np.log(3))
    else:
        result['spatial_entropy'] = 0.0
    result['unknown_count'] = n - int(counts.sum())
    distances = [node.get('signed_distance_um') for node in nodes]
    valid_distances = all(isinstance(d, (int, float, np.number)) and np.isfinite(d) for d in distances)
    result['median_signed_distance_um'] = float(np.median(distances)) if n and valid_distances else np.nan
    for cls in CLASSES:
        for comp in COMPARTMENTS:
            denom = _positive(compartment_areas_mm2.get(comp))
            count = sum(c == cls and s == comp for c, s in zip(classes, assigned))
            result[f'{cls}_{comp}_density_per_mm2'] = count / denom if valid_classes and spatial_evaluable and np.isfinite(denom) else np.nan
    try:
        coords = np.array([[float(node['x_um']), float(node['y_um'])] for node in nodes])
        if n < 2 or not np.isfinite(area) or not np.isfinite(coords).all():
            raise ValueError('insufficient coordinates or area')
        distances = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2))
        np.fill_diagonal(distances, np.inf)
        result['clark_evans_index'] = float(distances.min(axis=1).mean() / (0.5 / np.sqrt(n / (area * 1e6))))
    except (KeyError, TypeError, ValueError):
        result['clark_evans_index'] = np.nan
    result['spatial_undefined_indicator'] = int(not spatial_evaluable)
    result['clustering_undefined_indicator'] = int(not np.isfinite(result['clark_evans_index']))
    return result


def locked_ai_tls_score(e_ratio, sfl_ratio, *, e_mean, e_sd, sfl_mean, sfl_sd, raw_mean, raw_sd):
    """Compute the paper's score using supplied frozen development parameters.

    Parameters must come from the original development cohort; none are fitted.
    """
    values = np.asarray([e_ratio, sfl_ratio, e_mean, e_sd, sfl_mean, sfl_sd, raw_mean, raw_sd], dtype=float)
    if not np.isfinite(values).all() or min(e_sd, sfl_sd, raw_sd) <= 0:
        raise ValueError('all values must be finite and standard deviations positive')
    if not (0 <= e_ratio <= 1 and 0 <= sfl_ratio <= 1 and e_ratio + sfl_ratio <= 1 + 1e-12):
        raise ValueError('invalid maturation ratios')
    raw = 0.67907814 * (e_ratio - e_mean) / e_sd - 0.23477126 * (sfl_ratio - sfl_mean) / sfl_sd
    score = (raw - raw_mean) / raw_sd
    return {'raw_score': float(raw), 'standardized_score': float(score), 'high_risk': bool(score >= -0.224934504231438)}


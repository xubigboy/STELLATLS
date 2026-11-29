"""Calculate sample feature values from synthetic measurements."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.clinical_features import calculate_features

p = Path(__file__).with_name('synthetic_features_input.json')
d = json.loads(p.read_text(encoding='utf-8-sig'))
result = calculate_features(d['nodes'], d['tissue_area_mm2'], d['compartment_areas_mm2'], spatial_evaluable=d['spatial_evaluable'])
print(json.dumps(result, indent=2, allow_nan=False))


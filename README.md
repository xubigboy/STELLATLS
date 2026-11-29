# STELLA-TLS

STELLA-TLS is our public reference implementation for automated analysis of tertiary lymphoid structures (TLS) in H&E whole-slide images.

The workflow takes a whole-slide image through four steps:

1. Generate tissue-qualified candidate tiles while preserving their WSI coordinates.
2. Run TLS instance segmentation and tumor-bed segmentation in parallel.
3. Classify each TLS crop with a dual-view ordinal maturity model into E-TLS, PFL-TLS, or SFL-TLS.
4. Map the results back to the slide and summarize TLS distribution, maturity, and spatial organization at patient level.

![STELLA-TLS workflow](docs/stella_tls_architecture.png)

## Public models

- **RAPID-TLS**: TLS instance segmentation with multi-scale feature extraction and auxiliary structure-aware prediction heads.
- **GATE-TB**: tumor-bed semantic segmentation with boundary-aware refinement.
- **ORD-MoE**: dual-view ordinal maturity classification using the original crop and a Gaussian-blurred view.

The package contains the core PyTorch models, training driver, post-processing, coordinate mapping, spatial localization, and patient-level aggregation utilities. It does not include private WSI data, annotations, or production checkpoints.

## Install

```bash
pip install -r requirements.txt
```

## Train the three stages

```bash
python train.py --task tls --data tls_train.npz --out checkpoints/rapid_tls.pt
python train.py --task tumor_bed --data tumor_bed_train.npz --out checkpoints/gate_tb.pt
python train.py --task maturity --data maturity_train.npz --out checkpoints/ord_moe.pt
```

Each task uses a compact `.npz` reference format. See `train.py`, `config.json`, and `output_schema.json` for the public interfaces.


## Model weights

Trained model weights for RAPID-TLS, GATE-TB, and ORD-MoE are available from Dapeng Lei (leidapeng@sdu.edu.cn) upon reasonable request for non-commercial research purposes. Requests should include a brief description of the intended use.

## Reproducibility status

The training commands above are minimal examples (one epoch by default), not the complete study training protocol. The configuration describes parameters and is not loaded by train.py. The feature-conditioned router inside ORD-MoE and the optional quality-conditioned probability fusion are separate operations; the latter is not connected to the training entry point. The GATE-TB semantic threshold is 0.50, matching the manuscript. The final maturity label is defined as categorical argmax; quality-conditioned probability fusion is not part of the manuscript-defined path. The original study inference runs have not been independently verified against this configuration. Do not interpret this package as a reproduction of the reported clinical results. Complete study inference, locked AI-TLS standardization parameters and clinical analysis are not supplied.

Candidate tile x0/y0 are level-zero coordinates, while mask_x/mask_y index the input mask. This changes the coordinate convention from v1.0.0. Invalid spatial locations are unknown, and invalid denominators result in NaN in Python; convert non-finite values to JSON null when serializing.

## License

The source code is distributed under the MIT License. See LICENSE for details.

## Manuscript-defined feature calculations

`src/clinical_features.py` calculates candidate features from already measured TLS objects and independently supplied areas. It does not perform WSI segmentation, tumor-boundary extraction or validate the measurements. Coordinates and distances must be in micrometres and areas in mm². Missing or invalid values yield NaN for affected features. Spatial entropy is zero when no objects are assigned, as specified in the manuscript; inspect `spatial_evaluable` and `unknown_count` to distinguish this case. Verify definitions and outputs against the original analysis before use.

`locked_ai_tls_score` implements the manuscript's published two coefficients and standardized threshold, but requires the original development-cohort means and standard deviations as inputs. These values are not supplied in the manuscript and must not be estimated on validation data. The implementation has not been verified against the original patient-level scores. No clinical study results have been reproduced by these examples.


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

Each task uses a compact `.npz` reference format. See `train.py` and `config.json` for the public interfaces. `output_schema.json` describes the earlier reference format; it does not describe the NPZ or WSI entry-point output.


## Model weights

Trained model weights for RAPID-TLS, GATE-TB, and ORD-MoE are available from Dapeng Lei (leidapeng@sdu.edu.cn) upon reasonable request for non-commercial research purposes. Requests should include a brief description of the intended use.

## Reproducibility status

The training commands above are minimal examples (one epoch by default), not the complete study training protocol. The training entry point reads the `training` and `preprocessing` sections of config.json; command-line options override training values. The tile inference entry point reads preprocessing and the supported task-specific thresholds. Other configuration fields are descriptive and are not automatically executed. The feature-conditioned router inside ORD-MoE and the optional quality-conditioned probability fusion are separate operations; the latter is not connected to the training entry point. The GATE-TB semantic threshold is 0.50, matching the manuscript. The final maturity label is defined as categorical argmax; quality-conditioned probability fusion is not part of the manuscript-defined path. The original study inference runs have not been independently verified against this configuration. Do not interpret this package as a reproduction of the reported clinical results. The research WSI workflow is not validated against the study; locked AI-TLS standardization parameters and clinical analysis are not supplied.

Candidate tile x0/y0 are level-zero coordinates, while mask_x/mask_y index the input mask. This changes the coordinate convention from v1.0.0. Invalid spatial locations are unknown, and invalid denominators result in NaN in Python; convert non-finite values to JSON null when serializing.

## License

The source code is distributed under the MIT License. See LICENSE for details.

## Manuscript-defined feature calculations

`src/clinical_features.py` calculates candidate features from already measured TLS objects and independently supplied areas. It does not perform WSI segmentation, tumor-boundary extraction or validate the measurements. Coordinates and distances must be in micrometres and areas in mm². Missing or invalid values yield NaN for affected features. Spatial entropy is zero when no objects are assigned, as specified in the manuscript; inspect `spatial_evaluable` and `unknown_count` to distinguish this case. Verify definitions and outputs against the original analysis before use.

`locked_ai_tls_score` implements the manuscript's published two coefficients and standardized threshold, but requires the original development-cohort means and standard deviations as inputs. These values are not supplied in the manuscript and must not be estimated on validation data. The implementation has not been verified against the original patient-level scores. No clinical study results have been reproduced by these examples.


## NPZ training and tile inference

`train.py --config config.json` reads training epochs, batch size, learning rate, weight decay, seed and model variant; explicit CLI options override epochs, batch size, learning rate and variant. The defaults are minimal examples, not the manuscript training protocol. Input NPZ image arrays use RGB NHWC or NCHW, integer [0,255] or float [0,1]. Set preprocessing.normalization to `imagenet` only when appropriate for the checkpoint and input. TLS training requires explicit box and center targets; the center heatmap must represent individual instance centers. Tumor training uses `image` and `mask`; maturity uses precomputed `local`, `context`, and `label`.

```bash
python train.py --config config.json --task tumor_bed --data tumor_train.npz --out tumor.pt
python inference.py --config config.json --task tumor_bed --data tumor_tiles.npz --checkpoint tumor.pt --out tumor_predictions.npz
python inference.py --config config.json --task maturity --data maturity_views.npz --checkpoint maturity.pt --out maturity_predictions.npz
python inference.py --config config.json --task tls --data tls_tiles.npz --checkpoint rapid_tls.pt --out tls_predictions.npz
```

Inference consumes already-sized tiles or paired maturity views (the caller must generate the Gaussian-blurred view). TLS inference uses three configured TTA views and configured post-processing, tumor inference uses the configured semantic threshold, and maturity uses categorical argmax. This NPZ entry point runs individual stages; the research WSI entry point below connects the stages. Legacy checkpoints may not record preprocessing: independently verify their normalization, use the matching config and explicitly pass `--allow-legacy-checkpoint`; compatibility is strictly checked by model keys. New checkpoints record preprocessing and inference rejects mismatches. Never load untrusted checkpoints.


## Research whole-slide workflow

`wsi_inference.py` reads an OpenSlide-compatible WSI, forms an HSV tissue mask, evaluates eligible tiles, stitches tumor and TLS predictions, labels connected components, extracts expanded TLS crops, constructs blurred views, classifies maturity and calculates spatial features. The implementation operates on a downsampled raster and **is not validated against the study pipeline or suitable for clinical use**. Install OpenSlide native libraries separately where required; `openslide-python` alone may not supply them. Large slides require substantial RAM; the analysis grid is limited to 100 million pixels.

```bash
python wsi_inference.py --slide slide.tif --config config.json --tls-checkpoint rapid_tls.pt --tumor-checkpoint gate_tb.pt --maturity-checkpoint ord_moe.pt --output-dir results --device cpu --blur-radius 2 --tissue-saturation-min 10 --tissue-value-max 220
```

The HSV thresholds and blur radius in this example are placeholders that require independent validation; the manuscript does not specify all of them. The program requires these values explicitly, uses 20% bounding-box extension on each side and uses slide MPP metadata (or an explicitly supplied `--mpp` in micrometres per pixel). The specific crop geometry, HSV settings, stitched connected components, raster boundary distance, preprocessing and checkpoints must be checked against the original study. Input preprocessing must match each checkpoint; `--allow-legacy-checkpoint` only acknowledges missing metadata and does not verify it.

Outputs are `maps.npz` and `summary.json`; they may contain sensitive patient data. TLS components are merged across touching tile edges, which can join adjacent objects. Boundary distances and areas are raster approximations. Missing MPP causes an error. Empty/full tumor masks, tumor touching an unprocessed area or slide edge, and incomplete tissue coverage are flagged; spatial distances are unknown when the boundary cannot be evaluated. If tissue coverage is incomplete, slide-level features and AI-TLS score are suppressed. `--max-tiles` is a smoke-test option and also suppresses slide-level features. An optional `--score-parameters` JSON may supply the six original frozen means and standard deviations; the score must be validated against original outputs. Results are per slide, not a validated multi-slide patient aggregation.


## Synthetic feature example

Run `python examples/run_synthetic_features.py` to calculate descriptors from two invented TLS objects. The expected output is `examples/synthetic_features_expected.json`. This example does not use model weights or patient data and does not validate WSI inference or the clinical score. Floating-point values may differ in their last digits across platforms.


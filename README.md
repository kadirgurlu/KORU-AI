# KORU-AI
## Quality-Aware Image Preprocessing for Medical Image Classification

KORU-AI is an experimental research project investigating how image preprocessing techniques affect deep learning-based disease classification.

The project focuses on two medical imaging domains:

- **HAM10000:** Dermoscopic skin lesion classification (7 classes).
- **DeepDRiD:** Diabetic retinopathy severity grading (5 classes).

The main research question is:

**Can deterministic, image-quality-based preprocessing decisions improve disease classification compared with fixed preprocessing and no preprocessing?**

This repository documents the experimental methodology, model development, evaluation protocols, results, limitations, and ongoing research.

## 1. Research Objectives

The objectives of KORU-AI are to:

1. Evaluate multiple image preprocessing techniques independently.
2. Compare preprocessing methods under consistent training conditions.
3. Quantify image quality using deterministic mathematical measurements.
4. Develop interpretable, rule-based preprocessing selection mechanisms.
5. Investigate how preprocessing changes classification accuracy and clinically important error rates.
6. Document both successful and unsuccessful experiments to support reproducible research.

## 2. Datasets

| Dataset | Task | Classes | Train | Validation | Test |
|---|---|---:|---:|---:|---:|
| HAM10000 | Skin lesion classification | 7 | 6,981 | 1,532 | 1,502 |
| DeepDRiD | Diabetic retinopathy grading | 5 | 952 | 237 | 400 |

HAM10000 includes melanocytic nevi, melanoma, and other dermoscopic lesion categories.

DeepDRiD includes five diabetic retinopathy severity levels, ranging from no DR to proliferative DR.

Dataset-specific grouping is used to reduce data leakage: lesion-level separation for HAM10000 and patient-level separation for DeepDRiD.

**The original medical images are not included in this repository.** Users must obtain the datasets from their official providers and comply with the respective licenses and access requirements.

## 3. Baseline Models

The initial classification architecture is **MobileNetV2**, implemented using PyTorch.

Baseline models were trained without the experimental preprocessing transformations.

Evaluation metrics include:

- Accuracy and Balanced Accuracy
- Precision, Recall, and F1-score
- Macro F1
- Confusion matrices
- Melanoma sensitivity for HAM10000
- Quadratic Weighted Kappa (QWK) for DeepDRiD
- Clinically relevant diabetic retinopathy detection thresholds

## 4. Fixed Preprocessing Experiments

A total of **51 independent preprocessing training runs** were completed:

- 27 experiments for HAM10000.
- 24 experiments for DeepDRiD.

Investigated methods include CLAHE, Gamma Correction, Gaussian Filtering, Median Filtering, Illumination Correction, Sharpening, Color Normalization, and Hair Removal for dermoscopic images.

Multiple parameter intensities were investigated when applicable.

The objective was to assess how each method affects classification performance when applied consistently to a dataset.

## 5. Quality-Aware Preprocessing Selection

Following the fixed preprocessing experiments, KORU-AI introduced an image-quality-based selection system.

Images were analyzed using characteristics such as brightness, contrast, illumination uniformity, sharpness, and noise.

For HAM10000, the initial selection mechanism used three routes:

| Image quality group | Selected preprocessing |
|---|---|
| Dark images | Illumination Correction P1 |
| Low-contrast images | CLAHE P1 |
| General images | Color Normalization P1 |

For DeepDRiD, the evaluated selection strategies did not establish an advantage over the selected fixed CLAHE P2 method. The final experimental policy therefore used a single route.

The preprocessing selector is deterministic and rule-based. Disease classification is performed by the selected trained neural network.

## 6. Locked Test Evaluation

The initial KORU-AI policies were evaluated using previously separated test data under a locked evaluation protocol.

### HAM10000

| Approach | Accuracy | Macro F1 | Melanoma Recall |
|---|---:|---:|---:|
| Baseline (P0) | 76.03% | 0.5888 | 51.50% |
| Fixed preprocessing | 75.43% | 0.5604 | 39.52% |
| KORU-AI selector | 76.03% | 0.5776 | 42.51% |

The selector corrected some previously incorrect predictions but also introduced new errors. It did not outperform the baseline in Macro F1 or melanoma recall.

### DeepDRiD

| Approach | Accuracy | QWK |
|---|---:|---:|
| Baseline (P0) | 62.50% | 0.7482 |
| Fixed preprocessing | 58.75% | 0.7623 |
| KORU-AI selector | 58.75% | 0.7623 |

The final selector and fixed preprocessing models produced identical class predictions on the DeepDRiD test set.

These results highlight trade-offs between overall classification accuracy and disease-severity-specific sensitivity.

## 7. Deterministic Quality Rules — Ongoing Research

The current research extends the quality analysis using additional deterministic indicators:

- Low contrast
- Low brightness
- Uneven illumination
- Blur
- Noise
- Overexposure
- Local glare
- Color shift
- Region-of-interest and framing issues
- Multiple simultaneous quality flags

Different rule-based policies are being compared:

| Policy | Description |
|---|---|
| K0 | Existing baseline and fixed preprocessing references |
| K1 | Three-route quality-based selection |
| K2 | Extended deterministic quality rules |
| K3 | Conservative selection with fallback behavior |

Preliminary HAM10000 validation Macro F1 results:

| Policy | Macro F1 |
|---|---:|
| P0 | 0.6086 |
| Fixed | 0.6509 |
| K1 | 0.6730 |
| K2 | 0.6323 |
| K3 | 0.6213 |

**Important:** These are exploratory validation results. The validation data has previously been used in model development and selection. The results must not be interpreted as independent evidence of generalization.

The repository includes scripts and notebooks for investigating routing decisions, quality flag overlap, class-wise performance, and prediction changes.

## 8. Repository Structure

- `notebook/` — Research notebooks covering data preparation, model training, preprocessing experiments, and statistical analysis.
- `KORU_AI_Kural_Tabanli_Deneyler/` — Deterministic quality feature extraction and rule evaluation.
- `KORU_AI_v2_Baslangic/` — Separate experimental model comparison prototype; not part of the original locked KORU-AI evaluation.
- `README.md` — Project overview and research documentation.
- `.gitignore` — Excludes local datasets, model weights, and generated outputs.

## 9. Reproducing the Experiments

1. Obtain the relevant medical image datasets from their official sources.
2. Install Python and the dependencies required by the individual notebooks.
3. Configure the project and dataset paths for your local environment.
4. Follow the notebooks in their documented order.
5. Use the provided preprocessing and evaluation scripts with the appropriate saved model checkpoints.

Some notebooks contain placeholder paths such as `C:\path\to\KORU-AI`, which must be configured before execution.

Model weights, original datasets, generated split files, and full experimental outputs are not distributed in this repository.

As a result, complete reproduction currently requires additional data preparation and model training. Exact environment specifications and reproducibility instructions are being documented.

## 10. Limitations

The current experiments have several important limitations:

- Improvements on validation data may not generalize to unseen data.
- Image-quality measurements are technical proxies, not clinically validated quality labels.
- Preprocessing may reduce the visibility of diagnostically relevant features.
- Class imbalance affects performance interpretation.
- The dataset-specific routing mechanisms have not demonstrated consistent superiority.
- Independent clinical evaluation and external validation remain necessary.

**KORU-AI is a research prototype and is not intended for clinical diagnosis or medical decision-making.**

## 11. Contributions and Feedback

Feedback, bug reports, methodological criticism, and research suggestions are welcome.

Please use GitHub Issues to discuss:

- Reproducibility problems
- Preprocessing artifacts
- Quality threshold selection
- Deterministic routing strategies
- Class imbalance
- Statistical evaluation
- Potential data leakage
- Model performance and clinical limitations

Contributions should clearly distinguish experimental observations from verified results.

Please do not upload patient data, restricted medical images, or confidential information to GitHub Issues or pull requests.

## 12. Research Status

**Status: Active academic research**

KORU-AI aims to investigate not only when image preprocessing improves disease classification, but also when it introduces errors.

Both positive and negative experimental findings are documented to support transparent and reproducible research.
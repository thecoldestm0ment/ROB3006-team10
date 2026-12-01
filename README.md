# Motor Fault Classification

ROB3006 기계학습론 IC-PBL · Team 10

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.0-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-1.15.3-8CAAE6?style=flat-square&logo=scipy&logoColor=white)

## Overview

모터 진동 신호의 주파수 특징을 이용한 정상·불량 분류 프로젝트입니다.

기존 FFT 기반 특징에서 특정 번호에 오분류가 집중되는 문제를 발견하고, 주파수 정보를 세분화하는 특징 추출 방법을 비교했습니다. 그룹 단위 교차검증을 통해 **Welch 32대역 상대 전력과 Random Forest**를 최종 모델로 선정했습니다.

## Results

| Metric | Baseline | Proposed |
|---|---:|---:|
| Mean OOF F1 | 0.9457 | **0.9985** |
| False Positive | 107 | **3** |
| False Negative | 223 | **10** |
| Total Errors | 330 | **13** |

- **96.1%** reduction in classification errors
- **0.9985** mean OOF F1
- **1.0000** test F1 on the designated dataset
- All 2,092 test samples correctly classified

평균 OOF F1은 세 가지 그룹 분할의 평균이며, 오류 건수는 기존 그룹 분할의 OOF 예측 결과입니다.

### Confusion Matrix

<p align="center">
  <img src="assets/confusion_matrix_baseline.png" width="48%" alt="Baseline confusion matrix">
  <img src="assets/confusion_matrix_welch32.png" width="48%" alt="Welch 32-band confusion matrix">
</p>

<p align="center">
  <sub>Baseline vs. Welch 32 bands — OOF predictions on 6,308 development samples</sub>
</p>

## Methodology

```mermaid
flowchart LR
    A[Vibration Signal] --> B[Welch PSD]
    B --> C[32-band Relative Power]
    C --> D[Log Transformation]
    D --> E[Random Forest]
    E --> F[Normal / Abnormal]
```

1. 진동 신호의 평균 제거
2. Hann 창을 적용한 Welch PSD 추정
3. 32개 주파수 대역의 상대 전력 계산
4. 상용로그 변환을 통한 입력 특징 구성
5. Random Forest 기반 정상·불량 분류

### Model Selection

Logistic Regression, RBF SVM, Random Forest를 중첩 그룹 교차검증으로 비교했습니다.

| Classifier | Nested OOF F1 |
|---|---:|
| Logistic Regression | 0.8683 |
| RBF SVM | 0.9067 |
| **Random Forest** | **0.9172** |

### Feature Comparison

Random Forest 설정과 그룹 분할을 고정하여 입력 특징에 따른 성능 차이를 비교했습니다.

| Features | Dimensions | Mean OOF F1 |
|---|---:|---:|
| Existing Features | 16 | 0.9457 |
| Wavelet Packet | 16 | 0.9875 |
| Wavelet Packet | 32 | 0.9912 |
| Welch | 16 | 0.9942 |
| **Welch** | **32** | **0.9985** |
| Welch | 64 | 0.9579 |
| Welch + Existing Features | 48 | 0.9896 |

Welch 32대역은 세 가지 그룹 분할 모두에서 가장 높은 F1을 기록했습니다. 대역 수를 64개로 늘리거나 기존 특징을 추가했을 때는 검증 성능이 감소했습니다.

### Final Configuration

| Parameter | Value |
|---|---|
| Feature | Welch 32-band log relative power |
| Window | Hann |
| Segment Length | 512 |
| Overlap | 256 |
| Classifier | Random Forest |
| Number of Trees | 200 |
| Max Depth | None |
| Min Samples Leaf | 2 |
| Classification Threshold | 0.5 |
| Random State | 42 |

## Dataset & Evaluation

| Dataset | Folder IDs | CSV Files |
|---|---|---:|
| Training / Validation | 11–40 | 6,308 |
| Test | 1–10 | 2,092 |
| **Total** | **1–40** | **8,400** |

- CSV 단위 이진 분류 (Normal: 0, Abnormal: 1)
- 번호 그룹 단위 5-fold 교차검증
- 중첩 교차검증을 통한 분류기 및 설정 비교
- 세 가지 그룹 분할의 평균 OOF F1 기반 특징 선정
- 학습·시험 데이터 간 중복 검사

최종 모델은 개발 교차검증으로 선정한 설정을 고정하고 11~40번 전체로 학습한 뒤 1~10번을 평가합니다. 시험 결과의 초기 활용 이력을 포함한 상세 평가 절차는 [Evaluation Protocol](docs/evaluation_protocol.md)에 기록되어 있습니다.

## Quick Start

Python 3.12 환경을 권장합니다.

### Dataset Structure

과제에서 제공한 원본 데이터는 다음과 같은 구조로 준비합니다.

```text
dataset/
├── normal/
│   ├── 1/time_vib/*.csv
│   ├── ...
│   └── 40/time_vib/*.csv
└── abnormal/
    ├── 1/time_vib/*.csv
    ├── ...
    └── 40/time_vib/*.csv
```

각 CSV는 헤더 없는 시간·진동값 2열로 구성됩니다. 원본 데이터는 저장소에 포함하지 않습니다.

### Final Model Evaluation

```bash
cd final_submission
python -m pip install -r requirements.txt
python -m src.run_final_test --data-root "PATH_TO_DATASET"
```

실행 결과는 `predictions.csv`, `metrics.json`, `run.log`에 저장됩니다.

자세한 실행 방법은 [Submission Guide](final_submission/README.md)를 참고하세요.

### Cross-validation Reproduction

저장소 루트에서 실행합니다.

```bash
python -m pip install -r requirements.txt
python -m src.run_experiments_v5 --data-root "PATH_TO_DATASET" --output-dir "results/v5_reproduction_new"
```

## Experiment History

| Version | Description |
|---|---|
| v1 | Time-domain feature extraction |
| v2 | FFT-based feature extraction |
| v3 | Classifier selection with nested cross-validation |
| v4 | Welch and Wavelet Packet comparison |
| v5 | Band count and feature combination experiments |

## Repository Structure

```text
ROB3006-team10/
├── assets/              # Visualization images
├── final_submission/    # Final model and evaluation
├── src/                 # Development experiments
├── results/             # Experiment results
├── docs/                # Evaluation protocol
├── report/              # Project reports
├── tests/               # Reproducibility tests
├── requirements.txt
└── README.md
```

## Experiment Records

- [Classifier Comparison](results/v3/model_results_analysis.md)
- [Feature Extraction Comparison](results/v4_features/experiment.md)
- [Band Count & Feature Combination](results/v5_welch_comparison/experiment.md)
- [Final Test Results](results/final_reference_test/)
- [Data Overlap Audit](results/data_overlap_audit/)

## References

- [Welch, P. D. (1967), The Use of Fast Fourier Transform for the Estimation of Power Spectra](https://doi.org/10.1109/TAU.1967.1161901)
- [Breiman, L. (2001), Random Forests](https://doi.org/10.1023/A:1010933404324)
- [SciPy — Welch PSD](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html)
- [scikit-learn — RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [PyWavelets — Wavelet Packets](https://pywavelets.readthedocs.io/en/latest/ref/wavelet-packets.html)

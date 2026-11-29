# ROB3006 기계학습론 IC-PBL 10조

모터 진동 CSV의 정상·불량 분류 프로젝트입니다. 최종 방법은 **Welch 32대역 상대 전력의 상용로그 특징과 랜덤 포레스트**입니다. 개발 데이터의 같은 30개 번호 그룹을 세 방식으로 나눈 비교에서 평균 CSV 단위 OOF F1이 **0.9985**로 가장 높아 선정했습니다.

## 최종 결과와 평가 범위

| 평가 | 데이터와 단위 | 결과 | 해석 |
| --- | --- | ---: | --- |
| 기존 특징 기준선 | 11~40번, 같은 세 그룹 분할, CSV 단위 OOF | 평균 F1 0.9457 | 고정 RF에서 기존 특징 16개 비교 |
| Welch 32대역 | 같은 개발 데이터와 분할 | 평균 F1 0.9985 | 특징 후보를 비교·선정한 개발 검증 |
| 기존 시험 세트 참고 평가 | 1~10번 2,092 CSV | F1 1.0000 | 이전에도 사용한 시험 세트의 재평가 |

기존 분할에서 기준선의 정상 오탐은 107건, 불량 누락은 223건이었고, Welch 32대역에서는 각각 3건과 10건으로 줄었습니다. [특징 비교](results/v4_features/experiment.md)와 [대역 수·특징 결합 비교](results/v5_welch_comparison/experiment.md)에 세부 수치가 있습니다.

1~10번 결과는 초기 실험에서 개발 방향을 논의할 때 참고한 이력이 있습니다. 최종 조합의 선정 근거는 11~40번 그룹 교차검증이며, 1~10번 점수는 기존 시험 데이터의 참고 결과로 제시합니다. [평가 절차와 사용 이력](docs/evaluation_protocol.md)에 각 점수의 계산 범위를 정리했습니다.

## 빠른 실행

원본 데이터 폴더 바로 아래에 `normal/`과 `abnormal/`이 있어야 합니다. CSV는 헤더 없는 시간·진동값 2열이며 한 파일이 예측 한 건입니다. 원본 데이터는 업로드하지 않습니다.

### 최종 모델의 기존 시험 세트 평가

```bash
cd final_submission
python -m pip install -r requirements.txt
python -m src.run_final_test --data-root "데이터 폴더 경로" --output-dir "../results/final_reference_reproduction"
```

11~40번으로 고정된 모델을 학습한 뒤 1~10번을 평가합니다. `predictions.csv`, `metrics.json`, `run.log`가 저장됩니다. 기존 실행 파일이 있는 출력 폴더에는 덮어쓰지 않으므로 재실행에는 새 폴더를 지정합니다. [제출 패키지 안내](final_submission/README.md)를 참고하세요.

### v5 개발 교차검증 재현

저장소 루트에서 실행합니다.

```bash
python -m pip install -r requirements.txt
python -m src.run_experiments_v5 --data-root "데이터 폴더 경로" --output-dir "results/v5_reproduction"
```

이 명령은 11~40번만 읽고 16·32·64대역 및 기존 특징 결합을 비교합니다. 자동 생성된 `cv_report.md`와 CSV, 실행 환경 `run_info.json`은 재현 폴더에 저장됩니다. 기존 `experiment.md`는 실험 해석과 별도 시험 기록을 보존합니다.

### 학습·시험 파일 중복 점검

`final_submission/`에서 실행합니다.

```bash
python -m src.audit_data_overlap --data-root "데이터 폴더 경로" --output "../results/data_overlap_reproduction/overlap.json"
```

CSV 바이트, 진동 열의 float64 값, 평균 제거·RMS 정규화 후 소수 12자리 반올림한 신호를 각각 비교합니다. 파일·신호의 중복 여부와 측정 조건에 따른 일반화는 별도 확인 항목입니다.

## 데이터와 최종 설정

| 구분 | 번호 그룹 | 정상 CSV | 불량 CSV | 합계 |
| --- | --- | ---: | ---: | ---: |
| 개발 | 11~40 | 3,172 | 3,136 | 6,308 |
| 기존 시험 | 1~10 | 1,041 | 1,051 | 2,092 |

같은 번호의 정상·불량 폴더는 하나의 번호 그룹으로 묶습니다. 실제 모터의 물리적 대응 관계가 명시되지 않아 보수적으로 같은 그룹으로 처리했습니다. 개발 검증은 5-fold이며, 각 fold에서 24개 그룹으로 학습하고 6개 그룹을 보류합니다. 기존 분할과 seed 42·73 재분할은 동일한 30개 그룹을 재사용합니다.

- Welch: 평균 제거, Hann 512샘플, 256샘플 겹침, 세 구간 PSD 평균
- 입력: 0 Hz 제외 256개 빈을 32대역으로 묶고, 대역 상대 전력에 log10 적용
- RF: 트리 200개, 최대 깊이 제한 없음, 리프 최소 샘플 2, random_state 42
- 불량 판정: 예측 확률 0.5 이상, 정상 0·불량 1

## 코드와 기록

| 경로 | 내용 |
| --- | --- |
| [final_submission/](final_submission/) | 고정된 최종 모델의 참고 시험 실행·예측 저장·중복 점검 |
| [src/run_experiments_v5.py](src/run_experiments_v5.py) | 대역 수와 특징 결합의 개발 교차검증 |
| [src/preprocess_v4.py](src/preprocess_v4.py) | 기존 특징, Welch, 웨이블릿 패킷 특징 추출 |
| [results/v5_welch_comparison/](results/v5_welch_comparison/) | 최초 v5 개발 결과와 별도 시험 기록 |
| [results/final_reference_test/](results/final_reference_test/) | 고정 모델의 참고 시험 집계·환경 기록 |
| [results/data_overlap_audit/](results/data_overlap_audit/) | 검사 정의와 교차 집합 중복 결과 |
| [report/final_report.md](report/final_report.md) | 최종 방법과 결과 요약 |
| [docs/presentation_script.md](docs/presentation_script.md) | 수정 PPT 14장 기준 발표 대본 |

## 버전별 실험 이력

| 버전 | 주요 내용 | 실행 모듈 |
| --- | --- | --- |
| v1 | 시간 영역 특징과 LR·RF 비교 | `src.run_experiments` |
| v2 | FFT 추가, 11~34번에서 설정 선택, 35~40번 검증 | `src.run_experiments_v2` |
| v3 | 11~40번 번호 그룹 중첩 교차검증으로 세 분류기 비교 | `src.run_experiments_v3` |
| v4 | RF 고정 후 기존 특징·Welch·웨이블릿 패킷 비교 | `src.run_experiments_v4` |
| v5 | Welch 대역 수와 기존 특징 결합 비교, 최종 조합 선정 | `src.run_experiments_v5` |

v1·v2의 11~34/35~40 분리는 당시 실험의 구성입니다. 최종 개발 검증에는 11~40번의 그룹 교차검증을 사용합니다. v3의 RF F1 0.9172는 특징·설정·임계값 선택 절차의 중첩 OOF 점수이고, 고정 기준선의 세 분할 평균 0.9457과 계산 범위가 다릅니다.

재현 실행의 패키지는 requirements에 고정하고 실제 사용 버전은 결과 JSON에 저장합니다. 원래 v4 자동 기록에는 scikit-learn 1.9.1·SciPy 1.18.1이 기재되어 있어, 제출 패키지의 1.7.0·1.15.3 재현 환경과 구별해 기록합니다. 버전별 원본 결과는 보존합니다.

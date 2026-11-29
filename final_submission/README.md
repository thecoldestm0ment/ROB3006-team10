# 고정된 최종 모델의 참고 시험 평가

Welch 32대역과 랜덤 포레스트 설정을 고정해 11~40번으로 학습한 뒤, 기존 1~10번 시험 세트를 CSV 단위로 평가합니다. 1~10번 점수는 이전 실험에서 개발 방향 논의에 참고한 이력이 있으므로 참고 평가로 제시합니다. 최종 조합의 선정 근거는 개발 데이터의 그룹 교차검증입니다.

## 설치와 실행

원본 데이터 폴더 바로 아래에 `normal/{번호}/time_vib/*.csv`와 `abnormal/{번호}/time_vib/*.csv`가 있어야 합니다. CSV는 헤더 없는 시간·진동값 2열입니다.

저장소 루트에서 다음 순서로 실행합니다.

```bash
cd final_submission
python -m pip install -r requirements.txt
python -m src.run_final_test --data-root "데이터 폴더 경로" --output-dir "../results/final_reference_reproduction"
```

Windows 데이터 경로도 따옴표 안에 지정할 수 있습니다.

```powershell
python -m src.run_final_test --data-root "C:\데이터\IC-PBL 기계학습론" --output-dir "../results/final_reference_reproduction"
```

출력은 다음과 같습니다.

| 파일 | 내용 |
| --- | --- |
| `predictions.csv` | 상대 파일 경로, 번호 그룹, 정답, 불량 확률, 예측 라벨 |
| `metrics.json` | 지표, 고정 모델 설정, 데이터 수, 사용 패키지 버전, 실행 시각 |
| `run.log` | 지표와 혼동행렬의 텍스트 기록 |

출력 폴더를 생략하면 실행 시각으로 새 폴더를 만듭니다. 기존 결과가 있는 폴더를 지정하면 덮어쓰지 않습니다. 참고 시험 점수를 보고 설정을 다시 탐색하지 않습니다.

## 중복 점검

```bash
python -m src.audit_data_overlap --data-root "데이터 폴더 경로" --output "../results/data_overlap_reproduction/overlap.json"
```

파일 바이트, 진동 열의 정확한 float64 값, 평균 제거·RMS 정규화 후 소수 12자리로 반올림한 신호의 교차 집합 일치를 점검합니다. 검사 결과와 정의를 JSON에 저장합니다. 측정 조건에 따른 일반화는 새로운 데이터로 확인할 과제입니다.

전체 개발 검증과 시험 사용 이력은 [평가 절차](../docs/evaluation_protocol.md), 최종 모델의 보관된 실행 결과는 [참고 시험 기록](../results/final_reference_test/)에 있습니다.

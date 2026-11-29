# 데이터

공유 ZIP의 `normal`, `abnormal` 폴더를 `data/raw/` 아래에 배치.

| 경로 | 내용 |
| --- | --- |
| `raw/normal/{1~40}/time_vib/` | 정상 데이터 |
| `raw/abnormal/{1~40}/time_vib/` | 불량 데이터 |

## 구성

| 항목 | 값 |
| --- | --- |
| 정상 CSV | 4,213개 |
| 불량 CSV | 4,187개 |
| 전체 CSV | 8,400개 |
| 파일 형식 | 1,024행 × 2열, 헤더 없음 |
| 열 순서 | 시간, 진동 측정값 |

CSV 읽기: `pd.read_csv(path, header=None, names=["time", "signal"])`

원본은 GitHub 업로드 제외. 데이터 경로는 프로젝트 폴더를 기준으로 지정. 최종 개발 검증은 11~40번 번호 그룹 단위 5-fold이다. 1~10번은 과거 개발 논의에 참고한 기존 시험 세트로, 고정 모델의 참고 평가에 사용한다. 상세 이력은 [평가 절차](../docs/evaluation_protocol.md)를 참고한다.

# 학습과 기존 시험 세트의 중복 점검

11~40번 6,308개 CSV와 1~10번 2,092개 CSV 사이에서 다음 세 기준의 교차 집합 일치를 검사했다. 각 기준에서 일치한 시험 CSV는 0개였다.

1. 원본 CSV 바이트의 SHA256
2. 진동 열 float64 값의 SHA256
3. 진동 열의 평균 제거·RMS 정규화 후 소수 12자리 반올림한 값의 SHA256

구체적인 정의와 검사 시각, 파일 수, 일치 목록은 `overlap.json`에 저장했다. 시간 열은 2·3번 신호 비교에 포함하지 않았다. 이 검사는 파일·신호 일치 여부를 확인하며, 측정 조건의 영향은 후속 분석으로 둔다.

실행은 `final_submission/`에서 한다. 기존 JSON을 덮어쓰지 않으므로 재실행에는 새 경로를 사용한다.

```bash
python -m src.audit_data_overlap --data-root "데이터 폴더 경로" --output "../results/data_overlap_reproduction/overlap.json"
```

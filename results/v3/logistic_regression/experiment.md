# Logistic Regression 모델 계열의 중첩 교차검증

fold마다 특징·설정·임계값을 선택하는 절차의 nested OOF F1은 0.8683, 정밀도는 0.8397, 재현율은 0.8989이다.

전체 개발 데이터의 별도 5-fold에서 선택한 고정 후보는 `v3_amplitude_invariant_16`, 설정 `{"C": 0.01}`, 임계값 0.500이다. 이 후보의 선택용 fold 평균 F1은 0.8918이다.

위의 nested 점수는 선택 절차에, 아래 고정 후보는 전체 개발 데이터에서의 후보 선택에 해당한다. 전체 비교는 상위 `model_comparison.csv`와 `nested_cv_folds.csv`를 참고한다. 이 CV 실행은 11~40번만 읽고, 기존 시험 사용 이력은 상위 `experiment.md`에 기록한다.

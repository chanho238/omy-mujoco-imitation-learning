# 04 · 학습 정책 평가와 Pick and Place Task 확장

학습된 ACT 정책을 OMY 로봇팔에 적용해 자율 실행하고, 물리 상태 기반의 성공 판정과 성공률 측정 코드를 구현했습니다.
이어서 **작업대 위의 공을 집어 트레이에 옮기는 새 Task**를 정의하고, 환경 구성 → 원격조작 시범 수집 → ACT 학습 → 체크포인트 선정 → 자율 실행 평가까지 진행했습니다.

![환경](records/figures/pick_place_environment.png)

## 직접 구현·확장한 부분

- **새 환경 (MJCF)**: 작업대, 자유 관절(freejoint) 공, 목표 트레이 구성 — `asset/object/ball.xml`, `asset/object/pick_place.xml`, `asset/scene_pick_place.xml`
- **Task 정의와 성공 판정** (`src/pick_place.py`)
  - 양쪽 손가락 접촉 → 일정 높이 이상 들기 → 공 전체가 트레이 내부 → 그리퍼 열고 팔 후퇴 → 공이 멈춘 상태로 일정 시간 유지
  - 서랍 열기 Task도 열림 거리·그리퍼 열림·손잡이와의 거리 조건으로 판정
- **원격조작 수집** (`src/collect_data.py`): 학습/검증 시범 분리 수집, 미저장 시범 폐기(Backspace), 저장 전 성공 상태 확인
- **학습·평가** (`src/train.py`, `src/test.py`): epoch별 체크포인트 저장, 검증 행동 오차 기록, 시도별 결과 CSV/JSON 저장
- **결과 재집계** (`src/summarize_results.py`): 가중치 없이 보관된 원본 결과로 표·그래프 재생성

## 결과

| 항목 | 결과 |
|---|---|
| 서랍 열기 정책 (30회) | 21회 성공 |
| Pick and Place 정책 (별도 평가 seed, 30회) | 26회 성공 |

![평가 결과](records/figures/manual_formal_results.png)

### 체크포인트 선정에서 확인한 점

검증 행동 오차가 가장 낮은 체크포인트가 실제 자율 실행에서는 작업을 잘 끝내지 못했습니다.
그래서 **검증 오차와 시뮬레이터 작업 완료 여부를 함께 보고** 최종 모델을 선정했고, 모델 선정에 쓴 평가와 최종 성공률을 낸 평가는 seed를 분리했습니다.

| 체크포인트 | 개발 평가(3회) | 비고 |
|---|---|---|
| epoch 10 | 3/3 | 최종 선정 |
| epoch 11 (검증 오차 최소) | 1/3 | |
| epoch 15 | 3/3 | |
| epoch 20 | 0/3 | |

### 실패 사례

30회 모두 양쪽 손가락이 공에 닿았지만, 실패한 4회는 공을 충분히 들어 올리지 못해 이후 단계로 넘어가지 못했습니다. 파지 직후의 들기 동작이 이 Task에서 가장 취약한 구간으로 보입니다.

## 실행 방법

```bash
conda create -n omy python=3.11 -y && conda activate omy
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
cd src
```

```bash
# 원격조작 시범 수집 (학습 30개 / 검증 5개)
OMY_TASK=pick_place OMY_AUTO=0 OMY_SPLIT=train OMY_SEED=20 OMY_DEMOS=30 python collect_data.py
OMY_TASK=pick_place OMY_AUTO=0 OMY_SPLIT=val OMY_SEED=1020 OMY_DEMOS=5 python collect_data.py

# 학습
OMY_TASK=pick_place OMY_DEVICE=cuda OMY_EPOCHS=20 OMY_BATCH_SIZE=8 OMY_OUTPUT=../train/pick_place_retrain python train.py

# 평가
OMY_TASK=pick_place OMY_POLICY_ROOT=../train/pick_place_retrain/epoch_10 OMY_SEED=3020 OMY_EPISODES=30 python test.py

# 보관된 결과 재집계 (프로젝트 루트에서, 가중치 불필요)
python src/summarize_results.py
```

조작 키: 방향키 XY 이동 · J/K 하강/상승 · H 정지 · Space 그리퍼 · Y/U 자세 회전 · 오른쪽 Shift 녹화 시작 · 왼쪽 Shift 저장 · Backspace 현재 시범 폐기

## 포함하지 않은 것

- 학습된 모델 가중치(`model.safetensors`): 용량 문제로 제외했고, 경로와 해시는 `train/weights_manifest.json`에 기록했습니다.
- 원본 이미지·Parquet 데이터: `records/dataset_metadata`에 시범 메타데이터만 포함했습니다.

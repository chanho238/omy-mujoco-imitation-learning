# 03 · 서랍 열기 ACT 학습: 관절공간 vs 작업공간

원격조작으로 수집한 서랍 열기 시범으로 ACT를 학습하고, 하이퍼파라미터 후보를 비교했습니다.
같은 시범을 **관절공간**과 **작업공간** 두 가지 행동 표현으로 학습해 차이를 분석했습니다.

## 실험 설계

| 구분 | 관절공간 | 작업공간 |
|---|---|---|
| state / action | 관절각 6 + 그리퍼 1 (7차원) | 말단 위치 3 + 회전 6 + 그리퍼 1 (10차원) |
| 데이터 | 원격조작 시범 3개 | 같은 시범을 순기구학(FK)으로 변환 |

- 수집 궤적 차이가 비교에 섞이지 않도록, 관절공간 시범 하나를 공통 원본으로 두고 FK로 작업공간 데이터를 만들었습니다(`src/make_paired.py`). 이미지·프레임 순서·시간은 그대로 유지하고, 변환 후 일치 여부를 검증했습니다.
- 시범 2개는 학습, 1개는 검증에 사용했습니다.
- 후보: 기준 설정 / 학습률 감소(lr_low) / chunk size 확대(chunk50)
- 정규화 L1은 공간마다 차원과 통계가 달라 **공간 안의 설정 선택**에만 쓰고, **공간 간 비교**는 같은 말단 기준점(TCP)의 위치·회전 오차와 그리퍼 명령 오차로 통일했습니다(`src/hw8_pose.py`).

## 결과

- 두 공간 모두 학습률을 낮춘 설정(lr_low)에서 검증 오차가 가장 낮았습니다.
- 선택한 설정을 seed 3개로 반복해 비교한 결과, **위치·회전 오차는 작업공간이, 그리퍼 명령 오차는 관절공간이 더 작았습니다.**
- 검증 오차의 최저점이 학습 중간에 나타나는 경우가 있어, 마지막 step과 별개로 최저 검증 체크포인트를 보관했습니다.

![검증 곡선](evidence/figures/validation_curves.png)
![seed 반복](evidence/figures/seed_curves.png)

### 한계

데이터가 시범 3개로 적고, 비교는 기록된 시범에 대한 오프라인 예측 오차입니다. 실제 자율 실행 성공률 비교는 [04](../04_act_eval_pick_and_place)에서 별도로 진행했습니다.

## 코드

| 파일 | 역할 |
|---|---|
| `src/collect_data.py` | 원격조작 수집 (`is_joint_space`로 공간 선택) |
| `src/make_paired.py` | 같은 시범의 FK 변환과 일치 검증 |
| `src/hw8_pose.py` | FK와 공통 좌표계 오차 계산 |
| `src/train_extended.py` | ACT 학습, 주기적 검증, loss·오차 그래프, 최저 검증 모델 저장 |
| `src/repeat_seeds.py`, `src/hw8_eval_common.py` | seed 반복 실행과 평균·표준편차 집계 |

## 실행 방법

```bash
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements_minimal.txt
cd src
python collect_data.py          # dataset/cabinet_opening_joint 수집
python make_paired.py           # 작업공간 데이터 생성
python train_extended.py --space both --paired --suite --steps 1000 --eval-every 100 --val-frames 0
python repeat_seeds.py
```

학습 기록(`train/extended/paired/*`의 settings·summary·loss_log·그래프)은 포함되어 있으며, 원본 데이터와 모델 가중치는 용량 문제로 제외했습니다.

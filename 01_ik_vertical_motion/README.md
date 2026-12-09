# 01 · MuJoCo 환경 구성과 역기구학 기반 수직 운동

MuJoCo에서 바닥·조명·물리 설정을 갖춘 장면을 만들고 OMY 로봇팔을 불러와 관절 제어를 실습했습니다.
역기구학으로 말단의 수평 위치를 유지하면서 높이만 위아래로 바꾸는 직선 운동을 구현하고, 궤적을 기록해 오차를 확인했습니다.

![수직 궤적](results/vertical_trajectory.png)

## 구성

| 파일 | 내용 |
|---|---|
| `asset/robotis_omy/scene.xml` | 바닥, 조명, 재질, 시간 간격·적분기 설정 |
| `scripts/test.py` | MJCF 문자열로 만든 기본 물체(상자·구) |
| `scripts/simulate.py` | 모델 로딩과 기본 시뮬레이션 |
| `scripts/move_manipulator.py` | 사인 함수 입력으로 관절 제어 |
| `scripts/move_up_and_down.py` | 역기구학 기반 말단 수직 운동과 CSV 기록 |
| `scripts/plot_results.py` | 궤적·오차 그래프 |

## 실행 방법

```bash
pip install -r requirements.txt
python scripts/move_up_and_down.py              # 뷰어 실행
python scripts/move_up_and_down.py --headless   # 뷰어 없이 계산과 CSV 저장
python scripts/plot_results.py
```

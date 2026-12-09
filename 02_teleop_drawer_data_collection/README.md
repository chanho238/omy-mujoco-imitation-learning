# 02 · 서랍 환경 구성과 원격조작 데이터 수집

슬라이딩 서랍을 MJCF로 구성하고, 키보드로 OMY 로봇팔을 조작해 서랍을 여는 시범을 LeRobot 데이터셋 형식으로 수집했습니다.
서랍장 위치를 다섯 곳으로 바꿔 가며 수집하고, 수집한 데이터를 검증·시각화했습니다.

![서랍 위치별 열기](evidence/drawer_opening_4positions.png)

<table>
  <tr>
    <td align="center"><img src="../docs/drawer_wrist_ep14.gif" width="220" alt="손목 카메라 시범 (x_plus)"/><br/><sub>서랍 위치: x_plus</sub></td>
    <td align="center"><img src="../docs/drawer_wrist_ep15.gif" width="220" alt="손목 카메라 시범 (y_minus)"/><br/><sub>서랍 위치: y_minus</sub></td>
    <td align="center"><img src="../docs/drawer_wrist_ep16.gif" width="220" alt="손목 카메라 시범 (diagonal)"/><br/><sub>서랍 위치: diagonal</sub></td>
  </tr>
</table>

<sub>키보드 원격조작으로 서랍을 여는 시범을 손목 카메라로 본 장면입니다.</sub>

## 직접 구현한 부분

- **서랍 슬라이딩 관절** (`asset/object/cabinet.xml`): Y축 slide 관절과 이동 범위 설정
- **키보드 조작** (`src/teleoperation.py`, `src/collect_data.py`): 말단 높이 이동, 로봇·서랍 초기 상태 리셋
- **LeRobot 데이터셋 생성** (`src/collect_data.py`): 손목 영상, state, action을 50 Hz로 저장
- **다양한 서랍 위치에서 수집**: center, x_minus, x_plus, y_minus, diagonal — 다섯 위치 모두에서 서랍 열기 확인
- **데이터 검증·분석** (`src/verify_scene.py`, `src/analyze_dataset.py`): 장면 구성 확인, 시범별 열림 거리·궤적 집계

![궤적](results/trajectories_topdown.png)

## 실행 방법

```bash
pip install -r requirements_snapshot.txt
cd src
python teleoperation.py     # 키보드 조작
python collect_data.py      # 데이터 수집
python visualize_data.py    # 데이터셋 시각화 (Rerun)
```

| 키 | 기능 |
|---|---|
| 방향키 | X/Y 이동 |
| J / K | 높이 감소 / 증가 |
| Y / U | 자세 회전 |
| Space | 그리퍼 개폐 |
| 0 | 이동 정지 |
| 오른쪽 Shift / 왼쪽 Shift | 녹화 시작 / 저장 및 초기화 |

`dataset/hw7_demo_v2`에 수집한 시범 데이터가 포함되어 있습니다.

# OMY 로봇팔 모방학습 (MuJoCo · LeRobot ACT)

MuJoCo 시뮬레이터에서 ROBOTIS OMY 로봇팔을 다루며, **역기구학 제어 → 키보드 원격조작 데이터 수집 → ACT 모방학습 → 학습 정책의 자율 실행 평가**까지 이어지는 과정을 단계별로 진행한 프로젝트입니다.

![Pick and Place 환경](04_act_eval_pick_and_place/records/figures/pick_place_environment.png)

## 프로젝트 구성

| 폴더 | 내용 | 핵심 |
|---|---|---|
| [04_act_eval_pick_and_place](04_act_eval_pick_and_place) | 학습 정책 자율 실행 평가, 새 Pick and Place 환경 구성과 ACT 학습 | 공을 집어 트레이에 옮기는 Task를 직접 정의하고 시범 수집부터 학습·평가까지 진행 |
| [03_act_joint_vs_workspace](03_act_joint_vs_workspace) | 서랍 열기 ACT 학습, 하이퍼파라미터 비교, 관절공간과 작업공간 비교 | 같은 시범을 두 공간으로 변환해 학습하고 물리 오차로 비교 |
| [02_teleop_drawer_data_collection](02_teleop_drawer_data_collection) | 서랍 MJCF 구성, 키보드 원격조작, LeRobot 데이터셋 수집 | 5개 서랍 위치에서 시범 수집과 데이터 검증 |
| [01_ik_vertical_motion](01_ik_vertical_motion) | MuJoCo 환경 구성과 역기구학 기반 말단 수직 운동 | 수평 위치를 유지한 채 말단 높이 제어 |

## 주요 결과

**04 · Pick and Place (직접 정의한 Task)**
- 작업대, 자유 관절 공, 목표 트레이를 MJCF로 구성하고 성공 조건(양측 접촉 → 들기 → 트레이 내부 배치 → 그리퍼 열고 후퇴 → 안정 유지)을 코드로 구현
- 키보드 원격조작으로 학습 시범 30개, 검증 시범 5개를 직접 수집하고 ACT를 학습
- 검증 오차가 가장 낮은 체크포인트가 실제 실행에서는 잘 동작하지 않아, **검증 오차와 시뮬레이터 작업 성공 여부를 함께 보고 최종 모델을 선정**
- 별도 seed의 30회 자율 실행에서 26회 완료

![최종 모델 평가](04_act_eval_pick_and_place/records/figures/manual_formal_results.png)

**03 · 관절공간 vs 작업공간 ACT**
- 같은 서랍 열기 시범을 관절공간과 작업공간(FK 변환)으로 표현해 학습률·chunk size 후보를 비교
- 선택한 설정을 seed 3개로 반복해, 위치·회전 오차는 작업공간이, 그리퍼 명령 오차는 관절공간이 더 작음을 확인

**02 · 원격조작 데이터 수집**

<table>
  <tr>
    <td align="center"><img src="docs/drawer_wrist_ep14.gif" width="220" alt="손목 카메라 시범 (x_plus)"/><br/><sub>서랍 위치: x_plus</sub></td>
    <td align="center"><img src="docs/drawer_wrist_ep15.gif" width="220" alt="손목 카메라 시범 (y_minus)"/><br/><sub>서랍 위치: y_minus</sub></td>
    <td align="center"><img src="docs/drawer_wrist_ep16.gif" width="220" alt="손목 카메라 시범 (diagonal)"/><br/><sub>서랍 위치: diagonal</sub></td>
  </tr>
</table>

<sub>키보드 원격조작으로 서랍을 여는 시범을 손목 카메라로 본 장면입니다.</sub>

## 실행 환경

- Windows 11 · WSL2 Ubuntu · VS Code · Conda (Python 3.11)
- MuJoCo 3.x · Pinocchio · LeRobot 0.3.3 · PyTorch 2.7.1 · OpenCV
- 프로젝트별 의존성과 실행 방법은 각 폴더의 README를 참고하세요.

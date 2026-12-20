# 실행 환경과 재현 범위

## 환경

기존 실험 환경: Ubuntu, Python 3.11, RTX 4090, PyTorch, MuJoCo / MuJoCo Warp, MJLab, ONNX Runtime. 학습은 512환경 병렬 GPU, 최종 공식 코스 평가는 모드당 16환경. Native MuJoCo 시연은 별도의 로컬 경량화 환경이다.

## 필요한 외부 자산 (이 저장소에 포함하지 않음)

- 공식 K1 프로젝트와 `mission/src/k1_course`, 기존 MJLab 및 로봇 자산. 기존 환경 설치 절차/잠금파일은 원 제공처의 버전을 사용한다.
- 기존 `k1_stairs.onnx` (SHA256 ` 9412f62431693cbc85a2eda47c0f77511c04a5621bc63c41b074e2abe010d90c `, 공백 제외).
- Native 시연의 `course.mjb`, `initial_state.npz` (원래 `DEMO-LITE-03`에 있었음). 이번 전달 ZIP에 없으므로 새 환경에서 실행하려면 기존 자산이 필요하다.
- 정확한 GPU 학습 재개에 필요한 중간 체크포인트, `status.txt`, `best.json`, 학습 결과 및 과거 SHA256 매니페스트. 현재 공개본에 포함하지 않는다.

## Native MuJoCo 실행 (기존 환경이 있을 때)

공개본에는 기존 시연 스크립트와 원본 경로 의존 스크립트를 보존했다. 아래 새 실행 도우미는 기존 K1 가상환경과 에셋 경로를 환경 변수로 지정하고, 공개 잔차 모델과 MC 데이터로 실행하도록 구성했다. 이 환경에서 실제 시뮬레이션 실행은 하지 못했으므로 검증된 설치·실행 보장은 아니다.

```bash
export K1_PROJECT="$HOME/projects/kw_rl_termprj_2026"
export K1_ASSETS="$HOME/k1_experiments/DEMO-LITE-03"
export K1_ONNX="$HOME/k1_experiments/BASELINE-POLICIES/k1_stairs.onnx"
bash scripts/run_native_demo.sh
# 영상 기록 모드
bash scripts/run_native_demo.sh record
```

GPU 공식 평가와 로컬 시연 결과가 동일할 필요는 없다. 시연은 자체 기하학 판정을 사용한다. 공식 평가 결과는 원시 JSON을 기준으로 한다.

## 모델과 원본 무결성

공개 모델 `models/residual_20cm.pt`, `models/residual_35cm.pt`에는 원본 체크포인트의 `net.actor.res.*` 텐서 8개를 `res.*`로 이름을 맞춰 저장했다. 원본 동결 Base 및 Critic 가중치는 포함하지 않았다. 기존 Native `load_residual_checkpoint()` 로더와 호환되는 키 형식이다. 텐서 값 완전 일치, 유한값, MLP strict load를 확인했다. 공식 평가에 쓰였던 전체 체크포인트의 해시는 원시 결과에 보존한다. 공개 잔차 파일은 전체 학습 재개용이 아니다. 공개 전 잔차 모델 및 프로젝트 영상/코드의 공개 권한을 확인해야 한다.

| 원본 파일 | SHA256 |
|---|---|
| best_20cm.pt | `84f2ad6baa40a3d0419f9f41ea2e3a0242a2c779c60f477c36fb95e04061dde1` |
| best_35cm.pt | `b9ff0ed152b7189bcc70e79412aac9d083485e4fe35fa5285976b34eb04bda17` |
| k1_stairs.onnx | `9412f62431693cbc85a2eda47c0f77511c04a5621bc63c41b074e2abe010d90c` |
| eval_final_split_hurdle_result.json | `8167ca5339c0991250064391e1beb002e3bcd7c2e157f1adfbeae4d89f901a00` |

`code/train_eval/k1_official_safe_driver.py`는 기존 NN03_CORE_SOURCE 백업의 파일을 복원했으며 최종 공식 결과에 기록된 SHA256과 일치했다. MC 데이터 중 공식 결과에 SHA가 기록된 파일도 일치한다.

## 공개본 편집 내역

- 원본 실험 코드는 가급적 보존했다. 과거 GPU 서버 SSH 다운로드 주소가 출력되던 2개 스크립트에서 해당 출력 줄만 제거했다. 따라서 해당 소스의 공개본 해시는 과거 원본 해시와 다르다.
- 결과 JSON은 편집 없이 보존했다. 과거 서버 파일 경로는 당시 실험 기록이며 현재 실행 경로가 아니다.
- 원본 GPU 평가 스크립트는 과거 경로와 매니페스트를 검증하는 역사적 코드다. 공개본에서 즉시 실행되지 않으며, 원본 체크포인트 및 누락 자산을 복구해야 한다.
- 실험 결과 CSV는 제공 JSON의 요약과 per-env 결과에서 재계산했다. 커리큘럼 중간 수치와 과거 계단·축구 연구 내용은 연구자의 기존 발표 및 제공 기록에서 가져왔다.
- 코드 문법 검사와 모델 텐서 확인은 수행했지만 실제 로봇 시뮬레이션을 재실행하지 않았다.
- 재학증명서와 학번이 포함된 발표 파일은 공개 저장소에 포함하지 않았다. 지원 이메일에 별도 제출할 수 있다.

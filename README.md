# 수위 예측 모델 선택·평가 이력의 로컬 원장 기록

센서마다 2024년 검증 구간에서 후보 모델 세 개를 비교하고, 선택한 모델과 검증 보고서의 해시를 로컬 이더리움 개발망(Anvil)의 계약에 등록합니다. 2025년 시험 단계는 이 등록을 조회해 선택된 모델 버전만 평가하고, 그 보고서 해시를 다시 등록합니다.

사용한 후보 모델은 CNN-LSTM, Chronos-2, Persistence 모델(마지막 관측 수위를 그대로 사용).

이 폴더에는 계약, 원장 기록·검토 코드, 평가 규칙이 들어 있고 모델 가중치, 학습 코드, 수위 자료는 들어 있지 않습니다.

## 이 폴더만으로 재현할 수 없는 부분

모델 선택과 시험 단계(`select`, `test`, `demo`, `showcase`)는 `blockchain/`의 상위 작업공간에서 아래 자료를 읽으나, 이 폴더에 포함되지 않아 재현은 안됩니다.

| 폴더 밖 자료 | 용도 |
|---|---|
| 학습을 마친 CNN-LSTM·Chronos-2 체크포인트와 학습 기록(run manifest, completion record) | 후보 모델, 센서별 정규화, 입력 규약 |
| 학습 코드(두 모델의 정의) | 저장된 아키텍처 복원. 학습 기록의 SHA-256과 다르면 실행을 reject. |
| Chronos-2 사전학습 가중치 | Chronos-2 후보 구성 |
| 5분 수위·강우 캐시, 검증·시험 구간의 입력 시작 인덱스, 정적 특성 표 | 모델 입력과 정답 |
| CUDA GPU(BF16 지원) | 학습 모델 추론 |

## 이 폴더만으로 가능한 것

계약 컴파일, 로컬 개발망 실행, 계약 배포와 배포 검증까지 할 수 있습니다.

### 환경

원장 부분에는 NumPy와 Web3만 필요합니다. [requirements.txt](requirements.txt)는 모델 단계까지 포함한 전체 실행 환경입니다.

```bash
python -m pip install numpy==2.2.6 web3==7.14.0
```

### 도구 준비와 계약 컴파일

[setup_tools.sh](setup_tools.sh)는 공식 배포본에서 [Foundry 1.7.1](https://github.com/foundry-rs/foundry/releases/tag/v1.7.1)의 `anvil`·`forge`와 [Solidity 0.8.28](https://github.com/ethereum/solc-bin/blob/gh-pages/linux-amd64/list.json) 컴파일러를 받고, 받은 파일의 SHA-256을 확인한 뒤 `blockchain/.tools/`에 설치합니다. 아래 명령은 `blockchain/` 폴더를 포함한 상위 디렉터리에서 실행합니다.

```bash
bash blockchain/setup_tools.sh
blockchain/.tools/forge build --root blockchain \
  --use "$PWD/blockchain/.tools/solc" --offline
```

컴파일 결과는 `blockchain/out/`에 생깁니다.

### 로컬 개발망과 배포

첫 번째 터미널에서 로컬 개발망을 열어 수행합니다. 아래는 다른 서비스와 포트가 겹치지 않도록 임의로 18545번을 사용했습니다.

```bash
blockchain/.tools/anvil --host 127.0.0.1 --port 18545 --chain-id 31337
```

두 번째 터미널에서 두 계약을 배포합니다. 패키지 이름이 폴더 이름이므로 `blockchain/`의 상위 디렉터리에서 실행하고, 출력 폴더를 지정합니다.

```bash
python -m blockchain deploy --rpc http://127.0.0.1:18545 --output-dir runs/local
```

`runs/local/ledger.json`에 다음 값이 기록됩니다.
- 두 계약의 주소, 배포 거래, 코드 해시
- 체인 ID와 제네시스 블록 해시
- 평가자 계정(Anvil 첫 번째 계정)과 검토자 계정(두 번째 계정)
- 거래별 `gasUsed`, `effectiveGasPrice`, 수수료

Anvil을 새로 시작하면 체인이 달라지므로 이전 `ledger.json`과 연결되지 않습니다. 이때는 새 출력 폴더에 다시 배포해야 합니다.
Anvil 상태를 다음 실행에서 이어 쓰려면 시작할 때 [상태 파일](https://www.getfoundry.sh/reference/anvil/anvil)을 지정해야 합니다. 상태 파일과 출력 폴더는 한 쌍으로 보관됩니다.

```bash
mkdir -p runs/persistent
blockchain/.tools/anvil --host 127.0.0.1 --port 18545 --chain-id 31337 \
  --state runs/persistent/anvil-state.json --state-interval 15
python -m blockchain deploy --rpc http://127.0.0.1:18545 --output-dir runs/persistent
```

## 계약

| 계약 | 규칙 |
|---|---|
| [SelectionRegistry](contracts/SelectionRegistry.sol) | 실험 ID·센서 ID 조합마다 선택을 한 번만 등록. 평가자 계정만 등록 가능. 규칙 해시, 모델 버전, 보고서 해시 가운데 비어 있는 값이 있으면 reject. |
| [TestRegistry](contracts/TestRegistry.sol) | 계약 간 호출로 선택 기록을 조회. 선택이 없으면 `SelectionRequired`로, 선택된 버전과 다른 모델 버전이면 `VersionMismatch`로 reject. 같은 조합의 시험은 한 번만 등록. |

이 계약은 평가 기록과 근거를 연결하는 방식에서 [ERC-8004](https://eips.ethereum.org/EIPS/eip-8004)를 참고한 로컬 구현입니다.

## 평가 규칙

[rules.json](rules.json)에 고정합니다. 이 파일의 SHA-256은 각 보고서와 선택 거래에 기록됩니다.

- 학습 2021~2023년, 검증 2024년, 시험 2025년이며 시간대는 `Asia/Seoul`.
- 점수는 예측시간별 RMSE 6개의 산술평균(mm).
- 정확한 동점이면 CNN-LSTM, Chronos-2, Persistence 순서로 고르고 동점 후보를 보고.
- 어느 예측시간에 유효 관측이 없거나 예측이 빠지면 실패 보고서를 저장. 선택 거래는 모든 후보의 여섯 예측시간 평가가 끝난 경우에만 등록.

## 파일 구성

| 파일 | 내용 |
|---|---|
| `contracts/` | 두 Solidity 계약 |
| `chain.py` | Anvil 연결, 배포·재사용 검증, 거래 등록과 조회 |
| `evidence.py` | 해시, 보고서 저장, 점수 계산과 재검증 |
| `forecasts.py` | 후보 모델 불러오기와 추론(폴더 밖 자료 필요) |
| `showcase.py` | 여러 센서 시연 화면(폴더 밖 자료 필요) |
| `__main__.py` | 명령행 진입점 |
| `rules.json` | 평가 규칙 |
| `setup_tools.sh`, `foundry.toml` | 도구 설치와 컴파일 설정 |

# 1D Ideal MHD Flux Neural Operator 재현

논문: "Neural Operators Learn the Local Physics of Magnetohydrodynamics" (Kim et al., 2024) 의 1D 케이스 재현

## 프로젝트 구조

```
flux_no_1d/
├── data/                      # 생성된 데이터셋
├── data_generation/           # WENO solver & 데이터 생성
│   ├── weno_solver.py        # 1D MHD WENO-JS solver
│   └── generate_dataset.py   # 데이터셋 생성 스크립트
├── models/                    # Neural operator 모델
│   ├── fno_1d.py             # 1D Fourier Neural Operator
│   └── flux_no_1d.py         # Flux Neural Operator
├── training/                  # 학습 관련
│   ├── dataset.py            # PyTorch Dataset
│   ├── loss.py               # Loss functions
│   └── train.py              # Training script
├── evaluation/                # 평가 및 테스트
│   └── evaluate.py           # 모델 평가
├── utils/                     # 유틸리티
│   └── visualization.py      # 시각화 도구
└── checkpoints/               # 저장된 모델
```

## 설치

```bash
pip install -r requirements.txt
```

## 사용법

### 1단계: 데이터 생성 (1-2일 소요)

```bash
# 테스트: 1개 샘플
python data_generation/generate_dataset.py --n_samples 1 --test

# 전체 데이터셋: 500개 샘플
python data_generation/generate_dataset.py --n_samples 500
```

### 2단계: 학습 (~1-2일 소요)

```bash
python training/train.py
```

### 3단계: 평가

```bash
python evaluation/evaluate.py --checkpoint checkpoints/flux_no_1d_epoch1000.pt
```

## 논문 설정

- Grid: 256 points (periodic)
- Variables: 7 (ρ, ρu_x, ρu_y, ρu_z, B_y, B_z, E)
- Training samples: 500
- Snapshots per sample: 500 (t=0.1 to t=0.6)
- Spatial scheme: WENO-JS order 5
- Temporal scheme: RK4
- CFL: 0.3

## 모델 아키텍처

- FNO modes: 5
- Width: 64
- Depth: 3
- Separate models for ρ, u, B, E
- Total parameters: ~8M

## 학습 하이퍼파라미터

- Optimizer: Adam (lr=1e-3, weight_decay=1e-3)
- Scheduler: CosineAnnealingWarmRestarts (T_0=100, eta_min=1e-4)
- Batch size: 5
- Epochs: 1000
- Loss weights: λ_tm=1.0, λ_consi=1.0, λ_tvd=5e-3, λ_inf=1.0

# 빠른 시작 가이드

## 📋 전체 코드 구조

전체 프로젝트 코드가 완성되었습니다! 각 파일의 역할:

```
flux_no_1d/
├── data_generation/
│   ├── weno_solver.py         ✅ WENO-JS solver (완성)
│   └── generate_dataset.py    ✅ 데이터 생성 스크립트 (완성)
├── models/
│   ├── fno_1d.py              ✅ FNO 모델 (완성)
│   └── flux_no_1d.py          ✅ Flux NO 모델 (완성)
├── training/
│   ├── dataset.py             ✅ PyTorch Dataset (완성)
│   ├── loss.py                ✅ Loss functions (완성)
│   └── train.py               ✅ Training script (완성)
├── evaluation/
│   └── evaluate.py            ✅ 평가 스크립트 (완성)
├── utils/
│   └── visualization.py       ✅ 시각화 도구 (완성)
├── requirements.txt           ✅ 의존성 (완성)
└── README.md                  ✅ 문서 (완성)
```

---

## 🚀 Step 1: 환경 설정 (5분)

```powershell
# 프로젝트 디렉토리로 이동
cd "C:\Users\ADMIN\OneDrive\바탕 화면\MHD Flux NO 재현\flux_no_1d"

# 패키지 설치
pip install -r requirements.txt
```

---

## 🧪 Step 2: 모든 모듈 테스트 (10분)

각 모듈이 제대로 작동하는지 확인:

```powershell
# 1. WENO solver 테스트
python data_generation/weno_solver.py
# ✓ Gaussian field, IC, flux, time step 테스트

# 2. FNO 모델 테스트
python models/fno_1d.py
# ✓ Spectral conv, Fourier layer, FNO 테스트

# 3. Flux NO 모델 테스트
python models/flux_no_1d.py
# ✓ Stencil, flux, residual, time step 테스트

# 4. Loss 함수 테스트
python training/loss.py
# ✓ Physical flux, individual losses 테스트

# 5. Visualization 테스트
python utils/visualization.py
# ✓ 더미 데이터로 plot 테스트
```

**모든 테스트가 통과하면 ✅ 다음 단계로!**

---

## 📊 Step 3: 데이터 생성

### Option A: 빠른 테스트 (1개 샘플, ~5분)

```powershell
python data_generation/generate_dataset.py --test
```

이렇게 하면:
- 1개 샘플만 생성
- `data/test/` 폴더에 저장
- 자동으로 검증 & 시각화

**생성된 파일 확인:**
- `data/test/train_1d_mhd.npy` (데이터)
- `data/test/data_verification.png` (검증 plot)
- `data/test/time_evolution.png` (시간 진화)

### Option B: Full Dataset (500 샘플, ~1-2일)

```powershell
# 전체 데이터셋 생성
python data_generation/generate_dataset.py --n_samples 500
```

**💡 Tip**: 데이터 생성하는 동안 다른 코드 공부하기!

---

## 🎯 Step 4: Training

### Option A: 테스트 데이터로 빠른 학습 (1 epoch)

```powershell
# 테스트 데이터로 1 epoch만 돌려보기
python training/train.py --data_path data/test/train_1d_mhd.npy --epochs 1 --batch_size 1
```

**확인사항:**
- Loss가 계산되는지
- Gradient가 흐르는지
- GPU 메모리 사용량

### Option B: Full Training (1000 epochs, ~1-2일)

```powershell
# 전체 학습 (논문 설정)
python training/train.py --data_path data/train_1d_mhd.npy --epochs 1000 --batch_size 5 --device cuda
```

**학습 중 체크:**
- `checkpoints/` 폴더에 100 epoch마다 저장
- `checkpoints/training_history.png` 주기적으로 확인
- Loss가 감소하는지 확인

**중간에 멈췄다면 재개:**
```powershell
python training/train.py --resume checkpoints/flux_no_1d_epoch500.pt
```

---

## 📈 Step 5: Evaluation

```powershell
# Short-term evaluation (10개 test 샘플)
python evaluation/evaluate.py --checkpoint checkpoints/flux_no_1d_epoch1000.pt --n_test 10

# Long-term inference test
python evaluation/evaluate.py --checkpoint checkpoints/flux_no_1d_epoch1000.pt --long_term --long_term_steps 1000
```

**생성되는 결과물:**
- `evaluation_results/comparison.png` - 예측 vs 실제 비교
- `evaluation_results/error_evolution.png` - 오차 시간 진화
- `evaluation_results/spacetime_*.png` - 각 변수의 시공간 진화
- `evaluation_results/long_term_trajectory.npy` - 장기 예측 궤적

---

## 🎓 학습 순서 추천

### Day 1: 기초 이해 & 테스트
1. ✅ 모든 모듈 테스트 실행
2. 📖 `weno_solver.py` 읽기 (WENO가 뭐하는지)
3. 📖 `fno_1d.py` 읽기 (FNO 구조)
4. 🧪 테스트 데이터 1개 생성

### Day 2-3: 모델 이해
1. 📖 `flux_no_1d.py` 읽기 (핵심!)
2. 📖 `loss.py` 읽기 (각 loss의 의미)
3. 🧪 1 epoch 학습 테스트
4. 🚀 Full 데이터 생성 시작 (백그라운드)

### Day 4-10: Full Training
1. 📊 Full training 시작
2. 📖 논문 정독 (특히 Section 3)
3. 📈 Training history 모니터링
4. 🎨 중간 결과 시각화

### Day 11+: Evaluation & Experiments
1. 📊 모델 평가
2. 🔬 다양한 초기조건 테스트
3. 📝 결과 분석 & 정리

---

## 🐛 문제 해결

### GPU 메모리 부족
```powershell
# Batch size 줄이기
python training/train.py --batch_size 1

# 또는 CPU 사용
python training/train.py --device cpu
```

### 데이터 생성이 너무 느림
```python
# weno_solver.py에서 numba 확인
# @jit 데코레이터가 작동하는지 체크
```

### Loss가 발산
- Learning rate 줄이기: `--lr 1e-4`
- Gradient clipping은 이미 적용됨 (max_norm=1.0)
- TVD loss weight 조정: `lambda_tvd=1e-3`

---

## 📊 예상 결과

**논문 Table 1 재현 목표:**
- t=0.2 기준
- Rel L2 (ρ): ~3.5e-3
- Rel L2 (u): ~3.5e-2
- Rel L2 (B): ~1.5e-2
- Rel L2 (E): ~5e-3

**Training 시간:**
- 1 epoch: ~10-20분 (GPU 기준)
- 1000 epochs: ~1-2일

**모델 크기:**
- Parameters: ~8M (논문 Table 6)
- Checkpoint: ~120 MB

---

## 🎯 다음 단계

1차원 재현 성공 후:
1. 2D MHD로 확장
2. 다른 PDE 문제 적용
3. 모델 개선 실험

---

## 💡 유용한 명령어

```powershell
# 데이터 크기 확인
python -c "import numpy as np; data=np.load('data/train_1d_mhd.npy'); print(f'Shape: {data.shape}, Size: {data.nbytes/1e9:.2f} GB')"

# 모델 파라미터 수 확인
python -c "from models.flux_no_1d import FluxNO1D; m=FluxNO1D(); print(f'{m.count_params():,}')"

# GPU 메모리 확인
nvidia-smi
```

---

**준비 완료! 🚀**

질문이 있으면 언제든지 물어보세요!

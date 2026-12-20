# 3D Pose Action Recognition

## 1. Python version + install command
- **Python:** 3.10 (Miniconda `ai_ml` 환경 기준)
```bash
pip install -r requirements.txt

python scripts/p3_train_mlp.py

python scripts/p4_predict.py
#실행 후 브라우저에서 http://localhost:8080 접속 (종료: Ctrl+C)

#4. Results summary
#Val (v5, n=115): Accuracy 87.8% | Balanced Accuracy 89.1% | val_loss = 0.3724

#Test (v5, idle_thr=0.45, n=6): Clip Accuracy 83.3% (5/6) | Balanced Accuracy 80.0% | Window Accuracy 58.3% (14/24)

#핵심 액션 4종(punch, defense, dodge, kick) 정답

#유일한 오분류: test_idle.npz → dodge (conf=0.926)

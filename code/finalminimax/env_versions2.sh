#!/bin/bash
source ~/.bashrc
conda activate /home/share/zhouych/cof/maceiso
python - <<'PYEOF'
mods = ['matplotlib', 'pandas', 'sklearn', 'cuequivariance_torch', 'cuequivariance', 'tqdm', 'yaml']
for m in mods:
    try:
        mod = __import__(m)
        print(m, getattr(mod, '__version__', 'version unknown'))
    except Exception as e:
        print(m, 'NOT AVAILABLE', type(e).__name__)
PYEOF
conda list -n /home/share/zhouych/cof/maceiso 2>/dev/null | grep -iE '^(python|torch|e3nn|rdkit|xgboost|numpy|scipy|joblib|matplotlib|pandas|scikit-learn) ' | head -20

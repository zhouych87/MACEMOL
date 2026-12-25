#!/bin/bash
source ~/.bashrc
conda activate /home/share/zhouych/cof/maceiso
python - <<'PYEOF'
import sys
print('python', sys.version.split()[0])
import numpy; print('numpy', numpy.__version__)
import torch; print('torch', torch.__version__)
print('cuda_build', torch.version.cuda)
print('cudnn', torch.backends.cudnn.version())
import e3nn; print('e3nn', e3nn.__version__)
import rdkit; print('rdkit', rdkit.__version__)
import xgboost; print('xgboost', xgboost.__version__)
try:
    import joblib; print('joblib', joblib.__version__)
except Exception as e:
    print('joblib', 'n/a')
try:
    import scipy; print('scipy', scipy.__version__)
except Exception:
    print('scipy', 'n/a')
PYEOF
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1

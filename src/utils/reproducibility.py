"""Graines fixes pour que deux lancements identiques donnent le même résultat."""
import os
import random

import numpy as np


def set_seed(seed: int) -> None:
    """Fixe Python, NumPy et (si installé) torch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
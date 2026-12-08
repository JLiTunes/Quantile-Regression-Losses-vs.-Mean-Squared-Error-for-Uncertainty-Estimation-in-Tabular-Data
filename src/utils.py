import random
import numpy as np

def set_seed(seed):
    """Seed Python's and NumPy's random generators so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed) 
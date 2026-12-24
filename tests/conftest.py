import os

import matplotlib

# One thread per model. The test data is small, and on a busy machine many threads waiting for
# each other are far slower than one. This has to be set before scikit-learn is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")
matplotlib.use("Agg")  # draw without opening windows

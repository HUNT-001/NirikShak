import os

# numpy's math library otherwise starts a thread on every core, slow ones included, and they wait for each other while
# Llama or the camera page is busy: 173 instead of 59 ms per board on a fully loaded 4-core machine. Must be set before
# numpy is first imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

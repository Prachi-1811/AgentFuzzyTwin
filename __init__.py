"""AgentFuzzyTwin: federated fuzzy learning with per-patient digital twins for ECG classification."""
import os
# Needed for deterministic cuBLAS kernels; must be set before the first CUDA matmul.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

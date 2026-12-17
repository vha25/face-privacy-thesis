import sys
from pathlib import Path
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "app")
)

from biometric_core import (
    create_matrices,
    templates_from_samples
)

passed = 0
total = 0


def check(name, condition):
    global passed, total
    total += 1
    if condition:
        passed += 1
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}")


print("=" * 60)
print("BIOHASHING - IMPLEMENTATION TEST")
print("=" * 60)

rp, q = create_matrices()

rng = np.random.default_rng(42)
samples = rng.standard_normal((5, 512)).astype(np.float32)

template = templates_from_samples(
    samples, rp, q
)["biohashing"]

print("\n1. Matrix and template validation")

check("Projection matrix shape: (512, 128)",
      q.shape == (512, 128))

check("Projection matrix dtype: float32",
      q.dtype == np.float32)

check("All matrix values are finite",
      np.isfinite(q).all())

identity = np.eye(128)
gram = q.T @ q

orth_error = np.max(np.abs(gram - identity))

check("Orthonormal columns: Q.T @ Q = I",
      orth_error < 1e-5)

print(f"       Max orthonormality error: {orth_error:.10f}")

check("Template shape: (128,)",
      template.shape == (128,))

check("Template dtype: uint8",
      template.dtype == np.uint8)

check("Template contains only binary values",
      np.isin(template, [0, 1]).all())

print("\n2. Deterministic transformation")

repeated = templates_from_samples(
    samples, rp, q
)["biohashing"]

check("Same input and key produce the same template",
      np.array_equal(template, repeated))

print("\n3. Numerical correctness test")

# Controlled input embeddings
x = np.zeros((5, 512), dtype=np.float32)

x[0, :3] = [1, -1, 1]
x[1, :3] = [1, -1, -1]
x[2, :3] = [1,  1, 1]
x[3, :3] = [-1, 1, -1]
x[4, :3] = [-1, -1, 0]

# Controlled orthonormal projection matrix
q_test = np.eye(512, 128, dtype=np.float32)

# Use the same matrix for the auxiliary RP branch
rp_test = q_test.copy()

actual = templates_from_samples(
    x, rp_test, q_test
)["biohashing"]

# Independently calculated majority vote
expected = np.zeros(128, dtype=np.uint8)
expected[:3] = [1, 0, 0]

check("Quantization and majority vote are correct",
      np.array_equal(actual, expected))

print(f"       Expected first 3 bits: {expected[:3]}")
print(f"       Actual first 3 bits:   {actual[:3]}")
print(f"       Mismatched bits: {np.count_nonzero(actual != expected)}")

print("\n" + "=" * 60)
print(f"RESULT: {passed}/{total} tests passed")
print("=" * 60)

sys.exit(0 if passed == total else 1)

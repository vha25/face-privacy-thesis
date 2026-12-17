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
print("RANDOM PROJECTION - IMPLEMENTATION TEST")
print("=" * 60)

rp, q = create_matrices()

rng = np.random.default_rng(42)
samples = rng.standard_normal((5, 512)).astype(np.float32)

template = templates_from_samples(
    samples, rp, q
)["random_projection"]

print("\n1. Matrix and template validation")

check("Projection matrix shape: (512, 128)",
      rp.shape == (512, 128))

check("Projection matrix dtype: float32",
      rp.dtype == np.float32)

check("Template shape: (128,)",
      template.shape == (128,))

check("Template dtype: float32",
      template.dtype == np.float32)

check("All values are finite",
      np.isfinite(rp).all() and np.isfinite(template).all())

check("Template L2 norm is approximately 1",
      np.isclose(np.linalg.norm(template), 1.0))

print(f"       L2 norm: {np.linalg.norm(template):.8f}")

print("\n2. Deterministic transformation")

repeated = templates_from_samples(
    samples, rp, q
)["random_projection"]

check("Same input and key produce the same template",
      np.array_equal(template, repeated))

print("\n3. Numerical correctness test")

# Five controlled input embeddings
x = np.zeros((5, 512), dtype=np.float32)
x[:3, 0] = 1.0
x[3:, 1] = 1.0

# Controlled projection matrix
r = np.zeros((512, 128), dtype=np.float32)
r[0, :2] = [3.0, 4.0]
r[1, :2] = [0.0, 2.0]

q_test = np.eye(512, 128, dtype=np.float32)

actual = templates_from_samples(
    x, r, q_test
)["random_projection"]

# Independently calculated expected result
expected = np.zeros(128, dtype=np.float32)
expected[:2] = [1.8, 4.4]
expected /= np.linalg.norm(expected)

check("Calculated template matches expected template",
      np.allclose(actual, expected, atol=1e-6))

print(f"       Expected: {expected[:2]}")
print(f"       Actual:   {actual[:2]}")
print(f"       Max error: {np.max(np.abs(actual - expected)):.10f}")

print("\n" + "=" * 60)
print(f"RESULT: {passed}/{total} tests passed")
print("=" * 60)

sys.exit(0 if passed == total else 1)

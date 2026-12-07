"""Trivial GPU check script for Google Colab."""

import subprocess
import sys

print("Python:", sys.version)
res = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
print("nvidia-smi exit:", res.returncode)
print(res.stdout or res.stderr)
print("DONE hello_gpu")

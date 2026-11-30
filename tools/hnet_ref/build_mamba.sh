#!/usr/bin/env bash
# Build mamba-ssm on this box (aarch64, CUDA 13, sm_121a).
#
# The upstream package does not build here as it stands. Three separate things have to
# be fixed, and this script does all three:
#
#   1. The PyPI sdist ships without its CUDA sources (csrc/selective_scan/*.cpp is
#      missing), so the build has to come from the git source, not from PyPI.
#   2. CUDA 13 dropped the compute_53/62/70 targets that mamba's setup.py hardcodes;
#      nvcc aborts with "Unsupported gpu architecture 'compute_53'". The arch list is
#      rewritten to the targets CUDA 13 still knows.
#   3. torch 2.15's headers need C++20, but mamba compiles with -std=c++17, which
#      fails with "#error C++20 or later compatible compiler is required".
#
# Older mamba (2.2.4) also fails against CUDA 13's CUB: reverse_scan.cuh uses
# cub::LaneId and cub::CTA_SYNC, which no longer exist. 2.3.2 has those fixed, so that
# is the tag used here.
#
# After this, `import mamba_ssm` works and its Triton SSD kernel runs on the GPU.
# Note that `uv run` re-syncs the project environment against uv.lock and can remove
# packages that are not in the lock; if that happens, re-run this script.
set -euo pipefail

SRC="${SRC:-/tmp/mamba-main}"
MAX_JOBS="${MAX_JOBS:-6}"

if [[ ! -d "$SRC" ]]; then
  git clone --depth 1 --branch v2.3.2 https://github.com/state-spaces/mamba "$SRC"
fi

python3 - "$SRC" <<'PY'
import re
import sys
from pathlib import Path

setup = Path(sys.argv[1]) / "setup.py"
s = setup.read_text()

# (2) the architecture list
old_block = re.search(r"        cc_flag\.append\(\"-gencode\"\)\n(?:.*\n)*?            cc_flag\.append\(\"arch=compute_90,code=sm_90\"\)\n", s)
if old_block and "compute_120" not in s:
    new_block = """        # CUDA 13 dropped sm_53/62/70; this box is sm_121a (compute capability 12.1),
        # so build only for architectures the toolkit here still knows.
        for _arch in ("compute_80,code=sm_80",
                      "compute_87,code=sm_87",
                      "compute_90,code=sm_90",
                      "compute_120,code=sm_120"):
            cc_flag.append("-gencode")
            cc_flag.append(f"arch={_arch}")
"""
    s = s[:old_block.start()] + new_block + s[old_block.end():]

# (3) the C++ standard
s = s.replace("-std=c++17", "-std=c++20")

setup.write_text(s)
print("patched", setup)
PY

cd /home/chaana/repos/prosium
export PATH="$HOME/.local/bin:$PATH"
export MAX_JOBS TORCH_CUDA_ARCH_LIST="12.1" MAMBA_FORCE_BUILD=TRUE
uv pip install --no-build-isolation --no-deps "$SRC"

.venv/bin/python - <<'PY'
import torch
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
x = torch.randn(1, 64, 4, 8, device="cuda", dtype=torch.bfloat16)
dt = torch.rand(1, 64, 4, device="cuda", dtype=torch.bfloat16)
A = -torch.ones(4, device="cuda")
b = torch.rand(1, 64, 1, 1, device="cuda", dtype=torch.bfloat16)
c = torch.ones(1, 64, 1, 1, device="cuda", dtype=torch.bfloat16)
out = mamba_chunk_scan_combined(x, dt, A, b, c, chunk_size=32)
print("mamba-ssm built; SSD kernel OK", tuple(out.shape))
PY

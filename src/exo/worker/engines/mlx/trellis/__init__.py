# SPDX-License-Identifier: Apache-2.0
"""Metal kernels for trellis-coded (oMLX oQh format version 2) weights.

oQh v2 checkpoints (``config.json`` ``omlx_oqh.version == 2``) store their decoder
linears and experts as trellis codes: 16 x 16 tiles of FITQ code types t2..t6, with
block-Hadamard rotations on the input and output. MLX has no kernel for them; these JIT
Metal kernels decode the codes inside the matrix products, with no unpacked copy of the
weights:

- ``gemv``: one to four input rows (decode and the MTP verify steps);
- ``gemm``: any number of rows (prefill), simdgroup 8x8 matrices;
- ``moe``: top-k routed experts plus a gated shared expert, in two launches at decode
  and a sorted gather GEMM at prefill;
- ``linear``: the tensors of a trellis matrix and ``TrellisLinear``, a dense linear on
  the kernels.

Provenance: vendored from oMLX (https://github.com/jundot/omlx) at commit
``5872dbca35ec1f74e64229e7c0caa9c8f33b6c2f`` (main, 2026-12-11): ``omlx/custom_kernels/
trellis/{codes,gemv,gemm,moe}.py`` and the module logic of ``omlx/oqh/trellis.py``
(PRs #6211 and #6266), plus the prefill row tile rule of PR #6975 (at ``10fa79b9``) in
``moe``. Copyright 2025 oMLX contributors, licensed under the Apache
License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0); the Metal sources are
unchanged apart from kernel names. oMLX's NOTICE: "The oQh format version 2 decoders follow
the FITQ format specification (FORMAT.md), licensed under CC BY 4.0"
(https://github.com/Morrowmake/fitq, Copyright 2026 Morrowmake).

Left out, as exo runs these checkpoints on M4 (non-tensor-unit) GPUs: the M5 tensor-unit
("NAX") kernels, the CUDA helper, the trellis encoder (building checkpoints), oQh v1,
oMLX's exact-row verify mode, its stacking of sibling projections into one launch and its
fused router; see each module's docstring.
"""

# rocm_torch_env.sh — source this to run torch on the pod iGPU.
#
# THE FIX (2026-10-24, probe saga v5→v21, traj-20261024-9b28ec score=1.0):
# pod userspace is torn (rocm-7.0 + rocm-7.2.4 installed; wheels bundle
# el8-built hip64). Two crash classes, both avoided by preloading the SYSTEM
# hip64-7.0 + pod hsa-7.2.4 — the only launch-observed-working pairing (v12
# raw pass):
#   - bundled wheel hip64  -> dispatch jump to unmapped addr (thunk mismatch)
#   - hsa 7.0 (any hip64)  -> crash inside hsa at the /dev/dri/renderD128
#                             aperture mapping
# Verified: venv-rocm70 (torch 2.10.0+rocm7.0) full allocprobe + real
# MLP train steps, WITH GUFO ACTIVE (~24GiB free alongside; hibernate is
# optional now, only for big-memory runs).
export LD_PRELOAD="/opt/rocm-7.0/lib/libamdhip64.so.7:/opt/rocm-7.2.4/lib/libhsa-runtime64.so.1${LD_PRELOAD:+:$LD_PRELOAD}"
# pin_memory / cudaHostRegister still to be avoided per 2026-10-23 policy (memlock 8MiB)
# DO NOT add HSA_OVERRIDE_GFX_VERSION — 7.2.4 runtime knows gfx1151 natively.

# Multi-Prefill Ascend MemFabric Store Override (`python_override`)

When launching multiple independent Prefill servers (`P1 .. PN`) sharing a single
`ASCEND_MF_STORE_URL`, `P1` (`PD_SKIP_ASCEND_STORE_CREATE=0`) creates the MemFabric
config store while `P2 .. PN` (`PD_SKIP_ASCEND_STORE_CREATE=1`) must join the
existing store without calling store creation a second time.

## Deployment Requirement

Place your cluster container's `sitecustomize.py` (or override module) in this
directory before running multi-Prefill (`P_COUNT >= 2`) Slurm jobs. The launcher
[`run_prefill_multi_node.py`](../run_prefill_multi_node.py) mounts this directory
read-only at `/tmp/pd-study/python_override` and prepends it to `PYTHONPATH` for
`P2 .. PN`.

- If your SGLang / MemFabric image **already** natively honors
  `PD_SKIP_ASCEND_STORE_CREATE=1` or supports joining an existing store without a
  `sitecustomize.py` shim, set `ALLOW_NO_STORE_OVERRIDE=1` in the job environment.
- Otherwise, `run_prefill_multi_node.py` will fail fast before container startup
  rather than crashing inside Enroot or hitting `EADDRINUSE` during store creation.

"""Decode-latency benchmark harness.

Layout:
  config.py     load + validate configs/*.toml
  provision.py  (pod) create one venv per backend env, download weights
  run.py        (pod) orchestrator: one worker subprocess per (backend, model)
  worker.py     runs inside a backend's venv; drives the measurement protocol
  protocol.py   differential TPOT measurement
  golden.py     reference tokens from HuggingFace, and the check against them
  modelinfo.py  bytes moved per decode step, read from safetensors headers
  sysinfo.py    GPU identity and peak HBM bandwidth
  report.py     results/*.json -> summary.md

Everything except golden.py, backends/hf_torch.py and backends/obelisk*.py is stdlib-only,
so the orchestrator never needs an engine's dependencies.
"""

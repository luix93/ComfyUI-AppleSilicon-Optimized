# Apple Silicon wrapper changes

The December 31 installer selects four examples by default. The library keeps 28 graph pairs with custom Metal controls and their original identifiers. The plain wrapper control and two standalone RIFE examples are excluded. The upstream wrapper examples moved to `tests/fixtures` for serialization tests so manual copies also leave the template picker clear. Tests and fixtures remain in the source package only. The wrapper documentation links to the original media at its source revision. The dense and tile notes now link to the portable reports.

The December 31 update adds an optional MAGI-2 sampler selector, two UniPC2 BH2 schedules, CPU tests and Breakwater workflows 30 and 31. See the [solver notes](UNIPC.md) for sources and comparisons.

The December 29 Spark addition is a separate `MAGI2MacSpark` node. It specializes the packaged INT8 shader in memory, adapts the Apple Silicon pack’s H3 planner and adds workflows 28 and 29. It leaves the existing streamed wrapper, dense INT8, spatial and BF16 implementations unchanged. See [Spark notes](SPARK.md).

Built against ComfyUI-MAGI2Wrapper `e093f1b49c65b4f7d4815b853353ff83f4f43640`. The following files differ from upstream in this build. The Mac port enables MPS, streamed INT4 weights, unified-memory limits, local prompt encoding and MPS decoding. The additional change to `backend/stream.py` accepts the optional projection plan. The two patches are included for inspection in `upgrade`. The shipped code already includes both.

- `README.md`
- `BENCHMARKS.md`
- `backend/apple_memory.py`
- `backend/attention.py`
- `backend/grouped.py`
- `backend/magi2.metal`
- `backend/magi2.py`
- `backend/media.py`
- `backend/memory.py`
- `backend/metal_stream.py`
- `backend/mps.py`
- `backend/qwen_gguf.py`
- `backend/sampler.py`
- `backend/session.py`
- `backend/stream.py`
- `backend/text.py`
- `backend/turbo_vaed.py`
- `backend/unipc.py`
- `backend/unpack.py`
- `backend/weights.py`
- `nodes.py`
- `tests/test_mps.py`
- `tests/test_qwen_gguf.py`
- `tests/test_unipc.py`
- `tests/test_workflows.py`

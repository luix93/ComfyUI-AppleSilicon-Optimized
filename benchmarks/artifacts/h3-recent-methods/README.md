# September 29 H3 survey

The [survey](../../m5-ultra-h3-recent-methods.md) describes the pinned
upstream checkouts. Run GPU campaigns serially. Full tensor captures stay
local. [Timings and hashes](../../data/m5-ultra-h3-recent-methods.json)
are available in the repository.

Run `run.py --help` for the arguments. When the pack sits directly under
`custom_nodes`, the runner detects its ComfyUI root. For a separate checkout
set `COMFYUI_ROOT` to the directory containing `main.py`. Use `COMFYUI_MODELS`
for a shared model root and `BENCH_WORKSPACE` for the parent of the original
`diagnostics` directory. Other historical scripts may need path adjustments.

# H3 query caching through 131,072 tokens

December 30, 2026 · M5 Ultra · 256 GB unified memory · macOS 27.0.1

The exact H3 query cache now covers up to **131,072 packed tokens**, including text, audio and video. At 131,073 tokens the wrapper declines the call and the PyTorch route uses its native attention implementation. This limit applies to H3’s 56-head BF16 geometry. The Direct3D-V3 and other model limits stay unchanged.

[Measured outputs and timings](data/h3-qcache-131k.json) · [Regression tests](../tests/test_torch_mpp_qcache.py) · [Settings](../docs/settings.md)

## Byte comparisons

| PyTorch | Input cases | Byte comparisons | Coverage |
|---|---:|---:|---|
| 2.15.0 | 22 | 42 | Both schedules, three memory layouts, full attention and protected rows |
| 2.14.1 | 7 | 13 | Both schedules, full attention and protected rows |
| 2.14.0 | 4 | 4 | Original schedule and full attention |

Every optimized output matched the corresponding native PyTorch scaled dot product attention output in every byte. Each test used batch size 1, 56 heads, head width 128 and BF16 inputs. We checked finite nonzero results, copied the outputs to contiguous CPU storage, compared the bytes directly and recorded SHA-256 digests. Each optimized call had to increment the kernel counter without tripping the fallback flag.

The full 2.15.0 sweep covered 65,536, 65,537, 69,663, 73,808, 81,921, 91,247, 98,304, 100,003, 109,484, 117,643, 123,457, 131,009, 131,071 and 131,072 tokens. Additional cases repeated the top two lengths with different layouts. Interleaved Q/K/V storage exceeded 2³¹ elements at the upper boundary. The 2.14 builds each covered 65,537, 109,484, 131,071 and 131,072.

Protected rows attend to a longer key sequence. Cases ranged from 2,051 queries against 65,537 keys through 131,071 queries against 131,072 keys. They require explicit protected-row scope on 2.14.1 or 2.15.0. Below 8,192 queries we tested the original schedule only. The larger limit leaves precision, reduction order, build and header checks, stride guards, and opt-outs intact.

All **59 comparisons passed**. These are sampled lengths. Timings in the data file are individual synchronized GPU calls for correctness testing. They include first-use overhead where applicable.

To recheck the upper boundary, run the following from the package root in a supported PyTorch environment on Apple Silicon.

```sh
python -m pytest -q -rs tests/test_torch_mpp_qcache.py
```

The regression tests cover both schedules on supported builds, opt-outs, protected attention, and the fallback at 131,073 tokens. The wider package check passed 348 tests by default and the remaining 14 with the optional Metal tests enabled.

## Video check

A separate 1344 × 768 pi-H3 1.5 render on 2.15.0 used two steps, seed 812764035, 362 frames at 24 fps and 109,484 packed tokens. Spark and temporal caching were off. A diagnostic version admitted that single additional shape before this wider test. All 100 full attention calls moved from PyTorch to the exact query cache. The video frames, audio samples and original MP4 had identical SHA-256 digests across the two runs. Sampling took 551.47 seconds with the old guard and 436.02 seconds with the extension. These are one run per path and one prompt. We tested the 131,072 limit with attention tensors.

# What made the renderer faster?

The GPU encoder was waiting for frames. Even a thin caption caused a blend across the whole image. I reduced the area touched by each blend, reused a buffer, then generated independent frames on worker threads.

## Reproduce the blending experiment

[regions.py](regions.py) runs on synthetic inputs with Python and NumPy. It needs no recordings, private modules, video encoder or GPU. From the root of this showcase, use a fresh Python environment and run

```sh
python -m pip install numpy==2.4.4
python benchmarks/regions.py
```

The input is a deterministic RGB background with a 900 × 240 overlay fading in over 24 portrait frames at 1080 × 1920. Both methods use the same float32 alpha math. One blends every pixel. The other visits only the overlay rectangle. The timer covers the blend, excluding input generation, conversion to RGB bytes, hashing, sound and encoding. The script hashes the complete RGB sequence produced by each method and fails on a mismatch.

I ran one warm-up and three timed passes in alternating order on Windows with an Intel Core i7-9700K, Python 3.14.4 and NumPy 2.4.4. [Raw results and output hash](regions-result.json)

| CPU blending, 24 frames | Run 1 | Run 2 | Run 3 | Median |
| --- | ---: | ---: | ---: | ---: |
| Whole image | 2488.761 ms | 2439.207 ms | 3128.630 ms | 2488.761 ms |
| Overlay region | 318.339 ms | 440.128 ms | 417.453 ms | 417.453 ms |

The byte comparison is the correctness check. Timings depend on the CPU, memory traffic and load. This experiment isolates one operation. It does not reproduce a Studio export.

## Original Studio measurements

The June 2026 notes recorded one encoding wall time per configuration on an eight-core PC. I looped the same source audio, rendered one 1080 × 1920 portrait video at 24 fps with H.264 NVENC and disabled motion on the background stills. The old engine and original recording are private. The record does not identify the exact GPU model or encoder preset. The timings exclude transcription and other preparation.

| Pipeline | Video length | Encode time | Encode seconds per second of video |
| --- | ---: | ---: | ---: |
| Full-frame float64 | 47.6 s | 620.6 s | 13.04 |
| Blend float32 within layer bounds | 40.0 s | 106.6 s | 2.67 |
| Reuse the output buffer | 40.0 s | 93.8 s | 2.35 |
| Add six workers | 40.0 s | 62.3 s | 1.56 |

### Why the replay uses only two runs

An earlier AI-assisted version of the comparison multiplied rounded rates (13.0 and 1.6) by 40 and presented the results as elapsed times. That gives 520 and 64 seconds, but neither number is a recorded run. The table above preserves each clip length alongside its measurement.

The first and last videos differ in length. The overall throughput comparison is (620.6 / 47.6) ÷ (62.3 / 40.0), about **8.4×**. The interactive replay uses only the final two runs on the 40-second clip. Those isolate the worker change, about **1.5×** for the full encode. The timing bars replay measured durations.

## Quality checks

The original parallel compositor test compared serial and concurrent frame output byte for byte over 120 frames. In the current code the [encoder](../samples/code/studio_engine/encode.py#L159-L196) keeps a bounded queue and emits frames in order. The [picture placement test](../samples/tests/test_frame_speed_exact.py#L78-L94) compares the previous and current algorithms on generated images, including transparent edges. These checks cover frame data. They do not establish identity of entire encoded files.

[See the comparison](https://oleksandrpashynskyi.com/audiogram#performance) · [Try the edit](https://oleksandrpashynskyi.com/studio-demo/#cut)

# Audiogram Studio

**One voice recording in, finished captioned videos out.**

Audiogram Studio is a full-stack desktop app I built to publish recorded
readings as short videos. It takes one voice recording and produces 9:16 and
16:9 videos with word-timed captions, pictures matched to what is being read,
title cards, mastered audio, a thumbnail and the post text.

Solo project, April 2026 to present. My City Tech capstone project. 890+ commits on master.

**[Try a real transcript edit](https://oleksandrpashynskyi.com/studio-demo/#cut)** · [Open the full editor](https://oleksandrpashynskyi.com/studio-demo/#editor) · [Run the benchmark](benchmarks/)

Listen for a repeated word, cut the first take and check the result against the 27-word script. The browser preview uses your changes in this tab. The two original exports came from the desktop app.

![The Studio: the transcript, the live preview and the Look tab's picture styles](docs/images/studio-look-tab.webp)

> The source repository is private. This repository shows the architecture,
> screenshots and selected code from it. I am happy to walk through the full
> code in an interview.

## When an export erased a newer edit

I could start an export, rename the project and see the old name return when the render finished. The worker saved a copy it had loaded minutes earlier. Even a perfectly serialized write could overwrite newer data.

I kept the original settings for rendering. To save the result, the worker takes a per-project lock, reloads the current project, updates only its own fields and saves atomically. An integration test changes settings mid-render and checks that both the edit and completed export survive. This works in one server process. More processes would require a lock shared between them or a transactional store.

[Try the two save paths](https://oleksandrpashynskyi.com/audiogram#save) · [Read the Python implementation](samples/api/project_store.py#L128-L175) · [See how the UI handles failed saves, undo and rapid cuts](samples/web/src/hooks/use-audio-edits.test.tsx#L33-L79)

## At a glance

| | |
|---|---|
| Stack | Python, Flask, React, TypeScript, Vite, Tailwind CSS, Radix UI, NumPy, OpenCV, faster-whisper (CUDA), FFmpeg (NVENC), PyAV, librosa, WebSockets, agent CLI, MCP |
| Tests | Python regression tests for frame fidelity and project updates, Vitest and React Testing Library for edits, saves and undo |
| Quality gates | ruff, `mypy --strict`, size and complexity limits, a route inventory, golden-frame fingerprints |
| Decisions | 40+ written decision records, one per design change |

## What it does

- **Word-timed captions.** faster-whisper on the GPU times every spoken word.
  Captions break at natural phrases, in several caption designs.
- **Bad takes cut automatically.** When I stumble, I say "Again" and read the
  passage once more. The app matches the words heard against the source text
  with a beam search, finds the failed take and cuts it. This replaced my
  manual editing in CapCut entirely.
- **Pictures that follow the reading.** Pictures come from my own catalogue,
  suggested from what each passage names, with several motion styles.
- **Sound.** Optional voice clean-up, music and synthesised accompaniment
  under the voice, mastered to -14 LUFS.
- **Thumbnails and post text** for each platform.
- **An MCP server** lets an AI assistant fix transcripts, choose pictures and
  write titles through the app's own API, limited to an allow-list of routes.

| | |
|---|---|
| ![Text: caption designs, size, place and colour](docs/images/studio-text-tab-captions.webp) | ![Sound: the voice and what goes under it](docs/images/studio-sound-tab-voice.webp) |

*The reading's text is blurred in the screenshots.*

## Architecture

A Flask engine, a NumPy render engine, a React studio, an agent CLI and an MCP server. The
studio and the MCP server reach the engine only over HTTP on loopback; a test
enforces that layering. Full overview: **[ARCHITECTURE.md](ARCHITECTURE.md)**.

```mermaid
flowchart LR
    rec[Recording] --> whisper["Transcription<br/>faster-whisper on CUDA"]
    whisper --> model["Project model<br/>JSON on disk, atomic saves"]
    studio["React Studio"] -->|HTTP + WebSocket| api["Flask API"]
    mcp["MCP server"] -->|loopback, allow-listed routes| api
    api --> model
    api --> queue["Job queue<br/>file-backed, survives restarts"]
    queue --> engine["Render engine<br/>NumPy frame composition"]
    engine --> enc["FFmpeg / NVENC"] --> out[Videos, thumbnail, post text]
```

I built Audiogram Studio's web API, render engine, captioning workflow, thumbnail lab, agent CLI and MCP server. The agent CLI is used for editing and rendering by my multi-agent AI video pipeline.

## Engineering highlights

- **About 8× higher encoding throughput.** Smaller blends, buffer reuse and parallel frame production reduced encoding time per second of video from 13.0 to 1.6 seconds in the original portrait tests. See the [timings, method and standalone NumPy benchmark](benchmarks/).
- **Frame checks.** The image placement test keeps the earlier implementation as a reference and compares every pixel on randomized inputs.
- **Safe concurrent editing.** Every change to a project goes through one
  load-mutate-save step under a per-project lock, written atomically, then a
  WebSocket event updates the studio.
- **Renders that don't block editing.** A render freezes a copy of its inputs,
  so editing continues while it runs, and publishes its files atomically.
- **A contract between Python and TypeScript.** The lists both sides need
  (settings, choices, bounds) are generated from the Python modules into a
  TypeScript file, and a test fails when it is out of date.

## Docker deployment

I packaged Studio with Docker Compose: an Nginx reverse proxy checks sign-in before forwarding requests to the Flask/Gunicorn backend on a private Docker network. Persistent volumes keep project files, and Uptime Kuma checks service health every 20 seconds. Repeated failed sign-in attempts lock the account temporarily. I verified backup restore, GPU rendering, and CPU-only video export on a Chromebook.

## Code samples

Selected files, copied unchanged from the private repository. They import
other modules from it, so they are for reading, not running.

| File | What it shows |
|---|---|
| [`samples/code/take_finder.py`](samples/code/take_finder.py) | Finding bad takes: a beam search matching heard words to the source text |
| [`samples/tests/test_take_finder.py`](samples/tests/test_take_finder.py) | Its tests |
| [`samples/code/studio_engine/encode.py`](samples/code/studio_engine/encode.py) | Frames from worker threads into FFmpeg (NVENC or x264), BT.709 colour, clean shutdown on cancel |
| [`samples/tests/test_frame_speed_exact.py`](samples/tests/test_frame_speed_exact.py) | Optimised frame code held byte-identical to the original on random inputs |
| [`samples/api/project_store.py`](samples/api/project_store.py) | The locked, atomic load-mutate-save every project change goes through |
| [`samples/tools/audiogram_mcp/engine.py`](samples/tools/audiogram_mcp/engine.py) | The MCP server's only way out: loopback-only HTTP through an allow-list of routes |
| [`samples/tests/test_layering.py`](samples/tests/test_layering.py) | The architecture's import rules, enforced as a test |
| [`samples/web/src/hooks/use-audio-edits.ts`](samples/web/src/hooks/use-audio-edits.ts) | A React hook for recording cuts: optimistic edits queued in order, with undo kept until the save lands, and [its test](samples/web/src/hooks/use-audio-edits.test.tsx) |

## How it was built

I set the requirements, designed the editing workflow, reviewed code and tested the changes. I used AI coding tools to help implement and review the software.

One example of reviewing AI-assisted work is the [timing comparison](benchmarks/#why-the-replay-uses-only-two-runs). An earlier draft treated rounded rates as two measurements of the same clip. The original timing notes showed different clip lengths. The replay now compares two runs of equal length, and the overview reports the overall speedup per second of video.

One decision I had to make was whether to lower the resolution or frame rate to meet the render target. I kept 1080p at 24 fps. The main frames could be computed independently, so I used a bounded set of parallel tasks and wrote the frames in order. The regression check compares their output with the serial reference.

## Contact

Oleksandr Pashynskyi · [oleksandrpashynskyi.com](https://oleksandrpashynskyi.com) ·
[LinkedIn](https://www.linkedin.com/in/oleksandr-pashynskyi-930119358/)

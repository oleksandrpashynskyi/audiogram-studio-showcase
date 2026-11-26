# Architecture

> This overview is copied from the private source repository. File paths
> refer to that repository; the files under [`samples/`](samples) are copied
> from it unchanged.

Audiogram Studio is a local app: a Flask engine (`api/`), a render engine
(`code/studio_engine/`), a React Studio (`web/src/`) and an MCP server
(`tools/audiogram_mcp/`). It listens on this computer only.

## The main path

```mermaid
flowchart TD
    rec[Recording] --> add[api/projects: new project on disk]
    add --> tjob[Transcription job]
    tjob --> whisper["code/transcriber.py<br/>clean-up, Whisper, coverage checks"]
    whisper --> model["Project model<br/>transcript.json, settings, pictures"]
    studio["Studio (web/src)<br/>edits transcript, looks, sound"] -->|HTTP, load-mutate-save| api["api/ routes"]
    mcp["MCP server<br/>tools/audiogram_mcp"] -->|HTTP on loopback, allow-listed routes| api
    api --> model
    api -->|enqueue| queue["Job queue<br/>code/job_queue.py"]
    queue --> tjob
    queue --> rjob["api/render_job.py<br/>frozen copy of the inputs"]
    rjob --> engine["StudioEngine<br/>captions, pictures, titles, sound"]
    engine --> enc["encode.py<br/>frames to FFmpeg"]
    enc --> video[Finished video, thumbnail, post text]
    queue -. progress .-> ws["api/ws.py WebSocket"] -.-> studio
```

1. **Recording to transcript.** A new project is a folder under
   `data/projects/`. A transcription job runs `code/transcriber.py`: the
   recording is cleaned for hearing, heard by `faster-whisper` on CUDA with
   word timestamps, checked for stretches the recogniser skipped, and cached.
2. **Project model.** The words, settings, pictures and titles live as JSON
   and media in the project folder (`code/project_model.py`,
   `code/settings_model.py`, `code/project_defaults.py`).
3. **Studio edits.** The Studio changes a project only through the API. Every
   change goes through one load-mutate-save step in `api/project_store.py`
   under a per-project lock, then a WebSocket event tells the Studio.
4. **Job queue.** Transcription, render and preview jobs run one at a time on
   a single worker thread (`code/job_queue.py`, started by `api/jobs.py`).
   Jobs are files, so they survive a restart.
5. **Render.** `api/render_job.py` freezes the render's inputs
   (`code/render_inputs.py`) so editing can continue, runs `StudioEngine`,
   and publishes the finished files atomically
   (`code/render_publication.py`).
6. **Studio engine.** `code/studio_engine/engine.py` composes frames in numpy
   (captions in `captions.py` and `karaoke.py`, pictures and their movement
   in `engine_pictures.py`, title cards in `engine_cards.py`) and builds the
   sound (`engine_sound.py`: voice, music, `ison.py`, `bells.py`, finished
   mix in `audio.py`). `encode.py` pipes frames to FFmpeg (NVENC when
   available).
7. **The MCP server** is a client like the Studio. Its only way out is HTTP
   to the engine on loopback, through an allow-list of routes
   (`tools/audiogram_mcp/engine.py`): no deletes, no uploads, no file
   routes.

## Layers and the import rule

| Layer | Path | May import |
|---|---|---|
| Domain and engine | `code/`, `code/studio_engine/` | itself, third-party libraries |
| HTTP API | `api/` | `code/`, `api/` |
| Studio | `web/src/` | the API over HTTP only |
| MCP server | `tools/audiogram_mcp/` | the API over HTTP only |
| Tools | `tools/*.py` | `api/`, `code/` (build-time generators and gates) |

The direction is enforced by `tests/test_layering.py`: nothing under `code/`
imports `api/` or `tools/`, and the MCP server imports neither `api/` nor
`code/`. `tests/test_import_world.py` adds that `code/` is imported only as
the package `code` (never by a bare module name, never by putting `code/` on
`sys.path`) and that the booted engine loads each module once. Inside
`code/`, the project model, the Studio engine and the thumbnail designer
still import each other in both directions; that is the next thing to
untangle.

## Where state lives

- `api/state.py` holds the folders and limits: `DATA_ROOT` (default `data/`,
  or `AUDIOGRAM_DATA_ROOT`), `PROJECTS_DIR`, `JOBS_DIR`, the picture and music
  libraries (`data/broll`, `data/music`), the phone inbox, `app_settings.json`,
  and the running job queue. Other modules read these as `state.X`.
- A project is one folder, `data/projects/<id>/`, written atomically by
  `api/project_store.py`. Deleted projects wait in a bin
  (`api/project_bin.py`, `data/project_bin/`) before they are gone.
- Jobs are one JSON file each under `data/jobs/`.
- Finished videos go to the project folder; `output/` holds scratch output.
- Secrets are in `.env` (never committed).

## The web contract

The Studio needs the same lists the Python code defines: states, picture
styles, fonts, caption designs, the setting keys a project may hold, their
choices and bounds. `tools/web_contract.py` writes them from the Python
modules that define them to `web/src/lib/contract.generated.ts`. Nobody edits
that file; run `python tools/web_contract.py` after changing a list.

## How correctness is protected

- **Route inventory.** `tests/test_route_inventory.py` compares every URL rule
  and method the Flask app answers with `tests/data/route_inventory.json`, so
  an address cannot vanish or change unnoticed.
- **Web contract.** `tests/test_web_contract.py` fails when
  `contract.generated.ts` is out of date, and checks every saved setting key
  (`tests/data/setting_keys.json`) is one the web knows. The web side has
  `web/src/lib/contract.test.ts`.
- **Classic golden frames.** `tests/test_studio_parity.py` renders the Classic
  look and compares it with frozen fingerprints in
  `tests/data/classic_golden.npz`.
- **Frame and sound fingerprints.** `benchmarks/frame_fingerprints.py` renders
  a copied project with the encoder replaced by a recorder, then compares every
  frame and the sound with the file recorded from master. It is run by hand
  before an engine change merges.
- **Product rules.** `tests/test_product_rules.py` and
  `web/src/lib/product-rules.test.ts` check that effects start off, setting
  keys are never dropped, the five tabs keep their order and no setting has
  two homes.
- **Code gates.** `scripts/check.ps1` also runs size and complexity limits,
  `ruff` and `mypy --strict`.

Why things are as they are: 40+ decision records in the private repository.

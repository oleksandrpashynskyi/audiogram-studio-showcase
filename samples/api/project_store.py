"""A project on disk and in flight: its folder, its lock, the
load-mutate-save step every change goes through, the broadcast that tells
the Studio, and the summaries lists are made from."""
from __future__ import annotations

import collections
import copy
import json
import shutil
import sys
import tempfile
import threading
import uuid
from code.project_defaults import (
    ASPECT_LANDSCAPE_KEY,
    ASPECT_PORTRAIT_KEY,
    SLOT_STATE_COMPLETE,
)
from code.project_model import (
    Project,
    compute_aspect_settings_hash,
    compute_reading_settings_hash,
    compute_transcript_hash,
)
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeGuard

from flask import jsonify
from flask.typing import ResponseReturnValue

from api import state


def _api_utc_now_iso() -> str:
    """Timezone-aware UTC ISO-8601 timestamp (matches A2/A3/A4 convention)."""
    return datetime.now(UTC).isoformat()


def _is_valid_project_id(s: object) -> TypeGuard[str]:
    """Validate that `s` parses as a UUID. Path-traversal guard — any
    string that doesn't parse here cannot be used as a folder name on
    disk regardless of how the URL routing layer dispatched it."""
    if not isinstance(s, str):
        return False
    try:
        uuid.UUID(s)
    except (ValueError, AttributeError, TypeError):
        return False
    return True


def _is_valid_job_id(s: object) -> TypeGuard[str]:
    """Validate 8-char lowercase hex string. Matches Job.create_new
    convention (`str(uuid.uuid4())[:8]` — UUID4 char positions 0-7
    are always pure hex, no hyphens). Path-traversal guard for
    endpoints that use <job_id> as a filename component on disk."""
    if not isinstance(s, str) or len(s) != 8:
        return False
    return all(c in "0123456789abcdef" for c in s)


def _broadcast_project_updated(
    project_id: str, fields_changed: list[str],
) -> None:
    """B-WS-2: emit a `project.updated` event to all WebSocket
    connections subscribed to this project. Called by the four
    project-mutating handlers (A5/A6/A7/B2) after their successful
    project.save_to_disk.

    Routed through ws_broadcaster.broadcast_event (imported at boot
    block). project_id is both the spec-required field on the event
    AND the filter routing arg — they happen to be the same value.

    create_project (A5 POST) intentionally does NOT emit: the project
    list page (D1) re-fetches via /api/projects on mount/refresh.
    The wizard (D2+) only subscribes to a project AFTER it exists,
    so create-time broadcasts have no consumers.

    fields_changed is informational. The C4 frontend re-fetches the
    whole project on any project.updated event (field-level diffing
    deferred). Top-level keys for most events; B5 introduces
    nested-key paths (e.g. "slots.9x16") for render slot transitions
    so frontend can target per-slot UI updates if it ever wants to.
    """
    from code.ws_broadcaster import broadcast_event as _ws_bc
    _ws_bc(
        {
            "type": "project.updated",
            "project_id": project_id,
            "fields_changed": fields_changed,
        },
        project_id,
    )


def _validate_project_name(name: object) -> tuple[str | None, str | None]:
    """Return (cleaned_name, error_message). `cleaned` has surrounding
    whitespace stripped. Either side is None when the other is set.
    Rules: 1–200 chars, no path separators, no control characters."""
    if not isinstance(name, str):
        return None, "name must be a string"
    cleaned = name.strip()
    if not cleaned:
        return None, "name cannot be empty"
    if len(cleaned) > 200:
        return None, "name must be 200 characters or fewer"
    if "/" in cleaned or "\\" in cleaned:
        return None, "name cannot contain path separators"
    if any(ord(c) < 0x20 for c in cleaned):
        return None, "name cannot contain control characters"
    return cleaned, None


def _default_project_name() -> str:
    """Used when POST /api/projects has no name or only whitespace."""
    return f"Untitled — {datetime.now().astimezone().strftime('%Y-%m-%d')}"


def _project_dir(project_id: str) -> Path:
    """Resolve the on-disk directory for a given project id. PROJECTS_DIR
    is read fresh each call so tests can monkeypatch it."""
    return Path(state.PROJECTS_DIR) / project_id


# ─── Per-project mutation lock (concurrency hardening) ───────────────────────
# A render runs for MINUTES on the JobQueue worker thread, and the transcribe
# / correction-automated workers run for a while too. Each persists its result
# by writing project.json. If a writer loads the project once and re-saves the
# whole (now stale) snapshot, an HTTP edit (settings/name) made during that
# window is REVERTED at the next save — a classic lost update.
#
# Fix, in two parts (both required; the lock alone wouldn't help — a stale
# snapshot written under a lock still clobbers):
#   1. Every project.json read-modify-write serializes on a PER-PROJECT RLock.
#      HTTP routes acquire it in before_request (by the URL's <project_id>);
#      workers acquire it via _mutate_project / _project_lock.
#   2. Workers RELOAD-mutate-save: apply ONLY the fields they own onto a
#      FRESHLY-reloaded project, so concurrent edits to OTHER fields survive.
#
# SINGLE-PROCESS ASSUMPTION: an in-process lock only serializes threads within
# ONE process. The one-server build MUST run as a single process. If it ever
# becomes multi-worker (e.g. gunicorn -w N), this stops serializing and a
# cross-process file lock (portalocker) would be required instead.
_project_locks: dict[str, Any] = {}

_project_locks_guard = threading.Lock()


def _project_lock(project_id: str) -> threading.RLock:
    """Return the (lazily-created) RLock guarding project.json writes for
    this project id. Same lock per id; distinct lock per id. Reentrant so a
    route handler holding it via before_request can call a helper that
    re-acquires it without deadlocking."""
    with _project_locks_guard:
        lock = _project_locks.get(project_id)
        if lock is None:
            lock = threading.RLock()
            _project_locks[project_id] = lock
        return lock


def _mutate_project(project_id: str, project_dir: Path, mutator: Callable[[Project], object]) -> Project:
    """Reload-mutate-save under the per-project lock. `mutator(project)`
    applies ONLY the fields the caller owns onto a FRESHLY-reloaded project
    — never a stale snapshot — so a concurrent edit to other fields is
    preserved. Bumps updated_at and saves atomically. Returns the project."""
    with _project_lock(project_id):
        project = Project.load_from_disk(project_dir)
        mutator(project)
        project.updated_at = _api_utc_now_iso()
        project.save_to_disk(project_dir)
    return project


def _project_summary(project: Project) -> dict[str, Any]:
    """Reduced shape for GET /api/projects (list endpoint).
    `slot_states` collapses each slot's full dict to just the state string."""
    return {
        "id": project.id,
        "name": project.name,
        "created_at": project.created_at,
        "updated_at": project.updated_at,
        "state": project.state,
        "slot_states": {
            ASPECT_PORTRAIT_KEY: project.slots[ASPECT_PORTRAIT_KEY]["state"],
            ASPECT_LANDSCAPE_KEY: project.slots[ASPECT_LANDSCAPE_KEY]["state"],
        },
        "origin": copy.deepcopy(project.origin),
        "kind": project.kind,
        # The formats with a saved thumbnail, so the Projects page asks only
        # for those (a missing one is a 404 the browser reports).
        "thumbnails": [aspect for aspect in (ASPECT_LANDSCAPE_KEY, ASPECT_PORTRAIT_KEY)
                       if ((project.thumbnail or {}).get("paths") or {}).get(aspect)],
    }


def _deep_merge(target: dict[str, Any], source: dict[str, Any]) -> None:
    """Mutate `target` in place: nested dicts merge recursively;
    everything else (lists, scalars, None) is replaced. Used for PATCH
    settings so a request like {"settings": {"f14": {"x": 1}}} updates
    just `f14.x` and preserves all other settings fields."""
    for key, value in source.items():
        if (
            key in target
            and isinstance(target[key], dict)
            and isinstance(value, dict)
        ):
            _deep_merge(target[key], value)
        else:
            target[key] = value


def _current_transcript_hash(project_dir: Path) -> str | None:
    """The parsed transcript.json root's hash, or None when it is
    missing/unparseable."""
    # Current transcript hash, mirroring the render handler EXACTLY: hash
    # over the parsed transcript.json root. None if the file is
    # missing/unparseable → transcript side treated as not-stale.
    current_transcript_hash = None
    transcript_path = project_dir / "correction" / "transcript.json"
    try:
        current_transcript_hash = compute_transcript_hash(
            json.loads(transcript_path.read_text(encoding="utf-8"))
        )
    except (OSError, ValueError):
        # Missing/unreadable/unparseable → treat transcript as not-stale
        # (don't crash). OSError covers FileNotFoundError; ValueError covers
        # both json.JSONDecodeError and a non-UTF-8 UnicodeDecodeError.
        current_transcript_hash = None
    return current_transcript_hash


def _slot_is_stale(project: Project, slot_key: str, slot: dict[str, Any],
                   current_transcript_hash: str | None) -> bool:
    """Whether one serialized slot's published output is outdated."""
    publication = slot.get("publication") or {}
    if not (publication.get("filepath") or slot.get("state") == SLOT_STATE_COMPLETE):
        return False
    stored_t = publication.get("rendered_with_transcript_hash", slot.get("rendered_with_transcript_hash"))
    stored_s = publication.get("rendered_with_settings_hash", slot.get("rendered_with_settings_hash"))
    # Legacy slot missing either fingerprint → can't determine → not stale.
    if stored_t is None or stored_s is None:
        return False
    transcript_stale = (
        current_transcript_hash is not None
        and stored_t != current_transcript_hash
    )
    # Per-aspect: compare this slot against ITS aspect's effective
    # settings hash, not the whole-project hash.
    current_settings_hash = compute_aspect_settings_hash(
        project.settings, slot_key
    )
    settings_stale = stored_s != current_settings_hash
    audio_stale = _slot_audio_is_stale(project, publication)
    return bool(transcript_stale or settings_stale or audio_stale)


def _slot_audio_is_stale(project: Project, publication: dict[str, Any]) -> bool:
    """A voice version chosen after the render changes its sound.
    Outputs that predate the record were made from the
    transcribed voice (it could not change without transcribing
    again, which clears outputs), so a chosen version outdates them."""
    stored_a = publication.get("rendered_with_audio_sha256")
    current_meta = project.transcript or {}
    if stored_a:
        return bool(stored_a != current_meta.get("audio_sha256"))
    return bool(current_meta.get("audio_variant") == "version")


def _serialize_project_with_staleness(project: Project, project_dir: Path) -> dict[str, Any]:
    """Serialize a project to the API dict, augmenting each slot with a
    derived `is_stale` boolean for the frontend "OUTDATED" badge.

    `is_stale` is computed-on-read, never persisted: project.to_dict()
    deep-copies the slot dicts, so the mutations here never reach the
    stored state. Computed from the same two sources the render handler
    hashed at completion time (see _render_handler):
      - the current PARSED transcript.json root (the segment list) →
        compute_transcript_hash (shared across aspects)
      - this slot's aspect effective settings → compute_aspect_settings_hash
        (PER ASPECT, so a one-layout caption edit only flips that slot)

    Per slot:
      - non-complete slot → is_stale False
      - complete slot missing either stored hash (legacy) → is_stale False
      - complete slot → is_stale = (stored transcript hash differs from
        the current one) OR (stored settings hash differs). If the
        transcript file is missing/unparseable, the transcript side is
        treated as not-stale (we can't prove it changed → don't crash).
    """
    data = project.to_dict()

    # Settings staleness is computed PER ASPECT: each slot is compared against
    # its own aspect's effective settings (see compute_aspect_settings_hash),
    # so editing only one layout's caption overrides marks only that slot
    # outdated — the other layout stays fresh. Computed inside the loop below
    # (one hash per slot key).

    current_transcript_hash = _current_transcript_hash(project_dir)

    for slot_key, slot in data.get("slots", {}).items():
        slot["is_stale"] = _slot_is_stale(project, slot_key, slot, current_transcript_hash)

    data["reading"]["is_stale"] = _reading_is_stale(project)
    return data


class _PreviewPicture:
    """One prepared preview: the live project's frames at one revision.

    A picture evicted while its preparation is still running is released by
    the thread preparing it, once that finishes, never underneath it.
    """

    def __init__(self) -> None:
        self.ready = threading.Event()
        self.workdir = tempfile.mkdtemp(prefix="studio-frames-")
        self.engine: Any = None  # the prepared StudioEngine, set when error is None
        self.program: Any = None  # its Program (frames), set with it
        self.error: str | None = None
        self.stopped = threading.Event()  # let go: background warming stops
        self._lock = threading.Lock()
        self._discarded = False

    def finish(self) -> None:
        """Called by the preparing thread when preparation ends, either way."""
        with self._lock:
            self.ready.set()
            discarded = self._discarded
        if discarded:
            self._release()

    def close(self) -> None:
        self.stopped.set()
        with self._lock:
            if not self.ready.is_set():
                self._discarded = True
                return
        self._release()

    def _release(self) -> None:
        if self.engine is not None:
            try:
                self.engine.close()
            except Exception as exc:  # noqa: BLE001 - best-effort release
                print(f"[Preview] Could not close a preview engine: {exc}", file=sys.stderr)
        shutil.rmtree(self.workdir, ignore_errors=True)


_preview_pictures: collections.OrderedDict[tuple[Any, ...], _PreviewPicture] = collections.OrderedDict()

_preview_pictures_guard = threading.Lock()


def _forget_preview_pictures(project_id: str) -> None:
    """Drop a project's cached previews (its files are about to change)."""
    with _preview_pictures_guard:
        keys = [key for key in _preview_pictures if key[0] == project_id]
        pictures = [_preview_pictures.pop(key) for key in keys]
    for picture in pictures:
        picture.close()


def _reading_voice_fingerprint(transcript_meta: dict[str, Any], audio_meta: dict[str, Any]) -> str | None:
    """Which recording a reading is made from: the reviewed voice the
    transcript records, else (before transcription) the uploaded one."""
    return (transcript_meta or {}).get("audio_sha256") or (audio_meta or {}).get("sha256")


def _reading_is_stale(project: Project) -> bool:
    """Whether the project changed after its reading was made: the sound
    settings, the music, the title or the recording (not the pictures,
    captions or cards, which the reading does not have)."""
    publication = (project.reading or {}).get("publication") or {}
    if not publication.get("files"):
        return False
    stored_settings = publication.get("rendered_with_settings_hash")
    if stored_settings is not None and stored_settings != compute_reading_settings_hash(
            project.settings, music_tracks=project.music_tracks, name=project.name):
        return True
    stored_audio = publication.get("rendered_with_audio_sha256")
    return bool(stored_audio) and stored_audio != _reading_voice_fingerprint(project.transcript, project.audio)


# =============================================================================
#  TRANSCRIPT HISTORY — Studio undo/redo (code/transcript_history.py)
# =============================================================================

def _load_project_or_error(project_id: str) -> tuple[Project, Path, None] | tuple[Any, Any, ResponseReturnValue]:
    """(project, project_dir, None) or (None, None, error response)."""
    if not _is_valid_project_id(project_id):
        return None, None, (jsonify({"error": "Invalid project id format"}), 400)
    project_dir = _project_dir(project_id)
    try:
        return Project.load_from_disk(project_dir), project_dir, None
    except FileNotFoundError:
        return None, None, (jsonify({"error": "Project not found"}), 404)

"""The layers import in one direction (ARCHITECTURE.md, "Layers and the
import rule"): the engine never knows the server, and the MCP server speaks
to the engine over HTTP only."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
LAYERS = ("api", "code", "tools")
# The API takes nothing from the MCP server.
API_MAY_IMPORT_FROM_TOOLS: set[str] = set()


def _imports(path: Path) -> set[str]:
    """Dotted names of this repository's modules that the file imports."""
    here = list(path.relative_to(REPO).with_suffix("").parts)
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = here[:len(here) - node.level] if node.level else []
            module = ".".join(base + (node.module.split(".") if node.module else []))
            found.add(module)
    return {name for name in found if name.split(".")[0] in LAYERS}


def _files(folder: str) -> list[Path]:
    return sorted((REPO / folder).rglob("*.py"))


def _offenders(folder: str, forbidden: tuple[str, ...], allowed: frozenset[str] = frozenset()) -> list[str]:
    return [f"{path.relative_to(REPO).as_posix()} imports {name}"
            for path in _files(folder) for name in sorted(_imports(path))
            if name.split(".")[0] in forbidden and name not in allowed]


def test_the_scan_sees_real_imports():
    assert "code.studio_engine" in {".".join(n.split(".")[:2]) for n in _imports(REPO / "api" / "render_job.py")}
    assert any(n.startswith("code.") for n in _imports(REPO / "code" / "studio_engine" / "engine.py"))


@pytest.mark.parametrize(("folder", "forbidden"), [
    ("code", ("api", "tools")),                   # the engine and the project model stand alone
    ("tools/audiogram_mcp", ("api", "code")),     # the MCP server is a client: HTTP only
])
def test_a_lower_layer_never_imports_a_higher_one(folder, forbidden):
    assert _offenders(folder, forbidden) == []


def test_the_api_takes_nothing_from_tools():
    assert _offenders("api", ("tools",), frozenset(API_MAY_IMPORT_FROM_TOOLS)) == []


def test_no_module_of_the_api_imports_the_entry_point():
    """api/app.py boots the server and registers the routes; every other
    module of the API sits below it, so none of them may import it."""
    assert [f"{path.relative_to(REPO).as_posix()} imports {name}"
            for path in _files("api") if path.name != "app.py"
            for name in sorted(_imports(path)) if name == "api.app"] == []


# --- Inside code/: the areas and which way they may import ---------------------
#
# code/ holds six areas. Each may import itself and the areas below it:
#
#   shared      helpers that import nothing of this repository: fonts and text
#               fitting, cancellation, JSON files, picture decoding and facts
#   text        what the words are: caption rules and cards, alignment, the
#               source document, the edit (cuts and pauses) applied to them
#   model       the project on disk: project and settings, jobs, render inputs
#               and publication, the project operations
#   speech      hearing the recording: Whisper, the voice clean-up, finding
#               bad takes, reading a scanned page
#   engine      the render engine (code/studio_engine, engine_config, preview_engine)
#   thumbnails  the thumbnail designer (code/thumbnails, thumbnail_renderer)
#
# So the render engine never knows the project, the jobs, the transcriber or
# the thumbnail designer; the project model never knows the engine; and the
# thumbnail designer never knows the project.
SHARED = {"cancellation", "console_utf8", "file_helpers", "typography", "waveform_layout", "audio_peaks",
          "deployment_policy", "library_pictures", "picture_analysis", "picture_source", "ws_broadcaster",
          "webdav_inbox", "transcript_export", "swap_remap", "engine_config_type", "transcript_types"}
TEXT = {"caption_rules", "caption_segments", "caption_phrasing", "caption_cards", "text_alignment",
        "source_document", "edits"}
MODEL = {"project_defaults", "project_model", "project_mutation", "project_operations", "correction_operations",
         "settings_model", "job_model", "job_queue", "parsed_files", "transcript_history", "render_inputs",
         "render_publication", "render_progress", "preview_video", "shorts"}
SPEECH = {"transcriber", "whisper_runtime", "transcript_quality", "transcription_coverage", "pdf_reconcile",
          "page_text", "voice_enhance", "voice_fidelity", "voice_neural", "voice_polish", "voice_timing",
          "voice_versions", "take_finder", "take_hearing", "take_words"}
AREA_MAY_IMPORT = {
    "shared": {"shared"},
    "text": {"shared", "text"},
    "model": {"shared", "text", "model"},
    "speech": {"shared", "text", "speech"},
    "engine": {"shared", "text", "engine"},
    "thumbnails": {"shared", "text", "thumbnails"},
}
# The few edges that cross the rule, each with the reason it stays.
EXCEPTIONS = {
    # The transcription job reuses the engine's base class (configuration
    # check, stages, temp-file clean-up). Giving that base a neutral home is a
    # change to the engine's constructor, not a move; see the round-3 notes.
    ("code.transcriber", "code.studio_engine.engine_base"),
    ("code.transcriber", "code.studio_engine.engine_state"),
    # The thumbnail designer paints with the render engine's colour looks.
    ("code.thumbnails.primitives", "code.studio_engine.looks"),
    # The thumbnail renderer reads the project's aspect keys.
    ("code.thumbnail_renderer", "code.project_defaults"),
}


def _area(module: str) -> str | None:
    """The area of a module named code.x or code.pkg.y, or None if unlisted."""
    parts = module.split(".")
    if parts[0] != "code" or len(parts) == 1:
        return None
    if parts[1] == "studio_engine":
        return "engine"
    if parts[1] == "thumbnails" or parts[1] == "thumbnail_renderer":
        return "thumbnails"
    if parts[1] in {"engine_config", "preview_engine"}:
        return "engine"
    for name, members in (("shared", SHARED), ("text", TEXT), ("model", MODEL), ("speech", SPEECH)):
        if parts[1] in members:
            return name
    return None


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(REPO).with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _code_modules() -> list[Path]:
    return [p for p in _files("code") if p.name != "__init__.py" or p.parent != REPO / "code"]


def _resolved_imports(path: Path) -> set[str]:
    """Modules of code/ the file imports, `from pkg import name` resolved to
    pkg.name when that is a module."""
    here = list(path.relative_to(REPO).with_suffix("").parts)
    package = here[:-1]  # the package a relative import starts from
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[:len(package) - (node.level - 1)] if node.level else []
            module = ".".join(base + (node.module.split(".") if node.module else []))
            found.add(module)
            for alias in node.names:
                candidate = f"{module}.{alias.name}"
                if (REPO / Path(*candidate.split("."))).with_suffix(".py").is_file() \
                        or (REPO / Path(*candidate.split(".")) / "__init__.py").is_file():
                    found.add(candidate)
    return {name for name in found if name.split(".")[0] == "code" and "." in name}


def test_every_module_of_code_belongs_to_an_area():
    """A new module must be placed in an area on purpose, here."""
    unlisted = [_module_name(p) for p in _code_modules() if _area(_module_name(p)) is None]
    assert unlisted == []


def test_the_area_lists_hold_no_stale_names():
    names = {p.stem for p in (REPO / "code").glob("*.py")}
    stale = sorted((SHARED | TEXT | MODEL | SPEECH) - names)
    assert stale == []


@pytest.mark.parametrize("area", sorted(AREA_MAY_IMPORT))
def test_an_area_of_code_imports_only_itself_and_the_areas_below_it(area):
    offenders = []
    for path in _code_modules():
        me = _module_name(path)
        if _area(me) != area:
            continue
        for target in sorted(_resolved_imports(path)):
            theirs = _area(target)
            if theirs is None or theirs in AREA_MAY_IMPORT[area] or (me, target) in EXCEPTIONS:
                continue
            offenders.append(f"{me} ({area}) imports {target} ({theirs})")
    assert offenders == []


def test_the_exceptions_are_still_real_edges():
    """An exception whose import is gone must be deleted, so the list stays honest."""
    real = {(_module_name(p), t) for p in _code_modules() for t in _resolved_imports(p)}
    assert sorted(EXCEPTIONS - real) == []


def test_the_picture_modules_the_engine_and_thumbnails_share_stay_neutral():
    """picture_analysis and picture_source are read by the render engine and by
    the thumbnail designer, so they may import only each other."""
    for name in ("picture_analysis", "picture_source", "edits"):
        path = REPO / "code" / f"{name}.py"
        allowed = {"code.picture_source", "code.caption_rules", "code.caption_segments",
                   "code.transcript_types"}
        assert {t for t in _resolved_imports(path) if t not in allowed} == set(), name

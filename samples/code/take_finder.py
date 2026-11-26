"""Bad takes: where the reader stopped and read a passage again.

A reader who stumbles stops, goes back a little and reads the passage again.
The recording then holds the passage twice: a broken first attempt and the
good one after it. This finds those places and proposes cuts that keep the
last reading, the way the owner has been cutting them by hand.

1. The words heard are matched to the source text, allowing a jump back.
   Each heard word is explained as a word of the text, or as a word that is
   not in it. Reading on costs nothing; going back to read again costs a
   little, so the match only goes back where a passage really was said twice
   (a beam search over "the last word of the text read so far").
2. Every jump back is a retake: the words since the passage was first begun
   are cut, up to where it is begun again. A word said twice ("the the"),
   talk that is not in the text ("No, that wasn't good. Again.") and silence
   before the reading and after it are cut too, and long pauses are
   shortened.
3. Each cut starts and ends where the voice is silent, just before a word
   begins, so the pause before the broken attempt becomes the pause before
   the good one and no join falls inside a sound.

Without a source text only the word said twice, talk is not known, and only
an exact repeat of four or more words close together counts as a retake.

**"Again"**: a reader who says "Again" after a stumble marks the retake for
certain. The broken attempt and the word are cut, back to where the reading
after it begins, or back to the last word kept when the attempt was never
written down (the cut then follows the voice). "Again" that is a word of the
reading ("And again, bow your forehead", "born again") is left alone: with a
text, it is a word the text has there; without one, the word must stand apart
(a pause on each side) and be followed by words said just before it.

The cuts are seconds of the recording, ready for ``settings.cuts``; the
recording itself is never changed.
"""
from __future__ import annotations

from code.transcript_types import Word
from collections.abc import Iterable
from itertools import pairwise
from typing import Any

import numpy as np

from .caption_rules import normalize_token
from .edits import normalize_cuts, remove_spans
from .take_hearing import _marked, _marked_cut
from .take_words import (
    _END_KEEP,
    _FILLERS,
    _LEAD,
    _MAX_RETAKE_SECONDS,
    _MAX_RETAKE_WORDS,
    _MIN_ASIDE_VOICE,
    _MIN_ASIDE_WORDS,
    _MIN_CUT,
    _PAUSE_KEEP,
    _PAUSE_LONGER_THAN,
    _START_KEEP,
    TakeCut,
    _finite,
    _parts,
    _plain,
    _repeated,
    _repeats,
    _Voice,
    _within,
    _word_positions,
)
from .text_alignment import spoken_quotation_marks, tokenize_source

try:
    from rapidfuzz import fuzz as _fuzz
    from rapidfuzz import process as _process
except ImportError:  # pragma: no cover - rapidfuzz is a declared dependency
    _fuzz = _process = None  # type: ignore[assignment]  # None only when rapidfuzz is missing


def _retakes(norm: list[str], found: list[int | None], marks: set[int]) -> list[tuple[int, int]]:
    """Word ranges [b, i) of broken attempts: each ends where the passage is
    begun again at word i."""
    spans: list[tuple[int, int]] = []
    last = None
    for i, position in enumerate(found):
        if position is None:
            continue
        if last is not None and position <= found[last]:  # type: ignore[operator]  # found[last] is a position
            span = _retake_span(norm, found, marks, i, position)
            if span is not None:
                spans.append(span)
        last = i
    return spans


def _retake_span(norm: list[str], found: list[int | None], marks: set[int], i: int,
                 position: int) -> tuple[int, int] | None:
    """The broken attempt [b, again) that the jump back at word i ends, or None."""
    k = i - 1
    while k >= 0 and (found[k] is None or found[k] >= position):  # type: ignore[operator]  # None checked first
        k -= 1
    b, again = k + 1, i
    again = _shared_opening(norm, b, again)
    # A quotation mark said aloud before the broken attempt and not
    # said again belongs to the reading.
    while b < again and b in marks and norm[b] not in norm[b + 1:again + 1]:
        b += 1
    if b < again and _repeated(found, b, again, i):
        return (b, again)
    return None


def _shared_opening(norm: list[str], b: int, again: int) -> int:
    """Where the good reading begins when it first says again the broken one's opening words."""
    # The good reading may begin by saying again the first words of
    # the broken one ("Quote, In the begin— Quote, In the beginning"):
    # then those are where it begins.
    for t in range(min(3, (again - b) // 2), 0, -1):
        if norm[again - t:again] == norm[b:b + t]:
            return again - t
    return again


def _asides(found: list[int | None], marks: set[int]) -> list[tuple[int, int]]:
    """Runs of talk that is not in the text, where the text carries on across
    them (nothing of it was left unread there)."""
    spans = []
    k = 0
    n = len(found)
    while k < n:
        if found[k] is not None or k in marks:
            k += 1
            continue
        j = k
        while j < n and found[j] is None and j not in marks:
            j += 1
        if _is_aside(found, k, j, n):
            spans.append((k, j))
        k = j
    return spans


def _is_aside(found: list[int | None], k: int, j: int, n: int) -> bool:
    """Whether the unfound run [k, j) is long talk the text carries on across."""
    before = next((found[x] for x in range(k - 1, -1, -1) if found[x] is not None), None)
    after = next((found[x] for x in range(j, n) if found[x] is not None), None)
    length = j - k
    if length < _MIN_ASIDE_WORDS:
        return False
    if before is None or after is None:
        return True           # before the reading or after it
    unread = after - before - 1
    return unread <= max(1, length // 4)


def _exact_repeats(norm: list[str], words: list[Word]) -> list[tuple[int, int]]:
    """Without a text: a run of four or more words said again straight after
    (three are too often the text's own pattern: "the one who fell, the one
    who has power")."""
    spans = []
    n = len(norm)
    i = 0
    while i < n:
        best = None
        for size in range(8, 3, -1):
            for gap in range(4):
                j = i + size + gap
                if j + size > n:
                    continue
                if (norm[i:i + size] == norm[j:j + size] and all(norm[i:i + size])
                        and float(words[j]["start"]) - float(words[i]["start"]) <= 15.0):
                    best = (i, j)
                    break
            if best:
                break
        if best:
            spans.append(best)
            i = best[1]
        else:
            i += 1
    return spans


def find_takes(words: list[Word], *, source_text: str | None = None, voiced: np.ndarray | None = None,
               duration: float | None = None, pauses: bool = True) -> dict[str, Any]:
    """Cuts that remove bad takes from a recording.

    `words` are the recogniser's words ({word, start, end}) in time order;
    `voiced` the recording's voice activity (code/voice_timing.py); a
    `source_text` makes retakes and talk findable. Returns
    {"cuts": [TakeCut…] as dicts, "matched": share of words found in the text}.
    """
    words = _timed_words(words)
    voice = _Voice(voiced)
    if duration is None:
        duration = float(words[-1]["end"]) if words else 0.0
    if not words:
        return {"cuts": [], "matched": 0.0}

    norm = [normalize_token(str(w.get("word", "")).strip()) for w in words]
    marks = _quotation_marks(words)
    found, text = _text_positions(norm, marks, source_text)

    proposals, removed = _propose_takes(norm, words, found, marks, text, voice)

    cuts = _finished_cuts(_proposal_cuts(proposals, words, voice, duration), words, removed, voice, duration, pauses)
    matched = _matched_share(found)
    return {"cuts": [c.as_dict() for c in cuts], "matched": round(matched, 3)}


def _quotation_marks(words: list[Word]) -> set[int]:
    """Indexes of the words that are quotation marks said aloud."""
    return {i for group in spoken_quotation_marks([str(w.get("word", "")) for w in words]) for i in group}


def _finished_cuts(cuts: list[TakeCut], words: list[Word], removed: list[bool], voice: _Voice,
                   duration: float, pauses: bool) -> list[TakeCut]:
    """The proposed cuts with the edges and long pauses added, too-short ones dropped, in time order."""
    kept = [k for k in range(len(words)) if not removed[k]]
    if kept:
        _add_edge_cuts(cuts, words, kept, voice, duration, pauses)
    cuts = [c for c in cuts if c.end - c.start >= _MIN_CUT]
    cuts.sort(key=lambda c: c.start)
    return cuts


def _timed_words(words: list[Word]) -> list[Word]:
    """The words with finite times, in start order."""
    words = [w for w in words if isinstance(w, dict) and _finite(w.get("start")) and _finite(w.get("end"))]
    words.sort(key=lambda w: float(w["start"]))
    return words


def _proposal_cuts(proposals: list[tuple[int, int, str]], words: list[Word], voice: _Voice,
                   duration: float) -> list[TakeCut]:
    """Each proposed word range as a cut in seconds."""
    return [_marked_cut(words, b, i, voice, duration) if kind == "marked" else _word_cut(words, b, i, kind, voice, duration)
            for b, i, kind in proposals]


def _matched_share(found: list[int | None] | None) -> float:
    """The share of heard words found in the text (0 without a text)."""
    return 0.0 if found is None else sum(p is not None for p in found) / len(found)


def _text_positions(norm: list[str], marks: set[int], source_text: str | None) -> tuple[list[int | None] | None, list[str]]:
    """(each heard word's place in the text, or None when there is no text; the text's words)."""
    found: list[int | None] | None = None
    text = _parts(normalize_token(t) for t in tokenize_source(source_text)) if source_text and source_text.strip() else []
    if text:
        found = _word_positions(norm, text)
        for i in marks:
            found[i] = None
    return found, text


def _take(proposals: list[tuple[int, int, str]], removed: list[bool], b: int, i: int, kind: str) -> None:
    """Propose cutting words [b, i) as `kind`, marking them removed."""
    if b >= i:
        return
    proposals.append((b, i, kind))
    for k in range(b, i):
        removed[k] = True


def _propose_takes(norm: list[str], words: list[Word], found: list[int | None] | None, marks: set[Any],
                   text: list[str], voice: _Voice) -> tuple[list[tuple[int, int, str]], list[bool]]:
    """(word ranges [b, i) with their kind, which words they remove)."""
    removed = [False] * len(words)
    proposals: list[tuple[int, int, str]] = []        # word ranges [b, i) and kind

    # What the reader marked is certain, so it is taken first; a retake
    # found over it would only list it twice.
    for b, r in _marked(norm, words, found):
        _take(proposals, removed, b, r, "marked")
    marked = list(removed)
    if found is not None:
        _take_text_takes(norm, words, found, marks, voice, marked, proposals, removed)
    else:
        for b, i in _exact_repeats(norm, words):
            if not any(marked[b:i]):
                _take(proposals, removed, b, i, "retake")
    for k in _repeats(norm, found, text):
        if not removed[k] and not removed[k + 1]:
            _take(proposals, removed, k, k + 1, "repeat")
    for k, token in enumerate(norm):
        if _loose_filler(token, k, removed, found, text):
            _take(proposals, removed, k, k + 1, "filler")
    return proposals, removed


def _take_text_takes(norm: list[str], words: list[Word], found: list[int | None], marks: set[Any],  # noqa: PLR0913 - one step of take finding; the words, the marks and each proposal list are separate
                     voice: _Voice, marked: list[bool], proposals: list[tuple[int, int, str]],
                     removed: list[bool]) -> None:
    """With a text: propose the retakes, then the asides."""
    for b, i in _retakes(norm, found, marks):
        seconds = float(words[i - 1]["end"]) - float(words[b]["start"])
        if seconds <= _MAX_RETAKE_SECONDS and i - b <= _MAX_RETAKE_WORDS and not any(marked[b:i]):
            _take(proposals, removed, b, i, "retake")
    for b, i in _asides(found, marks):
        if not any(removed[b:i]) and voice.voiced_seconds(float(words[b]["start"]),
                                                          float(words[i - 1]["end"])) >= _MIN_ASIDE_VOICE:
            _take(proposals, removed, b, i, "aside")


def _loose_filler(token: str, k: int, removed: list[bool], found: list[int | None] | None, text: list[str]) -> bool:
    """Whether word k is a filler not already cut and not a word of the text."""
    return token in _FILLERS and not removed[k] and (found is None or found[k] is None) and token not in text


def _add_edge_cuts(cuts: list[Any], words: list[Word], kept: list[int], voice: _Voice,
                   duration: float, pauses: bool) -> None:
    """Add the silence before the first kept word, after the last, and long pauses."""
    taken = [(c.start, c.end) for c in cuts]
    first, last = words[kept[0]], words[kept[-1]]
    # Any voice before the first word kept (a word the recogniser missed)
    # stays; only the silence before it goes.
    onset = voice.onset(float(first["start"]), 0.0, float(first["end"]))
    heard = voice.first_voice(0.0, onset, taken)
    begin = min(onset, heard if heard is not None else onset) - _START_KEEP
    if begin > _MIN_CUT:
        cuts.append(TakeCut(0.0, begin, "start"))
    offset = voice.offset(float(last["end"]), duration)
    heard = voice.last_voice(offset, duration, taken)
    finish = max(offset, heard if heard is not None else offset) + _END_KEEP
    if duration - finish > _MIN_CUT:
        cuts.append(TakeCut(finish, duration, "end"))
    if pauses:
        cuts.extend(_long_pauses(words, kept, voice, cuts))


def _word_cut(words: list[Word], b: int, i: int, kind: str, voice: _Voice, duration: float) -> TakeCut:
    """Cut words [b, i): from just before the first begins to just before
    word i begins, both edges in silence where the voice allows."""
    floor_b = float(words[b - 1]["end"]) if b > 0 else 0.0
    start = voice.onset(float(words[b]["start"]), floor_b, float(words[b]["end"])) - _LEAD
    start = max(start, voice.offset(float(words[b - 1]["end"]), float(words[b]["start"])) if b > 0 else 0.0)
    if i < len(words):
        floor_i = float(words[i - 1]["end"])
        end = voice.onset(float(words[i]["start"]), floor_i, float(words[i]["end"])) - _LEAD
        end = max(end, start)
    else:
        end = voice.offset(float(words[i - 1]["end"]), duration)
    again = _plain(words, i, min(len(words), i + 6)) if kind == "retake" else ""
    return TakeCut(start, end, kind, _plain(words, b, i), again)


def _long_pauses(words: list[Word], kept: list[int], voice: _Voice, cuts: list[TakeCut]) -> list[TakeCut]:
    """Shorten each silence between kept words that is longer than it should
    be, taking its middle out. Only silence is taken: a pause with a cut in it
    is left, and so is any voice inside a pause."""
    out = []
    for a, b in pairwise(kept):
        lo = float(words[a]["end"])
        hi = float(words[b]["start"])
        if hi - lo <= _PAUSE_LONGER_THAN or any(c.start < hi and c.end > lo for c in cuts):
            continue
        for s, e in voice.silences(lo, hi):
            if e - s <= _PAUSE_LONGER_THAN:
                continue
            middle, half = (s + e) / 2, (e - s - _PAUSE_KEEP) / 2
            out.append(TakeCut(middle - half, middle + half, "pause"))
    return out


def merge_found_cuts(current: Any, previous: dict[str, Any] | None, found: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """The project's cuts after finding the takes again.

    `current` are the cuts as they are (settings.cuts), `previous` what was
    found last time (project.takes), `found` what was found now. What was
    found before and is still cut is replaced by what is found now; cuts made
    by hand stay; a found cut the owner restored is remembered and never cut
    again. Returns (cuts for settings, the found cuts applied, restored spans).
    """
    current = normalize_cuts(current)
    before = normalize_cuts((previous or {}).get("cuts"))
    restored = _restored_spans(previous, before, current)
    applied = [cut for cut in found if not _overlaps_any(cut, restored)]
    kept = remove_spans(current, [span for span in before if _within(span, current)])
    cuts = normalize_cuts(kept + [(cut["start"], cut["end"]) for cut in applied])
    return _span_dicts(cuts), applied, _span_dicts(restored)


def _restored_spans(previous: dict[str, Any] | None, before: list[tuple[float, float]],
                    current: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Found cuts the owner restored: those remembered, and those no longer cut."""
    return normalize_cuts(list(normalize_cuts((previous or {}).get("restored")))
                          + [span for span in before if not _within(span, current)])


def _overlaps_any(cut: dict[str, Any], spans: list[tuple[float, float]]) -> bool:
    """Whether a found cut overlaps any of the spans."""
    return any(cut["start"] < end and cut["end"] > start for start, end in spans)


def _span_dicts(spans: Iterable[tuple[float, float]]) -> list[dict[str, Any]]:
    """Spans as {start, end} rounded to 4 places."""
    return [{"start": round(a, 4), "end": round(b, 4)} for a, b in spans]

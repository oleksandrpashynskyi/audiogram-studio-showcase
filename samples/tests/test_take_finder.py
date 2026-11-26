"""Bad takes: finding where the reader read a passage again (code/take_finder.py)."""
from __future__ import annotations

from code import (
    take_finder,
    take_hearing,
    take_words,
)
from code.take_finder import find_takes
from code.take_hearing import hear_again
from code.take_words import match_to_text
from typing import ClassVar

import numpy as np
import pytest

HOP = take_words.HOP_SECONDS


def spoken(text: str, start: float = 1.0, step: float = 0.4, gaps: dict | None = None) -> list[dict]:
    """Words said one after another, `step` apart; `gaps` adds silence before word i."""
    words, t = [], start
    for i, token in enumerate(text.split()):
        t += (gaps or {}).get(i, 0.0)
        words.append({"word": f" {token}", "start": round(t, 3), "end": round(t + step * 0.8, 3)})
        t += step
    return words


def voice_of(words: list[dict], duration: float) -> np.ndarray:
    voiced = np.zeros(int(duration / HOP), dtype=bool)
    for w in words:
        voiced[int(w["start"] / HOP):int(w["end"] / HOP)] = True
    return voiced


def kinds(result: dict) -> list[str]:
    return [cut["kind"] for cut in result["cuts"]]


def cut_text(result: dict, kind: str) -> list[str]:
    return [cut["text"] for cut in result["cuts"] if cut["kind"] == kind]


class TestMatching:
    def test_reading_straight_through_rises_by_one(self):
        text = ["in", "the", "beginning", "was", "the", "word"]
        assert match_to_text(text, text) == [0, 1, 2, 3, 4, 5]

    def test_a_passage_read_again_falls_back(self):
        text = ["in", "the", "beginning", "was", "the", "word"]
        heard = ["in", "the", "beginning", "was", "in", "the", "beginning", "was", "the", "word"]
        assert match_to_text(heard, text) == [0, 1, 2, 3, 0, 1, 2, 3, 4, 5]

    def test_words_not_in_the_text_have_no_place(self):
        text = ["and", "god", "said", "let", "there", "be", "light"]
        heard = ["and", "god", "said", "um", "let", "there", "be", "light"]
        found = match_to_text(heard, text)
        assert found[3] is None and found[4] == 3

    def test_a_refrain_of_the_text_is_read_on_not_again(self):
        text = ["lord", "have", "mercy", "lord", "have", "mercy", "lord", "have", "mercy", "amen"]
        assert match_to_text(text, text) == list(range(10))


    def test_nothing_heard_or_no_text_matches_nothing(self):
        assert match_to_text([], ["in", "the", "beginning"]) == []
        assert match_to_text(["in", "the"], []) == [None, None]

    def test_a_nearly_heard_name_matches_without_rapidfuzz_too(self, monkeypatch):
        text = ["saint", "gregory", "of", "nyssa", "wrote"]
        heard = ["saint", "gregory", "of", "nysa", "wrote"]
        with_rapidfuzz = match_to_text(heard, text)
        monkeypatch.setattr(take_words, "_process", None)
        assert match_to_text(heard, text) == with_rapidfuzz == [0, 1, 2, 3, 4]


class TestRetakes:
    SOURCE = "And the Lord said unto Moses, Go down and speak to the people."

    def test_the_broken_attempt_is_cut_and_the_last_reading_kept(self):
        words = spoken("And the Lord said unto Moses, Go down And the Lord said unto Moses, Go down and speak to the people.",
                       gaps={8: 1.0})
        result = find_takes(words, source_text=self.SOURCE, pauses=False)
        assert cut_text(result, "retake") == ["And the Lord said unto Moses, Go down"]
        cut = next(c for c in result["cuts"] if c["kind"] == "retake")
        # From just before the first attempt to just before the second.
        assert cut["start"] == pytest.approx(words[0]["start"] - take_words._LEAD)
        assert cut["end"] == pytest.approx(words[8]["start"] - take_words._LEAD)
        assert cut["again"].startswith("And the Lord said")

    def test_three_attempts_leave_only_the_last(self):
        words = spoken("And the Lord And the Lord said And the Lord said unto Moses, Go down and speak to the people.")
        result = find_takes(words, source_text=self.SOURCE, pauses=False)
        kept = [w["word"].strip() for w in words
                if not any(c["start"] <= (w["start"] + w["end"]) / 2 < c["end"] for c in result["cuts"])]
        assert " ".join(kept) == "And the Lord said unto Moses, Go down and speak to the people."

    def test_a_quotation_said_aloud_again_is_kept_once(self):
        source = 'He said: "In the beginning was the Word."'
        words = spoken("He said: Quote, In the begin Quote, In the beginning was the Word. End of quote.")
        result = find_takes(words, source_text=source, pauses=False)
        assert cut_text(result, "retake") == ["Quote, In the begin"]

    def test_talk_between_takes_goes_with_the_broken_attempt(self):
        words = spoken("And the Lord said No that was not good And the Lord said unto Moses, Go down and speak to the people.")
        result = find_takes(words, source_text=self.SOURCE, pauses=False)
        assert cut_text(result, "retake") == ["And the Lord said No that was not good"]

    def test_a_long_jump_back_is_not_trusted(self):
        source = " ".join(f"word{i}" for i in range(400))
        heard = " ".join(f"word{i}" for i in range(200)) + " " + " ".join(f"word{i}" for i in range(400))
        result = find_takes(spoken(heard, step=0.35), source_text=source, pauses=False)
        assert "retake" not in kinds(result)


class TestSmallerStumbles:
    def test_a_word_said_twice_loses_its_first_saying(self):
        result = find_takes(spoken("Blessed is the the man who walks"), source_text="Blessed is the man who walks",
                            pauses=False)
        assert cut_text(result, "repeat") == ["the"]

    def test_a_word_the_text_doubles_is_kept(self):
        result = find_takes(spoken("Holy holy holy Lord of hosts"), source_text="Holy, holy, holy Lord of hosts",
                            pauses=False)
        assert [kind for kind in kinds(result) if kind not in ("start", "end")] == []

    def test_a_word_begun_and_said_again(self):
        result = find_takes(spoken("the Holy Spi Spirit came down"), source_text="the Holy Spirit came down",
                            pauses=False)
        assert cut_text(result, "repeat") == ["Spi"]

    def test_talk_that_is_not_in_the_text(self):
        source = "Blessed is the man who walks not in the counsel of the ungodly"
        words = spoken("Blessed is the man who walks okay that was fine let me go on not in the counsel of the ungodly")
        result = find_takes(words, source_text=source, voiced=voice_of(words, 12), duration=12, pauses=False)
        assert cut_text(result, "aside") == ["okay that was fine let me go on"]

    def test_misheard_words_of_the_text_are_not_talk(self):
        source = "Blessed is the man who walks not in the counsel of the ungodly"
        words = spoken("Blessed is the man who walks knot inn thee council of the ungodly")
        result = find_takes(words, source_text=source, pauses=False)
        assert "aside" not in kinds(result)

    def test_hesitations_are_cut(self):
        result = find_takes(spoken("Blessed is um the man"), source_text="Blessed is the man", pauses=False)
        assert cut_text(result, "filler") == ["um"]


class TestWithoutText:
    def test_four_words_said_again_are_a_retake(self):
        result = find_takes(spoken("and he went up to and he went up to the mountain"), pauses=False)
        assert cut_text(result, "retake") == ["and he went up to"]

    def test_three_words_are_too_often_the_text_itself(self):
        result = find_takes(spoken("the one who fell the one who has power"), pauses=False)
        assert "retake" not in kinds(result)


class TestSilence:
    def test_before_and_after_the_reading_down_to_a_breath(self):
        words = spoken("In the beginning was the Word", start=3.0)
        duration = 10.0
        result = find_takes(words, source_text="In the beginning was the Word",
                            voiced=voice_of(words, duration), duration=duration)
        start = next(c for c in result["cuts"] if c["kind"] == "start")
        end = next(c for c in result["cuts"] if c["kind"] == "end")
        assert start["start"] == 0 and start["end"] == pytest.approx(3.0 - take_words._START_KEEP, abs=0.02)
        assert end["start"] == pytest.approx(words[-1]["end"] + take_words._END_KEEP, abs=0.02)
        assert end["end"] == duration

    def test_a_long_pause_is_shortened_from_its_middle(self):
        words = spoken("In the beginning was the Word", gaps={3: 4.0})
        result = find_takes(words, voiced=voice_of(words, 12), duration=12)
        pause = next(c for c in result["cuts"] if c["kind"] == "pause")
        before, after = words[2]["end"], words[3]["start"]
        left = (after - before) - (pause["end"] - pause["start"])
        assert left == pytest.approx(take_words._PAUSE_KEEP, abs=0.02)
        assert before < pause["start"] < pause["end"] < after

    def test_a_natural_pause_is_left_alone(self):
        words = spoken("In the beginning was the Word", gaps={3: 1.0})
        result = find_takes(words, voiced=voice_of(words, 12), duration=12)
        assert "pause" not in kinds(result)

    def test_voice_inside_a_pause_is_never_cut(self):
        words = spoken("In the beginning was the Word", gaps={3: 6.0})
        voiced = voice_of(words, 14)
        middle = (words[2]["end"] + words[3]["start"]) / 2
        voiced[int((middle - 0.3) / HOP):int((middle + 0.3) / HOP)] = True   # a word nobody heard
        result = find_takes(words, voiced=voiced, duration=14)
        for cut in result["cuts"]:
            if cut["kind"] == "pause":
                assert not voiced[int(cut["start"] / HOP):int(cut["end"] / HOP)].any()

    def test_a_cut_edge_waits_for_the_voice(self):
        # The recogniser starts the restart early, in the silence; the cut
        # ends where the voice of it begins, less the short lead.
        words = spoken("the Lord said the Lord said unto Moses", gaps={3: 1.0})
        voiced = voice_of(words, 10)
        early = dict(words[3], start=words[3]["start"] - 0.2)
        words[3] = early
        result = find_takes(words, source_text="the Lord said unto Moses", voiced=voiced, duration=10, pauses=False)
        cut = next(c for c in result["cuts"] if c["kind"] == "retake")
        assert cut["end"] == pytest.approx(early["start"] + 0.2 - take_words._LEAD, abs=0.011)


class TestHearingAgain:
    def test_a_stretched_word_is_heard_again_and_the_repeat_found(self):
        # "as a reed is ... as a reed is shaken", heard as one stretched "shaken".
        words = spoken("as a reed is shaken even by a little wind")
        shaken = words[4]
        silence_until = shaken["start"] + 0.8
        words[4] = dict(shaken, end=silence_until + 1.0)
        for w in words[5:]:
            w["start"] += 1.6
            w["end"] += 1.6
        voiced = voice_of(words[:4] + words[5:], 12)
        voiced[int(silence_until / HOP):int((silence_until + 1.0) / HOP)] = True

        def hear(samples):
            # The clip begins _HEAR_LEAD before the voice.
            lead = take_hearing._HEAR_LEAD
            return [{"word": f" {t}", "start": lead + i * 0.2, "end": lead + i * 0.2 + 0.15, "probability": 0.9}
                    for i, t in enumerate(["as", "a", "reed", "is", "shaken"])]

        heard, changed = hear_again(words, np.zeros(16000 * 12, dtype=np.float32), voiced, hear)
        assert changed == 1
        assert " ".join(w["word"].strip() for w in heard).startswith("as a reed is as a reed is shaken even")
        result = find_takes(heard, source_text="as a reed is shaken even by a little wind", voiced=voiced,
                            duration=12, pauses=False)
        assert cut_text(result, "retake") == ["as a reed is"]

    def test_what_a_recogniser_invents_over_a_breath_is_dropped(self):
        words = spoken("as a reed is shaken")
        voiced = voice_of(words, 8)
        voiced[int(5.0 / HOP):int(5.6 / HOP)] = True   # a breath nobody heard

        def hear(samples):
            return [{"word": " Thanks", "start": 0.1, "end": 0.3, "probability": 0.9},
                    {"word": " for", "start": 0.3, "end": 0.4, "probability": 0.9},
                    {"word": " watching.", "start": 0.4, "end": 0.6, "probability": 0.9}]

        heard, changed = hear_again(words, np.zeros(16000 * 8, dtype=np.float32), voiced, hear)
        assert changed == 0 and len(heard) == len(words)


class TestFoundAgain:
    FOUND: ClassVar[list] = [{"start": 1.0, "end": 3.0, "kind": "retake", "text": "a", "again": "b"},
             {"start": 10.0, "end": 12.0, "kind": "pause", "text": "", "again": ""}]

    def test_the_first_time_everything_found_is_cut(self):
        cuts, applied, restored = take_finder.merge_found_cuts([], None, self.FOUND)
        assert cuts == [{"start": 1.0, "end": 3.0}, {"start": 10.0, "end": 12.0}]
        assert applied == self.FOUND and restored == []

    def test_what_the_owner_restored_is_not_cut_again(self):
        previous = {"cuts": self.FOUND, "restored": []}
        cuts, applied, restored = take_finder.merge_found_cuts([{"start": 10.0, "end": 12.0}], previous, self.FOUND)
        assert restored == [{"start": 1.0, "end": 3.0}]
        assert [c["kind"] for c in applied] == ["pause"]
        assert cuts == [{"start": 10.0, "end": 12.0}]

    def test_cuts_made_by_hand_stay_and_old_findings_are_replaced(self):
        previous = {"cuts": self.FOUND, "restored": []}
        now = [{"start": 5.0, "end": 6.0, "kind": "repeat", "text": "the", "again": ""}]
        current = [{"start": 1.0, "end": 3.0}, {"start": 10.0, "end": 12.0}, {"start": 20.0, "end": 21.0}]
        cuts, applied, _ = take_finder.merge_found_cuts(current, previous, now)
        assert cuts == [{"start": 5.0, "end": 6.0}, {"start": 20.0, "end": 21.0}]
        assert applied == now


def test_remove_spans_gives_part_of_a_cut_back():
    from code.edits import remove_spans
    assert remove_spans([(0, 10)], [(2, 3), (5, 6)]) == [(0, 2), (3, 5), (6, 10)]
    assert remove_spans([(0, 1), (4, 5)], [(0, 5)]) == []


class TestSaidAgain:
    SOURCE = "And the Lord said unto Moses, Go down and speak to the people."

    def test_a_marked_stumble_is_cut_with_the_word(self):
        words = spoken("And the Lord said unto Mo again And the Lord said unto Moses, Go down and speak to the people.",
                       gaps={6: 0.5, 7: 0.5})
        result = find_takes(words, source_text=self.SOURCE, pauses=False)
        assert cut_text(result, "marked") == ["And the Lord said unto Mo again"]
        assert "retake" not in kinds(result)

    def test_an_attempt_never_written_down_goes_with_the_mark(self):
        # "...unto Moses. Go dow- [not heard] Again. Go down..."
        words = spoken("And the Lord said unto Moses, again Go down and speak to the people.", gaps={6: 1.6, 7: 0.5})
        voiced = voice_of(words, 12)
        stumble = words[5]["end"] + 0.5
        voiced[int(stumble / HOP):int((stumble + 0.6) / HOP)] = True
        result = find_takes(words, source_text=self.SOURCE, voiced=voiced, duration=12, pauses=False)
        cut = next(c for c in result["cuts"] if c["kind"] == "marked")
        assert cut["text"] == "again"
        assert cut["start"] <= stumble - take_words._LEAD + 0.011            # the unheard stumble goes too
        assert cut["start"] >= words[5]["end"]                               # "Moses," stays
        assert cut["end"] == pytest.approx(words[7]["start"] - take_words._LEAD, abs=0.011)

    def test_again_in_the_text_is_a_word_of_the_reading(self):
        source = "And again, bow your forehead to the ground."
        result = find_takes(spoken("And again, bow your forehead to the ground."), source_text=source, pauses=False)
        assert [k for k in kinds(result) if k not in ("start", "end")] == []

    def test_without_a_text_a_mark_needs_a_pause_and_the_words_said_again(self):
        marked = spoken("the Holy Spi again the Holy Spirit came down", gaps={3: 0.5, 4: 0.5})
        assert cut_text(find_takes(marked, pauses=False), "marked") == ["the Holy Spi again"]
        reading = spoken("he shall come again with glory to judge")
        assert "marked" not in kinds(find_takes(reading, pauses=False))
        a_sentence = spoken("the Lord. Again, he said to them", gaps={2: 0.6, 3: 0.3})
        assert "marked" not in kinds(find_takes(a_sentence, pauses=False))


class TestListeningForAgain:
    def _setup(self):
        # "the Holy Spi [pause] Again [pause] the Holy Spirit": the short "Again"
        # was not written down at all, too short to be heard again as loose voice.
        words = spoken("the Holy Spi the Holy Spirit came down", gaps={3: 1.4})
        voiced = voice_of(words, 10)
        mark = (words[2]["end"] + 0.45, words[2]["end"] + 0.8)
        voiced[int(mark[0] / HOP):int(mark[1] / HOP)] = True
        return words, voiced, mark

    def test_again_said_apart_is_heard_on_its_own(self):
        words, voiced, _mark = self._setup()

        def hear(samples):
            # Only the short clip of the mark is "Again"; it may come with a breath.
            if len(samples) < 16000 * 1.0:
                return [{"word": " it's", "start": 0.0, "end": 0.05, "probability": 0.6},
                        {"word": " Again.", "start": 0.08, "end": 0.5, "probability": 0.9}]
            return []

        heard, _changed = hear_again(words, np.zeros(16000 * 10, dtype=np.float32), voiced, hear)
        said = [w["word"].strip() for w in heard]
        assert "Again." in said and "it's" not in said
        result = find_takes(heard, voiced=voiced, duration=10, pauses=False)
        assert cut_text(result, "marked") == ["the Holy Spi Again."]

    def test_nothing_but_the_mark_is_taken_from_those_clips(self):
        words, voiced, _ = self._setup()
        heard, _changed = hear_again(words, np.zeros(16000 * 10, dtype=np.float32), voiced,
                                    lambda samples: [{"word": " And", "start": 0.0, "end": 0.2, "probability": 0.9},
                                                     {"word": " again,", "start": 0.2, "end": 0.5, "probability": 0.9},
                                                     {"word": " bow", "start": 0.5, "end": 0.6, "probability": 0.9}])
        assert all(w["word"].strip() != "again," for w in heard)


def test_a_retake_is_found_the_same_without_voice_activity_and_with_pauses_on():
    source = TestRetakes.SOURCE
    words = spoken("And the Lord said unto Moses, Go down And the Lord said unto Moses, Go down and speak to the people.",
                   gaps={8: 1.0})
    without = find_takes(words, source_text=source, pauses=True)
    assert cut_text(without, "retake") == ["And the Lord said unto Moses, Go down"]
    voiced = voice_of(words, words[-1]["end"] + 1.0)
    with_voice = find_takes(words, source_text=source, voiced=voiced, pauses=True)
    assert cut_text(with_voice, "retake") == ["And the Lord said unto Moses, Go down"]


def test_without_voice_activity_a_long_silence_between_words_is_shortened():
    words = spoken("Glory to God for all things", gaps={3: 3.0})
    words.insert(2, {"word": " lost", "start": "?", "end": None})  # no usable time: ignored
    result = find_takes(words, pauses=True)
    [pause] = [cut for cut in result["cuts"] if cut["kind"] == "pause"]
    gap_start, gap_end = words[3]["end"], words[4]["start"]
    assert gap_start < pause["start"] < pause["end"] < gap_end
    assert (pause["start"] + pause["end"]) / 2 == pytest.approx((gap_start + gap_end) / 2, abs=0.01)


def _stretched_shaken(voice_before_silence: bool):
    """"shaken" heard as one word stretched over a silence and more voice."""
    words = spoken("as a reed is shaken even by a little wind")
    shaken = words[4]
    silence_until = shaken["start"] + 0.8
    words[4] = dict(shaken, end=silence_until + 1.0)
    for w in words[5:]:
        w["start"] += 1.6
        w["end"] += 1.6
    voiced = voice_of(words[:4] + words[5:], 12)
    voiced[int(silence_until / HOP):int((silence_until + 1.0) / HOP)] = True
    if voice_before_silence:
        voiced[int(shaken["start"] / HOP):int((shaken["start"] + 0.3) / HOP)] = True
    return words, voiced, silence_until


def _hearing(text):
    lead = take_hearing._HEAR_LEAD
    calls = []

    def hear(samples):
        calls.append(len(samples))
        return [{"word": f" {t}", "start": lead + i * 0.2, "end": lead + i * 0.2 + 0.15, "probability": 0.9}
                for i, t in enumerate(text.split())]
    return hear, calls


class TestHearingAgainEdges:
    def test_a_word_said_before_the_silence_keeps_its_sound_and_the_rest_follows(self):
        words, voiced, silence_until = _stretched_shaken(voice_before_silence=True)
        hear, _ = _hearing("as a reed is shaken")
        heard, changed = hear_again(words, np.zeros(16000 * 12, dtype=np.float32), voiced, hear)
        assert changed == 1
        said = [w["word"].strip() for w in heard]
        assert said[:9] == ["as", "a", "reed", "is", "shaken", "as", "a", "reed", "is"]
        assert heard[4]["end"] <= silence_until + 0.01

    def test_nothing_heard_after_a_word_said_before_the_silence_changes_nothing(self):
        words, voiced, _ = _stretched_shaken(voice_before_silence=True)
        heard, changed = hear_again(words, np.zeros(16000 * 12, dtype=np.float32), voiced, lambda samples: [])
        assert changed == 0 and [w["word"] for w in heard] == [w["word"] for w in words]

    def test_a_stop_request_hears_nothing_again(self):
        words, voiced, _ = _stretched_shaken(voice_before_silence=False)
        voiced[int(11.0 / HOP):int(11.6 / HOP)] = True  # loose voice too
        hear, calls = _hearing("as a reed is shaken")
        heard, changed = hear_again(words, np.zeros(16000 * 12, dtype=np.float32), voiced, hear,
                                    is_cancelled=lambda: True)
        assert changed == 0 and calls == [] and len(heard) == len(words)

    def test_voice_no_word_covers_is_heard_and_added(self):
        words = spoken("as a reed is shaken")
        voiced = voice_of(words, 8)
        voiced[int(5.0 / HOP):int(5.6 / HOP)] = True
        hear, _ = _hearing("even")
        heard, changed = hear_again(words, np.zeros(16000 * 8, dtype=np.float32), voiced, hear)
        assert changed == 1
        assert [w["word"].strip() for w in heard][-1] == "even" and heard[-1]["heard_again"] is True

    def test_the_same_repeat_is_found_without_rapidfuzz(self, monkeypatch):
        words, voiced, _ = _stretched_shaken(voice_before_silence=False)
        monkeypatch.setattr(take_hearing, "_fuzz", None)
        hear, _ = _hearing("as a reed is shaken")
        _, changed = hear_again(words, np.zeros(16000 * 12, dtype=np.float32), voiced, hear)
        assert changed == 1

"""Streaming contracts of OnlineTranslation.

The translator is scripted (it upper-cases the source, and closes an unfinished
sentence with a period the way NLLB does); the tokenizer is the real NLLB one,
so token boundaries, sentence-end tokens and decoding are the production ones.
"""

from types import SimpleNamespace

import pytest

from nllw import OnlineTranslation, TimedText
from nllw.core import MAX_SOURCE_TOKENS, NllbTokenizer, TranslationModel
from nllw.languages import convert_to_nllb_code

MODEL_NAME = "facebook/nllb-200-distilled-600M"
SENTENCE_END = (".", "!", "?", "。", "！", "？")


class ScriptedTranslator:
    """Stands in for ctranslate2.Translator."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.sources = []

    def translate_batch(self, sources, target_prefix, **_):
        special = set(self.tokenizer.all_special_tokens)
        source = self.tokenizer.convert_tokens_to_string([t for t in sources[0] if t not in special]).strip()
        self.sources.append(source)
        target = self._translate(source)
        prefix = target_prefix[0]
        produced = self.tokenizer.tokenize(target)
        # Forced decoding: the hypothesis continues the committed prefix.
        return [SimpleNamespace(hypotheses=[prefix + produced[len(prefix) - 1:] + ["</s>"]])]

    @staticmethod
    def _translate(source):
        if any("぀" <= ch <= "鿿" for ch in source):
            words = [f"W{ord(ch):X}" for ch in source if ch not in SENTENCE_END]
            target = " ".join(words) + ("." if source.endswith(SENTENCE_END) else "")
        else:
            target = source.upper()
        return target if target.endswith(SENTENCE_END) else target + "."


@pytest.fixture(scope="module")
def tokenizers():
    return {}


def make_session(tokenizers, source, target="en"):
    nllb_source = convert_to_nllb_code(source)
    if nllb_source not in tokenizers:
        tokenizers[nllb_source] = NllbTokenizer.from_pretrained(MODEL_NAME, src_lang=nllb_source)
    tokenizer = tokenizers[nllb_source]
    translator = ScriptedTranslator(tokenizer)
    model = TranslationModel(
        translator=translator,
        device="cpu",
        tokenizer={nllb_source: tokenizer},
        backend_type="ctranslate2",
        model_name=MODEL_NAME,
    )
    return OnlineTranslation(model, [source], [target]), translator


def stream(session, pieces):
    """Feed pieces one by one; return the stable texts and the last unstable buffer."""
    stable, buffer = [], ""
    for index, piece in enumerate(pieces):
        session.insert_tokens([TimedText(text=piece, start=index, end=index + 1)])
        validated, pending = session.process()
        if validated.text:
            stable.append(validated.text)
        buffer = pending.text
    return stable, buffer


def test_language_without_spaces_is_translated(tokenizers):
    session, translator = make_session(tokenizers, "ja")

    stable, buffer = stream(session, ["今日", "は", "いい", "天気", "です", "ね", "。"])

    # Counted in characters, the source reaches the model long before the sentence ends.
    assert translator.sources[0] == "今日はいい"
    assert " ".join(stable) == ScriptedTranslator._translate("今日はいい天気ですね。")
    assert buffer == ""


def test_short_complete_sentence_is_translated(tokenizers):
    session, translator = make_session(tokenizers, "en")

    stable, _ = stream(session, [" Yes.", " I", " agree"])

    assert stable == ["YES."]
    # Two words wait for more context, and are not lost if a pause comes first.
    assert translator.sources == ["Yes."]
    assert session.validate_buffer_and_reset()[0].text == "I AGREE."


def test_punctuation_alone_never_reaches_the_model(tokenizers):
    session, translator = make_session(tokenizers, "ja")

    stable, buffer = stream(session, ["。", "、"])

    assert (stable, buffer) == ([], "")
    assert translator.sources == []
    assert not session.validate_buffer_and_reset()[0].text


def test_words_after_a_sentence_end_survive_a_reset(tokenizers):
    session, _ = make_session(tokenizers, "en")

    stable, buffer = stream(session, [" Hello", " my", " friend.", " Thanks"])
    flushed, _ = session.validate_buffer_and_reset()

    assert stable == ["HELLO MY FRIEND."]
    assert buffer == ""  # one word is below the streaming minimum
    assert flushed.text == "THANKS."
    # Handed over once: a second boundary with no new input repeats nothing.
    assert not session.validate_buffer_and_reset()[0].text


def test_draft_after_a_sentence_end_is_available_immediately(tokenizers):
    session, _ = make_session(tokenizers, "en")

    stable, buffer = stream(session, [" Hello my friend. Thanks a lot for coming"])

    assert stable == ["HELLO MY FRIEND."]
    assert buffer == "THANKS A LOT FOR COMING."
    assert session.validate_buffer_and_reset()[0].text == "THANKS A LOT FOR COMING."


def test_stable_pieces_are_whole_words_and_wait_for_the_source_period(tokenizers):
    session, _ = make_session(tokenizers, "en")
    words = " Unquestionably the coquettishly nestled villa costs 3.5 dollars".split(" ")[1:]

    stable, _ = stream(session, [f" {word}" for word in words])

    # The scripted period after an unfinished source must not be committed.
    assert all("." not in piece.replace("3.5", "") for piece in stable)
    assert " ".join(stable) and "UNQUESTIONABLY THE COQUETTISHLY NESTLED VILLA COSTS 3.5 DOLLARS".startswith(" ".join(stable))

    session.insert_tokens([TimedText(text=" today.")])
    validated, _ = session.process()
    stable.append(validated.text)
    assert " ".join(stable) == "UNQUESTIONABLY THE COQUETTISHLY NESTLED VILLA COSTS 3.5 DOLLARS TODAY."


def test_decimal_point_does_not_end_the_sentence(tokenizers):
    session, translator = make_session(tokenizers, "en")

    stream(session, [" It", " costs", " 3.5", " dollars"])

    assert translator.sources[-1] == "It costs 3.5 dollars"


def test_text_without_any_sentence_end_is_committed_in_bounded_pieces(tokenizers):
    session, translator = make_session(tokenizers, "en")
    words = [f" word{index}" for index in range(260)]

    stable, _ = stream(session, words)
    flushed, _ = session.validate_buffer_and_reset()

    longest = max(len(session.backend.tokenizer(source)["input_ids"]) for source in translator.sources)
    assert longest <= MAX_SOURCE_TOKENS + 8
    text = " ".join(stable + [flushed.text or ""])
    assert [word for word in text.replace(".", "").split()] == [word.strip().upper() for word in words]

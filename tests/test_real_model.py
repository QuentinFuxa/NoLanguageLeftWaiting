"""End-to-end checks with the real NLLB model. Downloads about 2.5 GB.

Run with ``NLLW_RUN_MODEL_TESTS=1 pytest tests/test_real_model.py``;
``NLLW_TEST_BACKEND`` selects ``transformers`` (default) or ``ctranslate2``.
"""

import os

import pytest

from nllw import OnlineTranslation, TimedText, load_model

pytestmark = pytest.mark.skipif(
    os.environ.get("NLLW_RUN_MODEL_TESTS") != "1",
    reason="set NLLW_RUN_MODEL_TESTS=1 to download and run the NLLB model",
)


@pytest.fixture(scope="module")
def model():
    return load_model(["ja", "zh", "en", "es"], nllb_backend=os.environ.get("NLLW_TEST_BACKEND", "transformers"))


def run(model, source, target, pieces):
    session = OnlineTranslation(model, [source], [target])
    stable = []
    for index, piece in enumerate(pieces):
        session.insert_tokens([TimedText(text=piece, start=index, end=index + 1)])
        validated, _ = session.process()
        stable.append(validated.text)
    stable.append(session.validate_buffer_and_reset()[0].text)
    return [text for text in stable if text]


def test_japanese_to_english(model):
    stable = run(model, "ja", "en", ["今日", "は", "いい", "天気", "です", "ね", "。", "東京", "に", "行き", "たい"])

    text = " ".join(stable).lower()
    assert len(stable) >= 2  # the sentence, then the unfinished tail at the reset
    assert "day" in text or "weather" in text
    assert "tokyo" in text


def test_chinese_to_english(model):
    stable = run(model, "zh", "en", ["我", "今天", "很", "高兴", "。", "你", "好", "吗", "？"])

    text = " ".join(stable).lower()
    assert "happy" in text
    assert text.count("?") == 1 and text.endswith("?")


def test_spanish_by_its_bare_code(model):
    stable = run(model, "es", "en", [" Buenos", " días", " a", " todos.", " Gracias"])

    text = " ".join(stable).lower()
    assert "good morning" in text
    assert "thank" in text


def test_spaced_language_output_has_no_split_words(model):
    words = "He would stop occasionally in front of a villa nestled charmingly in the greenery, it costs 3.5 dollars.".split()

    stable = run(model, "en", "fr", [f" {word}" for word in words])

    text = " ".join(stable)
    assert " ," not in text and " ." not in text
    assert "3,5" in text or "3.5" in text

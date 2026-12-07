from nllw.languages import (
    convert_to_nllb_code,
    get_language_info,
    get_language_name_by_language_code,
    get_nllb_code,
    normalize_language_identifier,
)


def test_chinese_aliases_resolve_to_nllb_codes():
    assert normalize_language_identifier("zh") == "zh-CN"
    assert normalize_language_identifier("zh_Hans") == "zh-CN"
    assert normalize_language_identifier("zh-Hant") == "zh-TW"

    assert convert_to_nllb_code("zh") == "zho_Hans"
    assert convert_to_nllb_code("zh-Hans") == "zho_Hans"
    assert convert_to_nllb_code("zh-Hant") == "zho_Hant"

    assert get_nllb_code("zh") == "zho_Hans"
    assert get_language_name_by_language_code("zh") == "Chinese (Simplified)"
    assert get_language_info("zh")["language_code"] == "zh-CN"


def test_existing_language_identifiers_still_resolve():
    assert normalize_language_identifier("eng_Latn") == "eng_Latn"
    assert convert_to_nllb_code("eng_Latn") == "eng_Latn"
    assert convert_to_nllb_code("en") == "eng_Latn"
    assert convert_to_nllb_code("auto") == "auto"
    assert convert_to_nllb_code(None) is None


def test_bare_codes_of_languages_listed_with_a_region_resolve():
    # Speech models report "es", not "es-ES".
    assert convert_to_nllb_code("es") == "spa_Latn"
    assert convert_to_nllb_code("pt") == "por_Latn"
    assert convert_to_nllb_code("sv") == "swe_Latn"
    assert convert_to_nllb_code("ml") == "mal_Mlym"


def test_regional_variants_fall_back_to_their_language():
    assert convert_to_nllb_code("pt-BR") == "por_Latn"
    assert convert_to_nllb_code("en-US") == "eng_Latn"
    assert convert_to_nllb_code("en_GB") == "eng_Latn"
    assert convert_to_nllb_code("fa-AF") == "prs_Arab"  # listed on its own: kept


def test_speech_model_codes_resolve():
    assert convert_to_nllb_code("no") == "nob_Latn"
    assert convert_to_nllb_code("iw") == "heb_Hebr"
    assert convert_to_nllb_code("jw") == "jav_Latn"
    assert convert_to_nllb_code("sq") == "als_Latn"


def test_unknown_language_is_still_rejected():
    assert convert_to_nllb_code("xx") is None
    assert convert_to_nllb_code("xx-YY") is None

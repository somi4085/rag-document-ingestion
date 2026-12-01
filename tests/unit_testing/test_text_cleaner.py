from src.cleaning.text_cleaner import normalize_whitespace


def test_normalize_multiple_spaces():
    text = "Artificial   Intelligence   is powerful."
    result = normalize_whitespace(text)

    assert result == "Artificial Intelligence is powerful."


def test_normalize_tabs():
    text = "Python\t\tis\tpowerful"
    result = normalize_whitespace(text)

    assert result == "Python is powerful"


def test_normalize_multiple_blank_lines():
    text = "First paragraph.\n\n\n\nSecond paragraph."
    result = normalize_whitespace(text)

    assert result == "First paragraph.\n\nSecond paragraph."


def test_remove_leading_trailing_whitespace():
    text = "   Hello World.   "
    result = normalize_whitespace(text)

    assert result == "Hello World."


def test_empty_string():
    assert normalize_whitespace("") == ""


def test_preserve_paragraphs():
    text = "First paragraph.\n\nSecond paragraph."

    result = normalize_whitespace(text)

    assert result == text


def test_normalize_windows_line_endings():
    text = "First line.\r\n\r\nSecond line."

    result = normalize_whitespace(text)

    assert result == "First line.\n\nSecond line."


from src.cleaning.text_cleaner import normalize_unicode


def test_normalize_unicode_equivalent_characters():
    text1 = "\u00e9"
    text2 = "e\u0301"

    result1 = normalize_unicode(text1)
    result2 = normalize_unicode(text2)

    assert result1 == result2


def test_normalize_unicode_english_text():
    text = "Artificial Intelligence"

    assert normalize_unicode(text) == text


def test_normalize_unicode_empty_string():
    assert normalize_unicode("") == ""


def test_normalize_unicode_preserves_symbols():
    text = "AI → ML ± 5 €"

    assert normalize_unicode(text) == text


def test_normalize_unicode_indian_language():
    text = "नमस्ते"

    assert normalize_unicode(text) == text



from src.cleaning.text_cleaner import remove_control_characters


def test_remove_null_byte():
    text = "Hello\x00World"

    result = remove_control_characters(text)

    assert result == "HelloWorld"


def test_remove_multiple_control_characters():
    text = "Hello\x01\x02\x03World"

    result = remove_control_characters(text)

    assert result == "HelloWorld"


def test_preserve_newlines():
    text = "First line\nSecond line"

    result = remove_control_characters(text)

    assert result == text


def test_preserve_tabs():
    text = "Python\tProgramming"

    result = remove_control_characters(text)

    assert result == text


def test_preserve_carriage_returns():
    text = "First line\r\nSecond line"

    result = remove_control_characters(text)

    assert result == text


def test_empty_string():
    assert remove_control_characters("") == ""


def test_preserve_unicode():
    text = "नमस्ते café 日本語"

    result = remove_control_characters(text)

    assert result == text


from src.cleaning.text_cleaner import is_empty_content


def test_empty_string():
    assert is_empty_content("") is True


def test_whitespace_only():
    assert is_empty_content("     ") is True


def test_newline_only():
    assert is_empty_content("\n\n\n") is True


def test_tabs_only():
    assert is_empty_content("\t\t") is True


def test_normal_text():
    assert is_empty_content("Hello World") is False


def test_unicode_text():
    assert is_empty_content("नमस्ते") is False


def test_symbols():
    assert is_empty_content("AI → ML ± 5") is False


def test_text_with_whitespace():
    assert is_empty_content("   Hello World   ") is False


import pytest

from benchmarking.test_text_cleaner_benchmark import calculate_throughput


def test_calculate_throughput():
    result = calculate_throughput(10000, 3000)

    assert result == pytest.approx(3333333.33, rel=1e-5)


def test_calculate_throughput_zero_latency():
    with pytest.raises(ValueError):
        calculate_throughput(10000, 0)


def test_calculate_throughput_negative_latency():
    with pytest.raises(ValueError):
        calculate_throughput(10000, -100)


def test_calculate_throughput_negative_text_length():
    with pytest.raises(ValueError):
        calculate_throughput(-100, 1000)


def test_calculate_throughput_zero_text_length():
    result = calculate_throughput(0, 1000)

    assert result == 0
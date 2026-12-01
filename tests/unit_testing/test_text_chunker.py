from src.chunking.text_chunker import fixed_size_chunking, fixed_size_generator_chunk, token_based_chunking, TOKENIZER
import pytest

from src.chunking.text_chunker import fixed_size_chunking


def test_fixed_size_chunking():
    text = " ".join(f"word{i}" for i in range(250))

    result = fixed_size_chunking(text, chunk_size=100, overlap=20)

    assert len(result) == 3
    assert len(result[0]["text"].split()) == 100
    assert len(result[1]["text"].split()) == 100
    assert len(result[2]["text"].split()) == 90


def test_chunk_ids_are_sequential():
    text = " ".join(f"word{i}" for i in range(250))

    result = fixed_size_chunking(text, 100, 20)

    assert [chunk["chunk_id"] for chunk in result] == [0, 1, 2]


def test_chunk_word_positions():
    text = " ".join(f"word{i}" for i in range(250))

    result = fixed_size_chunking(text, 100, 20)

    assert result[0]["start_word"] == 0
    assert result[0]["end_word"] == 100
    assert result[1]["start_word"] == 80
    assert result[1]["end_word"] == 180
    assert result[2]["start_word"] == 160
    assert result[2]["end_word"] == 250


def test_chunk_overlap_is_preserved():
    text = " ".join(f"word{i}" for i in range(250))

    result = fixed_size_chunking(text, 100, 20)

    first_chunk_words = result[0]["text"].split()
    second_chunk_words = result[1]["text"].split()

    assert first_chunk_words[-20:] == second_chunk_words[:20]


def test_empty_text():
    result = fixed_size_chunking("", 100, 20)

    assert result == []


def test_whitespace_only_text():
    result = fixed_size_chunking("   \n\t  ", 100, 20)

    assert result == []


def test_text_smaller_than_chunk_size():
    text = " ".join(f"word{i}" for i in range(50))

    result = fixed_size_chunking(text, 100, 20)

    assert len(result) == 1
    assert len(result[0]["text"].split()) == 50


def test_exact_chunk_size():
    text = " ".join(f"word{i}" for i in range(100))

    result = fixed_size_chunking(text, 100, 20)

    assert len(result) == 1
    assert len(result[0]["text"].split()) == 100


def test_zero_chunk_size():
    with pytest.raises(ValueError):
        fixed_size_chunking("hello world", 0, 0)


def test_negative_chunk_size():
    with pytest.raises(ValueError):
        fixed_size_chunking("hello world", -10, 0)


def test_negative_overlap():
    with pytest.raises(ValueError):
        fixed_size_chunking("hello world", 100, -1)


def test_overlap_equal_to_chunk_size():
    with pytest.raises(ValueError):
        fixed_size_chunking("hello world", 100, 100)


def test_overlap_greater_than_chunk_size():
    with pytest.raises(ValueError):
        fixed_size_chunking("hello world", 100, 120)


def test_non_string_input():
    with pytest.raises(TypeError):
        fixed_size_chunking(12345, 100, 20)

def test_generator_chunking_output():
    text = " ".join(f"word{i}" for i in range(250))

    result = list(
        fixed_size_generator_chunk(text, 100, 20)
    )

    assert len(result) == 3
    assert len(result[0]["text"].split()) == 100
    assert len(result[1]["text"].split()) == 100
    assert len(result[2]["text"].split()) == 90


def test_generator_output_matches_normal_chunking():
    text = " ".join(f"word{i}" for i in range(250))

    normal_result = fixed_size_chunking(text, 100, 20)

    generator_result = list(
        fixed_size_generator_chunk(text, 100, 20)
    )

    assert generator_result == normal_result


def test_generator_preserves_overlap():
    text = " ".join(f"word{i}" for i in range(250))

    result = list(
        fixed_size_generator_chunk(text, 100, 20)
    )

    first_chunk = result[0]["text"].split()
    second_chunk = result[1]["text"].split()

    assert first_chunk[-20:] == second_chunk[:20]


def test_generator_empty_input():
    result = list(
        fixed_size_generator_chunk("", 100, 20)
    )

    assert result == []


def test_generator_invalid_chunk_size():
    with pytest.raises(ValueError):
        list(fixed_size_generator_chunk("Hello world", 0, 0))


def test_generator_invalid_overlap():
    with pytest.raises(ValueError):
        list(fixed_size_generator_chunk("Hello world", 100, 100))


def test_generator_rejects_non_string_input():
    with pytest.raises(TypeError):
        list(fixed_size_generator_chunk(12345, 100, 20))


def test_generator_is_lazy():
    text = " ".join(f"word{i}" for i in range(250))

    generator = fixed_size_generator_chunk(text, 100, 20)

    # Function call alone should not produce a chunk.
    assert iter(generator) is generator

    # First chunk is produced only when next() is called.
    first_chunk = next(generator)

    assert first_chunk["chunk_id"] == 0
    assert first_chunk["start_word"] == 0
    assert first_chunk["end_word"] == 100


def test_generator_exact_chunk_size():
    text = " ".join(f"word{i}" for i in range(100))

    result = list(
        fixed_size_generator_chunk(text, 100, 20)
    )

    assert len(result) == 1
    assert len(result[0]["text"].split()) == 100


def test_generator_sequential_chunk_ids():
    text = " ".join(f"word{i}" for i in range(250))

    result = list(
        fixed_size_generator_chunk(text, 100, 20)
    )

    assert [chunk["chunk_id"] for chunk in result] == [0, 1, 2]



def test_token_based_chunking():
    text = " ".join(f"word{i}" for i in range(250))

    result = token_based_chunking(text, chunk_size=100, overlap=20)

    assert len(result) > 0
    assert all(len(TOKENIZER.encode(chunk["text"], add_special_tokens=False)) <= 100
               for chunk in result)


def test_token_chunk_ids_are_sequential():
    text = "Machine learning is an interesting field."

    result = token_based_chunking(text, 10, 2)

    assert [chunk["chunk_id"] for chunk in result] == list(range(len(result)))


def test_token_chunk_positions():
    text = " ".join(f"word{i}" for i in range(250))

    result = token_based_chunking(text, 100, 20)

    for chunk in result:
        assert chunk["start_token"] < chunk["end_token"]
        assert chunk["end_token"] - chunk["start_token"] <= 100


def test_token_chunk_overlap_is_preserved():
    text = " ".join(f"word{i}" for i in range(250))

    result = token_based_chunking(text, 100, 20)

    for previous, current in zip(result, result[1:]):
        assert previous["end_token"] - current["start_token"] == 20


def test_token_chunk_empty_input():
    assert token_based_chunking("", 100, 20) == []


def test_token_chunk_whitespace_input():
    assert token_based_chunking("   \n\t  ", 100, 20) == []


def test_token_chunk_small_text():
    text = "Hello world"

    result = token_based_chunking(text, 100, 20)

    assert len(result) == 1
    assert result[0]["text"] == text


def test_token_chunk_zero_size():
    with pytest.raises(ValueError):
        token_based_chunking("Hello world", 0, 0)


def test_token_chunk_invalid_overlap():
    with pytest.raises(ValueError):
        token_based_chunking("Hello world", 100, 100)


def test_token_chunk_non_string_input():
    with pytest.raises(TypeError):
        token_based_chunking(12345, 100, 20)

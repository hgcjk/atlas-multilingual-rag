from pathlib import Path

import pytest
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers

from app.ingestion.chunking import PageText, chunk_pages, split_sentences
from app.ingestion.language import detect_document_languages, detect_language
from app.ingestion.lexical import lexical_query_vector, lexical_vector
from app.ingestion.tokenizer import count_tokens, load_tokenizer

FRENCH_TEXT = (
    "Le renard brun rapide saute par-dessus le chien paresseux dans la forêt ensoleillée. "
    "Les étudiants préparent leurs examens de linguistique appliquée avec beaucoup de sérieux."
)
CHINESE_TEXT = "这是一个用于测试语言识别功能的中文长句子，它包含足够多的汉字来确保检测结果准确。"
ENGLISH_TEXT = (
    "The quick brown fox jumps over the lazy dog while the sun sets slowly behind "
    "the distant mountains."
)


def _build_tokenizer(texts: list[str]) -> Tokenizer:
    """Build a tiny in-memory WordLevel tokenizer covering the given texts."""
    splitter = Tokenizer(models.WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]"))
    splitter.pre_tokenizer = pre_tokenizers.Whitespace()
    vocab: dict[str, int] = {"[UNK]": 0}
    for text in texts:
        for token, _ in splitter.pre_tokenizer.pre_tokenize_str(text):
            if token not in vocab:
                vocab[token] = len(vocab)
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens([AddedToken("<s>", special=True)])
    return tokenizer


# Tokenizer


def test_load_tokenizer_missing_file_mentions_full_path():
    missing = Path(__file__).resolve().parent / "missing-bge-m3-tokenizer.json"
    with pytest.raises(FileNotFoundError) as exc_info:
        load_tokenizer(str(missing))
    assert str(missing) in str(exc_info.value)


def test_count_tokens_excludes_special_tokens():
    tokenizer = _build_tokenizer(["<s> one two three."])
    assert count_tokens(tokenizer, "one two three.") == 4
    assert count_tokens(tokenizer, "") == 0


# Language detection


def test_detect_language_known_languages():
    assert detect_language(FRENCH_TEXT) == "fr"
    assert detect_language(CHINESE_TEXT) == "zh"
    assert detect_language(ENGLISH_TEXT) == "en"


def test_detect_language_fallbacks():
    assert detect_language("bonjour") == "und"
    assert detect_language("bonjour", fallback="xx") == "xx"
    assert detect_language(FRENCH_TEXT, min_chars=10000) == "und"
    assert detect_language(FRENCH_TEXT, min_confidence=1.1) == "und"


def test_detect_document_languages_order_and_threshold():
    texts = [FRENCH_TEXT, ENGLISH_TEXT, CHINESE_TEXT]
    assert detect_document_languages(texts) == ["fr", "en", "zh"]
    assert detect_document_languages(texts, min_share=0.2) == ["fr", "en"]
    assert detect_document_languages(texts, min_share=0.4) == ["fr"]


def test_detect_document_languages_ignores_undetectable_text():
    assert detect_document_languages(["hi", "ok"]) == []
    assert detect_document_languages(["short", FRENCH_TEXT]) == ["fr"]


# Sentence splitting


def test_split_sentences_mixed_languages():
    text = "Hello world. 今天天气很好。Do you like it? 是的！"
    assert split_sentences(text) == ["Hello world.", "今天天气很好。", "Do you like it?", "是的！"]


def test_split_sentences_blank_lines():
    text = "First paragraph line one\nstill the same sentence\n\nSecond paragraph."
    assert split_sentences(text) == [
        "First paragraph line one\nstill the same sentence",
        "Second paragraph.",
    ]
    assert split_sentences("Para one.\n   \nPara two.") == ["Para one.", "Para two."]


def test_split_sentences_keeps_decimals():
    text = "Pi is 3.14 and e is 2.718. Version 1.2.3 is out!"
    assert split_sentences(text) == ["Pi is 3.14 and e is 2.718.", "Version 1.2.3 is out!"]


def test_split_sentences_drops_empty():
    assert split_sentences("") == []
    assert split_sentences("   \n\t  ") == []


# Chunking


def test_chunk_pages_cross_page_and_page_number():
    pages = [PageText(1, "one two."), PageText(2, "three four. five six.")]
    tokenizer = _build_tokenizer([page.text for page in pages])
    chunks = chunk_pages(pages, tokenizer, max_tokens=6, overlap_tokens=0)

    assert [chunk.chunk_index for chunk in chunks] == [0, 1]
    assert [chunk.page_number for chunk in chunks] == [1, 2]
    assert chunks[0].content == "one two. three four."
    assert chunks[0].token_count == 6
    assert chunks[1].content == "five six."
    assert chunks[1].token_count == 3
    assert all(chunk.token_count <= 6 for chunk in chunks)


def test_chunk_pages_overlap_carries_previous_page_sentence():
    pages = [PageText(1, "a1 a2. b1 b2. c1 c2."), PageText(2, "d1 d2. e1 e2.")]
    tokenizer = _build_tokenizer([page.text for page in pages])
    chunks = chunk_pages(pages, tokenizer, max_tokens=6, overlap_tokens=3)

    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2, 3]
    assert [chunk.page_number for chunk in chunks] == [1, 1, 1, 2]
    assert [chunk.content for chunk in chunks] == [
        "a1 a2. b1 b2.",
        "b1 b2. c1 c2.",
        "c1 c2. d1 d2.",
        "d1 d2. e1 e2.",
    ]
    assert all(chunk.token_count <= 6 for chunk in chunks)


def test_chunk_pages_overlap_omitted_when_sentence_exceeds_overlap_tokens():
    pages = [PageText(1, "a1 a2."), PageText(2, "b1 b2.")]
    tokenizer = _build_tokenizer([page.text for page in pages])
    chunks = chunk_pages(pages, tokenizer, max_tokens=3, overlap_tokens=2)

    assert [chunk.content for chunk in chunks] == ["a1 a2.", "b1 b2."]
    assert [chunk.page_number for chunk in chunks] == [1, 2]


def test_chunk_pages_hard_splits_long_sentence():
    text = "short one. long alpha beta gamma delta epsilon zeta eta theta. tail end."
    pages = [PageText(1, text)]
    tokenizer = _build_tokenizer([text])
    chunks = chunk_pages(pages, tokenizer, max_tokens=4, overlap_tokens=2)

    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2, 3, 4]
    assert all(chunk.page_number == 1 for chunk in chunks)
    assert [chunk.content for chunk in chunks] == [
        "short one.",
        "long alpha beta gamma",
        "delta epsilon zeta eta",
        "theta.",
        "tail end.",
    ]
    assert [chunk.token_count for chunk in chunks] == [3, 4, 4, 2, 3]
    assert all(chunk.token_count <= 4 for chunk in chunks)


def test_chunk_pages_cjk_sentences_join_without_space():
    pages = [PageText(1, "你好。世界。hello there.")]
    tokenizer = _build_tokenizer([pages[0].text])
    chunks = chunk_pages(pages, tokenizer, max_tokens=10, overlap_tokens=0)

    assert len(chunks) == 1
    assert chunks[0].content == "你好。世界。 hello there."


def test_chunk_pages_token_counts_and_indices_are_consistent():
    pages = [
        PageText(1, "a1 a2. b1 b2 b3. c1."),
        PageText(2, "d1 d2. e1 e2 e3 e4."),
    ]
    tokenizer = _build_tokenizer([page.text for page in pages])
    chunks = chunk_pages(pages, tokenizer, max_tokens=5, overlap_tokens=2)

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert chunk.content
        assert chunk.token_count == count_tokens(tokenizer, chunk.content)
        assert chunk.token_count <= 5


def test_chunk_pages_rejects_invalid_parameters():
    tokenizer = _build_tokenizer(["x."])
    pages = [PageText(1, "x.")]
    with pytest.raises(ValueError):
        chunk_pages(pages, tokenizer, max_tokens=0)
    with pytest.raises(ValueError):
        chunk_pages(pages, tokenizer, max_tokens=-1)
    with pytest.raises(ValueError):
        chunk_pages(pages, tokenizer, overlap_tokens=-1)
    with pytest.raises(ValueError):
        chunk_pages(pages, tokenizer, max_tokens=5, overlap_tokens=5)
    with pytest.raises(ValueError):
        chunk_pages(pages, tokenizer, max_tokens=5, overlap_tokens=6)


# Lexical vectors


def test_lexical_vector_removes_special_tokens_and_sorts_indices():
    tokenizer = _build_tokenizer(["<s> banana apple apple cherry"])
    special_id = tokenizer.token_to_id("<s>")
    indices, values = lexical_vector(tokenizer, "<s> banana apple apple cherry")

    assert special_id is not None
    assert special_id not in indices
    assert indices == sorted(indices)
    assert len(indices) == 3
    assert all(value > 0 for value in values)


def test_lexical_vector_is_case_insensitive():
    tokenizer = _build_tokenizer(["apple banana"])
    lower = lexical_vector(tokenizer, "apple banana")
    upper = lexical_vector(tokenizer, "APPLE BANANA")
    assert lower == upper


def test_lexical_vector_tf_saturation():
    tokenizer = _build_tokenizer(["apple " * 10])
    indices_one, values_one = lexical_vector(tokenizer, "apple")
    indices_ten, values_ten = lexical_vector(tokenizer, " ".join(["apple"] * 10))

    assert indices_one == indices_ten
    assert values_ten[0] > values_one[0]
    assert values_ten[0] < 10 * values_one[0]


def test_lexical_vector_empty_text():
    tokenizer = _build_tokenizer(["<s> apple"])
    assert lexical_vector(tokenizer, "") == ([], [])
    assert lexical_vector(tokenizer, "   ") == ([], [])
    assert lexical_vector(tokenizer, "<s>") == ([], [])


def test_lexical_query_vector_dedupes_and_uses_unit_weights():
    tokenizer = _build_tokenizer(["<s> banana apple"])
    indices, values = lexical_query_vector(tokenizer, "<s> Banana banana APPLE")

    assert indices == sorted(indices)
    assert len(indices) == len(set(indices))
    assert len(indices) == 2
    assert values == [1.0] * len(indices)
    assert lexical_query_vector(tokenizer, "   ") == ([], [])

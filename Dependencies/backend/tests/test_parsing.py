import hashlib

import pymupdf
import pytest

from app.ingestion import parsing
from app.ingestion.parsing import (
    EmptyDocumentError,
    FileTooLargeError,
    ParsingError,
    UnsupportedFileTypeError,
    clean_page_text,
    file_sha256,
    parse_document,
    remove_repeated_lines,
)


def _build_pdf(pages: list[list[tuple[str, str]]]) -> bytes:
    """Build an in-memory PDF from pages of (text, fontname) lines."""
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page()
        y = 72
        for text, fontname in lines:
            page.insert_text((72, y), text, fontname=fontname, fontsize=12)
            y += 30
    data = doc.tobytes()
    doc.close()
    return data


# PDF parsing


def test_parse_pdf_removes_repeated_header_footer_and_skips_blank_page():
    header = "Université du Mans — Règlement 2026"
    pdf = _build_pdf(
        [
            [
                (header, "helv"),
                ("Article premier : contenu de la page une.", "helv"),
                ("Document confidentiel", "helv"),
                ("Page 1 of 3", "helv"),
            ],
            [],
            [
                (header, "helv"),
                ("Article trois : contenu de la page trois.", "helv"),
                ("Document confidentiel", "helv"),
                ("Page 3 of 3", "helv"),
            ],
        ]
    )

    parsed = parse_document(pdf, "reglement.pdf")

    assert parsed.page_count == 3
    assert [page.page_number for page in parsed.pages] == [1, 3]
    assert "Article premier" in parsed.pages[0].text
    assert "Article trois" in parsed.pages[1].text
    for page in parsed.pages:
        assert "Université du Mans" not in page.text
        assert "Règlement" not in page.text
        assert "Document confidentiel" not in page.text
        assert "Page 1 of 3" not in page.text
        assert "Page 3 of 3" not in page.text


def test_parse_pdf_extracts_chinese_and_french_accents():
    chinese = "这是一个测试文档，用于验证中文文本提取。"
    french = "La forêt ensoleillée où l'étudiant français prépare ses examens à l'université."
    pdf = _build_pdf([[(chinese, "china-s"), (french, "helv")]])

    parsed = parse_document(pdf, "mixed.pdf")

    assert parsed.page_count == 1
    assert len(parsed.pages) == 1
    assert chinese in parsed.pages[0].text
    assert french in parsed.pages[0].text


def test_parse_pdf_accepts_uppercase_extension():
    pdf = _build_pdf([[("Hello PDF world", "helv")]])

    parsed = parse_document(pdf, "DOCUMENT.PDF")

    assert parsed.pages[0].text == "Hello PDF world"


def test_parse_pdf_corrupt_bytes_raises_parsing_error():
    with pytest.raises(ParsingError) as exc_info:
        parse_document(b"%PDF-1.4 this is not a valid pdf", "broken.pdf")
    assert str(exc_info.value)


def test_parse_pdf_all_pages_blank_raises_empty_document_error():
    pdf = _build_pdf([[], []])
    with pytest.raises(EmptyDocumentError):
        parse_document(pdf, "blank.pdf")


# TXT and Markdown parsing


def test_parse_txt_splits_form_feed_pages():
    parsed = parse_document(b"First page\fSecond page\fThird page", "notes.txt")

    assert parsed.page_count == 3
    assert [page.page_number for page in parsed.pages] == [1, 2, 3]
    assert [page.text for page in parsed.pages] == ["First page", "Second page", "Third page"]


def test_parse_txt_strips_utf8_bom():
    parsed = parse_document("Hello BOM world".encode("utf-8-sig"), "bom.txt")

    assert parsed.pages[0].text == "Hello BOM world"


def test_parse_txt_replaces_invalid_utf8_bytes():
    parsed = parse_document(b"Hello \xff\xfe world", "invalid.txt")

    assert parsed.page_count == 1
    assert "Hello" in parsed.pages[0].text
    assert "world" in parsed.pages[0].text
    assert "\ufffd" in parsed.pages[0].text


def test_parse_markdown_preserves_source_text():
    source = b"# Title\n\nSome **bold** text and `code`."
    parsed = parse_document(source, "readme.md")

    assert parsed.page_count == 1
    assert parsed.pages[0].text == "# Title\n\nSome **bold** text and `code`."


def test_parse_txt_skips_blank_pages_but_keeps_page_count():
    parsed = parse_document(b"First\f \fSecond", "pages.txt")

    assert parsed.page_count == 3
    assert [page.page_number for page in parsed.pages] == [1, 3]
    assert [page.text for page in parsed.pages] == ["First", "Second"]


# Parsing errors


def test_parse_document_rejects_unsupported_extension():
    with pytest.raises(UnsupportedFileTypeError):
        parse_document(b"data", "document.docx")
    with pytest.raises(UnsupportedFileTypeError):
        parse_document(b"data", "no_extension")


def test_parse_document_rejects_file_too_large(monkeypatch):
    monkeypatch.setattr(parsing, "MAX_FILE_BYTES", 16)
    with pytest.raises(FileTooLargeError):
        parse_document(b"x" * 17, "big.txt")


def test_parse_document_rejects_empty_document():
    with pytest.raises(EmptyDocumentError):
        parse_document(b"  \n\t\f  ", "empty.txt")


# Text cleaning


def test_clean_page_text_joins_hyphenated_words():
    assert clean_page_text("informa-\ntion theory") == "information theory"
    assert clean_page_text("La documen-\ntation est prête.") == "La documentation est prête."
    assert clean_page_text("Informa-\nTion") == "Informa- Tion"


def test_clean_page_text_joins_cjk_lines_without_space():
    assert clean_page_text("今天天气\n很好。") == "今天天气很好。"
    assert clean_page_text("这是一个\n中文段落。") == "这是一个中文段落。"


def test_clean_page_text_joins_latin_lines_with_space():
    assert clean_page_text("hello\nworld") == "hello world"
    assert clean_page_text("bonjour\nle monde") == "bonjour le monde"


def test_clean_page_text_preserves_paragraph_breaks():
    assert clean_page_text("First line\nsecond line\n\n\nThird paragraph") == (
        "First line second line\n\nThird paragraph"
    )
    assert clean_page_text("  Para one  \n \t \n  Para two  ") == "Para one\n\nPara two"


def test_clean_page_text_removes_page_number_lines():
    text = "\n".join(
        [
            "Intro",
            "12",
            "- 12 -",
            "Page 12",
            "page 12 of 30",
            "PAGE 12 OF 30",
            "第 12 页",
            "Body",
            "第12页",
        ]
    )
    assert clean_page_text(text) == "Intro Body"


def test_clean_page_text_normalizes_unicode_and_whitespace():
    text = "Cafe\u0301\x00\t\twith   spaces\r\nnext line"
    assert clean_page_text(text) == "Café with spaces next line"


# Repeated line removal


def test_remove_repeated_lines_returns_unchanged_below_min_pages():
    pages = ["Header 1\nBody A\nFooter 1", "Header 2\nBody B\nFooter 2"]
    assert remove_repeated_lines(pages) == pages


def test_remove_repeated_lines_deletes_only_boundary_lines():
    pages = [
        "Header 1\nBody one A\nShared middle line\nBody one B\nFooter 1",
        "Header 2\nBody two A\nShared middle line\nBody two B\nFooter 2",
        "Header 3\nBody three A\nShared middle line\nBody three B\nFooter 3",
    ]

    cleaned = remove_repeated_lines(pages)

    assert len(cleaned) == 3
    for index, page in enumerate(cleaned, start=1):
        assert "Header" not in page
        assert "Footer" not in page
        assert "Shared middle line" in page
        assert f"Body {['one', 'two', 'three'][index - 1]}" in page


# Hashing


def test_file_sha256_is_stable_and_lowercase_hex():
    data = b"atlas parsing test"
    digest = file_sha256(data)

    assert file_sha256(data) == digest
    assert digest == hashlib.sha256(data).hexdigest()
    assert digest == digest.lower()
    assert len(digest) == 64

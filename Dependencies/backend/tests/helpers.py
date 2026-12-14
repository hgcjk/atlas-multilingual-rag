"""Shared offline helpers for ingestion tests: tiny tokenizer and in-memory PDF."""

from __future__ import annotations

from collections.abc import Sequence

import pymupdf
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers


def build_tokenizer(texts: Sequence[str]) -> Tokenizer:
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


def build_pdf(pages: list[list[tuple[str, str]]]) -> bytes:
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

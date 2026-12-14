# Corpus

Put the source documents for the knowledge base and the evaluation set here.

```
corpus/
  fr/      French documents   (e.g. Le Mans Université study regulations, service-public.fr pages saved as PDF)
  en/      English documents
  zh/      Chinese documents
  other/   any other language (smoke tests)
```

- Supported formats: `.pdf`, `.txt`, `.md` (max 50 MB per file). Scanned PDFs without a text layer are not supported (no OCR).
- Keep one language per file where possible: it keeps the 3×3 query-language × document-language evaluation clean.
- Record where each file comes from in `SOURCES.md` (URL, date downloaded, licence). Only use documents that are public and allowed to be reused.
- The documents themselves are **not committed to git** (see `.gitignore`); `SOURCES.md` is, so the corpus can be rebuilt.

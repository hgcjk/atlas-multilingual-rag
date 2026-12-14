# Evaluation datasets

## atlas_v1.jsonl

123 cases = 41 question items × 3 question languages (en / fr / zh).

| | count |
|---|---|
| Answerable cases | 99 (33 items) |
| Unanswerable cases (should be refused) | 24 (8 items) |
| Parallel-corpus cases (evidence in several languages, used for the 3×3 matrix) | 54 |
| Evidence languages | en+fr+zh 42, en 21, zh 18, en+fr 12, fr 6, none 24 |

Gold evidence is stored as *file + page + verbatim quote*, not chunk ids, so the set stays valid
when the index is rebuilt. A retrieved chunk is relevant if it contains the quote (or, for long
quotes split across two chunks, its first or last 30 normalised characters).

### How it was built

1. **Drafting** (`scripts/draft_questions.py`, DeepSeek `deepseek-flash`): questions drafted from
   sampled passages of the ingested corpus, each with a verbatim supporting quote (validated
   automatically against the passage), asked in en/fr/zh; 10 unanswerable questions drafted from
   the document list only. 46 items.
2. **Cross-language alignment** (`scripts/realign_drafts.py`): for parallel documents, the matching
   passage in the other language versions was found by retrieval restricted to that document and
   aligned by the LLM, again validated verbatim. 8 missing evidences filled.
3. **Review** (Google Gemini, a different model family from the drafter, with written guidelines and
   the project lead's notes): 5 items dropped (2 unanswerable items that were probably partly
   answerable, 1 trivially guessable, 1 obscure, 1 ambiguous); 31 items rewritten to be
   self-contained (explicitly naming the document instead of "the passage", "this Agreement"…);
   3 reference answers trimmed to what the quotes support; 3 phrasing / alignment fixes.
4. **Validation** (`scripts/drafts_to_dataset.py`): every quote re-located in the parsed source
   files; 51 page annotations corrected to the page the quote is actually on (drafts used the
   page a chunk *starts* on).

Limitations: drafted and reviewed by LLMs with only spot checks by a human, so questions are
somewhat "extractive" (close to the source wording) and easier than real user questions; the set is
small (33 answerable items), so differences between configurations should be read together with
the bootstrap confidence intervals in the reports.

Source files: `../drafts/draft_20261214_215751.csv` (raw), `..._realigned.csv`, `reviewed_v1.csv`.

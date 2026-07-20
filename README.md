# Tri Sigma Metadata Processor — Milestone 1

Reads an OCR'd publication PDF and produces one metadata row per page — names
and chapters mentioned on that page, validated against the authority files.
OpenAI only interprets page text; every final answer is checked against the
authority files in Python before it's accepted. Nothing is ever invented —
unmatched names/chapters go to a Review column instead of being guessed.

## Requirements

- Python 3.12 (tested on 3.12.5; 3.10+ should work but is untested)
- An OpenAI API key with access to the model set in `config/config.yaml`
- These 5 files, placed in `Input data files/`:

| File | Required columns |
|---|---|
| The OCR'd PDF | — |
| Membership list | `iMIS Id`, `Chapter`, `Initiation Number`, `First Name`, `Middle/Maiden Name`, `Last Name`, `Member Type`, `Status`, `Birthdate`, `Initiation Date`, `Deceased Date`, `University` |
| Chapter list | `iMIS Id`, `Chapter`, `Institution Name`, `Install Date`, `Close Date`, `Chapter Comment`, `Housing Type` |
| Nicknames reference | `name`, `nickname` (any case/leading-space variant is auto-normalized) |
| Subject taxonomy (CSV) | `subject_id`, `preferred_term`, `source`, `scope_note` |

If a column is missing, the tool stops immediately with a clear error naming
the missing column — it does not silently skip or guess.

## Setup (one-time)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Open `.env` and replace the placeholder with your real key:
```
OPENAI_API_KEY=sk-...your key here...
```
`.env` is git-ignored and never leaves your machine.

## Before every run

**1. File paths** — open `config/config.yaml`, confirm the file names under
`paths:` match what's actually in `Input data files/`. Rename the value
here if you rename a source file; never edit the Python code for this.

**2. Publication year** — required for every run, since it filters out
members who hadn't joined yet. Resolved in this order, first match wins:

1. `--year YYYY` on the command line
2. `publication_year:` in `config/batch_control.yaml`
3. `publication_year:` in `config/config.yaml`
4. Auto-detected from the PDF's own text (e.g. "Winter 1961") if none of
   the above are set

Set it explicitly before running a **different issue** — the tool will
raise `RuntimeError: Publication year is required and could not be
resolved` rather than guess if it truly can't find one.

## Running it

```
python main.py
```

Prints one `Page N/<total pages> validated` line per page as it works (68
lines for this issue), then:
```
Done. Output written to: data/output/Metadata_Output.xlsx
```

**Timing and cost**: roughly 10–20 minutes and 1–2 OpenAI calls per page for
a 68-page issue (most pages need one call; pages with ambiguous names need
a second disambiguation call). Check your OpenAI usage dashboard for the
actual dollar cost of a run.

### Other flags

| Command | Effect |
|---|---|
| `python main.py --limit 5` | Only the first 5 pages — test before a full run |
| `python main.py --dry-run` | Skip all OpenAI calls (candidate extraction only, no cost) |
| `python main.py --year 1961` | Set the publication year for this run |
| `python main.py --config config/other.yaml` | Use a different config file |

Flags combine: `python main.py --year 1962 --limit 5` test-runs a new issue
on 5 pages before committing to a full paid run.

## Output: `data/output/Metadata_Output.xlsx`

| Sheet | Contents |
|---|---|
| **Metadata** | One row per page: names, chapters, subjects, titles |
| **Name_Match_Audit** | Every matched name: observed text, final authority name, match reason, evidence flags |
| **Name_Review_Detail** | Why each unmatched/ambiguous name went to review |
| **Chapter_Audit** | Chapter matches with authority source |
| **Chapter_Review_Detail** | Ambiguous chapter mentions |
| **QA_Flags** | Pages needing a human look — dense pages, inferred page numbers, possible title issues, validation mismatches |
| **Run_Notes** | Exactly which files/settings were used for this run |

If `Metadata_Output.xlsx` is open in Excel when the tool finishes, it saves
a timestamped copy instead (e.g. `Metadata_Output_20260718_010512.xlsx`)
rather than failing — close the file and rerun if you want the plain name.

## Settings (`config/config.yaml`, under `matching:`)

| Setting | Effect |
|---|---|
| `fuzzy_score_cutoff` | How close an OCR'd name must be to an authority name to be offered as a candidate (higher = stricter) |
| `max_candidates_sent_to_model` | Cap on authority candidates shown to the AI per ambiguous name |
| `infer_printed_page_numbers` | `true` (default): fills blank printed-page numbers bracketed by two known numbers with a consistent gap (page 5=51, page 13=59 → 6–12 = 52–58), and logs each fill as a `printed page number inferred` QA flag. `false`: leaves them blank and only flags them. |

Under `openai:`: `model` (which OpenAI model) and `max_workers` (pages
processed in parallel — higher is faster but uses more of your rate limit
at once).

## The rules/prompt file

`config/prompts.yaml` holds the exact prompt text given to the AI — the
client-provided rules (column names, name-matching rules, title rules,
etc.), used verbatim for both AI steps. Everything else (candidate lookup,
chapter alias normalization, page-number inference, zero-hallucination
validation) is plain Python in `src/matching/`, not prompt wording, so
behavior doesn't drift with how the model reads a sentence.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `OPENAI_API_KEY not set` | `.env` wasn't created, or isn't in the project's root folder |
| `Membership file missing expected columns: [...]` (or Chapter file) | The source file's columns don't match the table above — check for renamed/missing columns |
| `Publication year is required and could not be resolved` | None of the 4 year sources above were set and auto-detect failed — pass `--year YYYY` |
| Output file didn't update, but no error | `Metadata_Output.xlsx` was open in Excel — see "Output" above |
| `FileNotFoundError` on a source file | File name in `config/config.yaml` doesn't match the actual file in `Input data files/` |

`logs/pipeline.log` has a structured record of every run (timestamps,
per-page progress, errors) if you need to look back at what happened.

## Project layout

```
Input data files/           PDF and authority files go here
config/config.yaml          paths, OpenAI model, matching settings
config/batch_control.yaml   publication year + issue label for the current run
config/prompts.yaml         the client's prompt/rules text, used verbatim
data/output/                finished Excel file
logs/pipeline.log           structured run log
src/pdf/                    reads the PDF, cleans OCR text
src/authority/              loads membership/chapter/nickname/taxonomy files
src/matching/                candidate generation + zero-hallucination validation
src/ai/                      OpenAI calls; schemas.py has the Pydantic response models
src/export/                  writes the final Excel workbook
main.py                      entry point
```

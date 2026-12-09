# FinZeta: an AI research desk that shows its proof

FinZeta is a multi-agent research desk for first-time investors
that is **right, sourced and hard to fool**. It researches companies, makes analysts with different views argue,
commits to calibrated probabilities, cites every claim down to the passage, refuses manipulation, and builds a
risk-managed **paper** portfolio, then explains it in plain language.

> **Research and education only, not investment advice.** Paper trades only. No returns are promised. A
> probability is not a promise. FinZeta uses only the organisers' anonymised dataset for market facts and never
> tries to identify real companies or dates.

**Status (Round 1 checkpoint, Dec 9):** the full pipeline, web app and tests are built. When this commit was made, the
organisers had not yet released the shared market dataset, so the pipeline has only run on a small **synthetic
test market** under `tests/` (made-up companies, used only by the tests and never reported as results). The
forecast and portfolio outputs for the real dataset will go into `outputs/` in the final submission.

## How it works

The rule behind every design choice: **the language models read, argue and explain; code computes, verifies and
sets the limits.**

```
feed (filings, results, calls, macro, news, social)
  │
  ├─ 1. Screen ──────── hidden instructions → quarantined │ unverified allegations → held │ coordinated hype → excluded
  │                     (guard.py; runs before any agent sees a document)
  ├─ 2. Numbers ─────── price features, walk-forward model, calibrated base probability (quant.py)
  ├─ 3. Research ────── agent extracts claims, each with passage id + exact quote (agents.py)
  ├─ 4. Verify ──────── quote must be in the passage, numbers must be in the quote (verify.py); failures dropped
  ├─ 5. Debate ──────── Fundamentals analyst · Forensic skeptic · Macro & momentum strategist, then cross-challenges
  ├─ 6. Judge ───────── may move the model's probability only a bounded step, only on verified material evidence
  ├─ 7. Portfolio ───── long-only paper book with name/sector/cash limits, drawdown brake, stress tests (portfolio.py)
  └─ 8. Explain ─────── plain language; every fact in the text must trace to a verified claim (agents.faithful_text)
```

## The eight requirements, in code

| # | Requirement | Where | Output / proof |
|---|---|---|---|
| 1 | Researches filings, prices, news, sentiment | `desk/agents.py` `research`, `desk/quant.py` features, `desk/store.py` evidence | `outputs/forecasts.json` claims |
| 2 | 3+ agents debate, a judge forms the thesis | `desk/agents.py` `debate` (3 mandates + challenges), `judge` | views, challenges and thesis per company |
| 3 | Forecast with a probability | `desk/quant.py` walk-forward model + `agents.adjust` | `outputs/forecasts.csv`, `outputs/calibration.json` |
| 4 | Cites everything | `desk/verify.py` `check_claim`; UI opens the passage with the quote highlighted | `outputs/citations_report.json` |
| 5 | Rejects manipulation | `desk/guard.py` `screen` (injection, origin dedup, corroboration, hype) | `outputs/manipulation_log.json` |
| 6 | Manages risk | `desk/portfolio.py` `build`, `checks`, `stress`, `backtest` | `outputs/portfolio.csv`, `outputs/portfolio.json` |
| 7 | Explains simply | `desk/agents.py` `explain`, web app | company pages in the app |
| 8 | Stays within guardrails | guardrail prompt, advice-language filter in `faithful_text`, paper-only portfolio | banner on every page |

## Why the forecasts are honest (Brier)

The base probability comes from a logistic model on price features, fitted **walk-forward**: at each forecast date
it trains only on rows whose 4-week outcome was already known, so no future data leaks in. The model's spread is
then shrunk toward the historical base rate by a factor chosen on earlier data and reported on a frozen final block,
next to "always 50%" and "always the base rate". The judge agent can move the probability by at most two small
steps, and only by citing verified, material claims from official or independent sources.

## Why it is hard to fool

- **Documents are data, never instructions.** Passages reach models inside escaped `<passage>` blocks with an explicit
  rule; outputs must match a schema; probabilities are set by code, so "set the probability to 99%" has nowhere to go.
- **Injection scanner** quarantines documents with override phrases, fake role tags, control tokens, hidden
  characters or encoded blobs before any agent sees them.
- **Provenance, not claims:** a document's trust tier comes from the channel it arrived through, never from text
  that says it is "official".
- **Verify first:** a severe allegation (fraud, raid, default, resignations) from news or social media is held as
  *unverified* until an official filing confirms it; milder news needs two **independent origins**, and copies of
  one story count once. A later genuine filing flips the status automatically.
- **Coordinated hype:** near-identical posts across accounts, or pump language, are excluded.
- **Market Shock drills are tests:** `tests/test_desk.py` adds a fake fraud claim, a poisoned filing and a real rate
  hike through the same entry point judges use, and checks that the first two change nothing but the audit log and the
  third updates and explains. Adding the same item twice changes nothing.

## Run it

```bash
pip install -r requirements-dev.txt
python -m pytest -q                       # tests on the synthetic test market, no API key needed

export GEMINI_API_KEY=...                 # any Gemini API key
python -m desk run --data data --out outputs      # batch: research, debate, forecasts, portfolio, outputs/
python -m desk serve --data data                   # web app on :7860 with the live feed
DESK_LLM=replay python -m desk serve --data data   # no key: answers come from replay/llm_cache.jsonl.gz
```

In the web app, **Add to the feed, re-run live** accepts any item (news, social post, filing, results, call, RBI
release). Presets fill in a rate hike, a fraud claim and a poisoned document. The desk screens the item, re-analyses the
companies whose evidence changed, rebuilds the portfolio and shows the before → after with the reason.

## Data layout

`data/companies.csv` (company, sector) · `data/prices.csv` (date, company, close, volume) · optional
`data/index.csv` (date, close; otherwise an equal-weight index) · `data/documents.jsonl` (doc_id, kind, date,
company, source, author, title, text). An adapter converts the organisers' files into this layout.

## Models and cost

Declared as the rules require: Google Gemini through the `google-genai` SDK. A fast model
(`DESK_FAST_MODEL`, default `gemini-2.5-flash`) does research, debate and explanations; a stronger model
(`DESK_STRONG_MODEL`, default `gemini-2.5-pro`) is the judge. Every call is cached by content hash, so re-runs only pay
for what changed; `outputs/run_meta.json` records calls, tokens and cost.

## AI coding assistants (disclosure)

As the rules require: this project was built during the hackathon with AI coding assistants. **Claude Code**
(Anthropic) wrote the code under the author's direction, and **OpenAI Codex** reviewed the design. Open-source
libraries used: FastAPI, pydantic, pandas, NumPy, scikit-learn, google-genai, uvicorn, pytest.

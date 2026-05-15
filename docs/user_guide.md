# EarningsLens User Guide

EarningsLens reads earnings call transcripts and produces an analyst-style brief plus seven diagnostic views. It compares the current quarter against the prior quarter and flags dimensions where the language shifted in ways that warrant closer attention. All outputs are analytical aids — not investment advice.

---

## Headline Signal

Every analysis produces one of three signals:

| Signal | Meaning |
|--------|---------|
| **GREEN** | No major issues flagged across all dimensions |
| **AMBER** | One analytical dimension moved enough to warrant monitoring |
| **RED** | Multiple independent stress signals appeared at once |

The banner shows the signal, flag count, and the number of Q&A pairs reviewed.

---

## Sidebar Settings

### LLM Settings

EarningsLens can use a local on-device model or any supported cloud provider for the language tasks (theme extraction, Q&A evasion scoring, forward guidance detection, and brief synthesis).

**Provider options:**

- **Local LLM** — runs entirely on your device. No API key needed. Slower and less accurate on structured tasks; practical on machines with 8 GB+ RAM.
- **Claude (Anthropic)** — requires an Anthropic API key. Models: `claude-sonnet-4-6`, `claude-opus-4-7`.
- **OpenAI (GPT)** — requires an OpenAI API key. Model: `gpt-5.5-preview`.
- **Google Gemini** — requires a Google AI API key. Model: `gemini-3.1-pro`.
- **OpenRouter** — a single API key that routes to multiple providers. Useful for trying different models without separate accounts.

Select a provider, choose the model, and paste your API key. The key is stored only in your browser session and is never written to disk.

### Data Settings

The **Alpha Vantage API Key** field sets which key is used for ticker search and transcript fetching. It pre-fills with whatever key is set in your `.env` file. You can paste a different key here to use it for this session only — it resets to the `.env` default when you restart the app.

The free Alpha Vantage tier allows **25 requests per day**. Each analysis (search + fetch) uses approximately 2–4 requests. The Trend Analysis feature uses up to 6 additional requests.

---

## Input Modes

### Search company

1. Enter an exact ticker (e.g. `MSFT`, `GS`) in the **Ticker** field.
2. Click **Find companies** — only exact-match results are shown.
3. Select the correct company from the matches.
4. Click **Load quarters** to retrieve available quarters.
5. Choose **Current quarter** and **Prior quarter** from the dropdowns.
6. Click **Analyze**.

### Use sample

Choose one of the built-in transcript pairs (Goldman Sachs Q4 2025 → Q1 2026, Microsoft Q4 2025 → Q1 2026) and click **Analyze**. No API key required.

---

## Analysis Tabs

### Sentiment

Compares the tone of the prepared remarks section against the Q&A section using FinBERT, a financial-domain sentiment model. Scores run from −1 (strongly negative) to +1 (strongly positive).

- **Gap** = Q&A score − Prepared score. A negative gap means management sounded more pessimistic under analyst questioning than in their scripted remarks.
- Flagged when gap ≤ −0.15.
- Includes a bar chart comparing the two scores visually.

### Hedging

Tracks how often management used uncertainty language (words like "may," "could," "potentially," "pressure," "challenging") relative to total word count, expressed as hedges per 1,000 words.

- **Delta** = change quarter-over-quarter. A sharp rise signals weaker conviction.
- Flagged when delta ≥ +25%.
- Includes a bar chart comparing prior and current hedge density.
- The table shows the top-5 individual hedge words by count.

### Topics

Measures whether the prepared remarks stayed semantically close to the prior quarter and which themes shifted.

- **Semantic similarity** is computed using MiniLM sentence embeddings (cosine similarity, 0–1 scale). Typical same-company quarter-to-quarter similarity is 0.80–0.95; below 0.75 the narrative has materially shifted.
- **New themes** are topics that appeared this quarter but not last quarter.
- **Dropped themes** are topics that were present last quarter but absent this quarter.
- Risk-heavy new themes are highlighted in red.
- Flagged when similarity < 0.75, three or more new themes appeared, or any new theme contains risk vocabulary.

### Risk Vocab

Tracks a curated set of finance-specific terms (e.g. `inflation`, `liquidity`, `competition`, `backlog`, `impairment`) across both quarters and surfaces the biggest movers. Large positive deltas or NEW entries deserve a closer read.

### Guidance

Extracts forward-looking statements from the prepared remarks using the configured LLM. Each item shows:

- **Metric** — what is being guided (e.g. Revenue, Operating margin, Capex)
- **Direction** — raise / cut / maintain / withdraw / new / reaffirm
- **Value** — the specific number or range, if stated
- **Time period** — the quarter or fiscal year the guidance applies to
- **Statement** — a verbatim or near-verbatim quote from the transcript

If no forward guidance is detected, the tab says so. The accuracy of this tab depends on the configured LLM — cloud models (Claude, GPT, Gemini) produce more reliable structured output than the local model.

### Credibility

Scores each executive who answered analyst questions during the Q&A, based on the responsiveness scores from the evasion analysis.

- **Credibility score** = average responsiveness × 10, expressed on a 0–100 scale.
- Lower scores indicate more evasive patterns across the Q&A session.
- Color coding: red < 50, amber 50–70, green > 70.
- Speakers with fewer than one confident Q&A pair are excluded.

### Diagnostics

Shows parser metadata: parse confidence scores for both transcripts, turn counts, and whether the Q&A boundary was detected. Enable **Show diagnostics** in the sidebar to also inspect the parsed speaker role assignments turn by turn. The **Analysis Notes** expander logs any fallbacks or data quality warnings from each analysis stage.

---

## Q&A Evasion Inspector

Appears below the tabs as a collapsible expander. For each analyst question, the inspector shows:

- The question and the executive's response
- A **responsiveness score** (0–10): 9–10 means fully answered; 4–6 means pivots to generalities; 0–3 means refused or changed the subject
- A **pair confidence** score reflecting how cleanly the parser matched question to answer
- Coverage breakdown per question part (answered / partial / missed)
- The model's one-sentence reasoning

Low-confidence pairs are flagged but given less weight. Low responsiveness scores do not prove misconduct — they mark exchanges where a human reader should look more carefully.

Toggle **Show all Q&A pairs** to review every scored pair, not just the flagged ones.

---

## Trend Analysis

Available when you run a **Search company** analysis. Appears below the results as a collapsible expander.

Clicking **Load trend data** fetches and analyzes up to 6 historical quarters for the same ticker, then plots:

- **Sentiment gap** over time (bar chart, red = negative gap, green = positive gap)
- **Hedging density** over time (bar chart)

A summary table shows the raw numbers for each quarter.

> **API quota note:** trend loading makes up to 6 additional Alpha Vantage requests. The free tier allows 25 requests per day total. The button shows exactly how many calls will be made before you confirm.

---

## Downloading Results

The **Download analyst brief (PDF)** button exports a one-page summary including the signal, executive summary, bullet points, key metrics, and top flagged evasions.

---

## Configuration Reference

Key settings in `.env`:

| Variable | Default | Effect |
|----------|---------|--------|
| `ALPHA_VANTAGE_API_KEY` | — | Required for Search company mode |
| `LOW_MEMORY_MODE` | `1` | `1` = sequential analysis (lower RAM); `0` = parallel (faster) |
| `MODEL` | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | Local LLM model ID |
| `USE_OPENROUTER` | — | Set to `1` to default the LLM selector to OpenRouter on startup |
| `OPENROUTER_API_KEY` | — | Pre-fills the OpenRouter API key field in the sidebar |
| `OPENROUTER_MODEL` | `anthropic/claude-3.6-sonnet` | Default model when OpenRouter is selected |

All thresholds (sentiment gap, hedging delta, topic similarity, evasion score) are defined in `earningslens/config.py` and can be overridden via environment variables.

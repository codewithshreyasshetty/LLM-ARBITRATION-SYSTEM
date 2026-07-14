# LLM Output Arbitration System

A multi-agent pipeline that takes any LLM-generated output, routes it to three
independent critic models (accuracy / logic / completeness), detects where
they disagree, and has an adjudicator agent resolve those disagreements into
a single confidence-scored verdict with actionable, evidence-backed callouts.

> "I built a system where AI models audit each other's work."

## Architecture

```
                     ┌───────────────┐
   output_text  ───▶ │  parse_input  │
                     └───────┬───────┘
                             │ fan-out
        ┌────────────────────┼────────────────────┐
        ▼                    ▼                     ▼
 Accuracy Critic       Logic Critic         Completeness Critic
 (e.g. GPT-4o)         (e.g. Claude)        (e.g. local Llama)
        │                    │                     │
        └────────────────────┼────────────────────┘
                             ▼ fan-in
                        ┌─────────┐
                        │ collect │  (graceful degradation if a critic failed)
                        └────┬────┘
                             ▼
                 ┌────────────────────┐
                 │ detect_disagreement │
                 └──────────┬──────────┘
                     clean? │ disagreements?
                ┌───────────┴───────────┐
                ▼                       ▼
        short-circuit pass        adjudicate  ──▶  Verdict
```

Built with **LangGraph** (`app/graph.py`) as a state graph: parallel critic
dispatch, a fan-in collection step, disagreement detection, and a conditional
edge that either short-circuits to a high-confidence pass (all critics clean,
no disagreements) or routes to the adjudicator.

## Why different models per critic

Each critic is deliberately routed through a *different* model
(`app/providers.py`): accuracy → OpenAI, logic → Anthropic, completeness →
local Ollama, by default. If all three critics shared one model, they'd share
its blind spots. The disagreements between models are the most interesting
signal the system produces — see `app/disagreement.py`.

## Quickstart (no API keys needed)

The system ships in **mock mode** by default so the entire pipeline —
critics, disagreement detection, adjudication, API, UI, storage, analytics —
runs and can be demoed with zero API keys and no local model download.

```bash
pip install -r requirements.txt
cp .env.example .env          # ARBITRATION_MODE=mock by default

# Run the API
uvicorn app.api:app --reload

# In another terminal, run the Verdict Explorer UI
streamlit run ui/streamlit_app.py

# Run tests
pytest tests/ -v
```

Try it:

```bash
curl -X POST http://localhost:8000/v1/arbitrate \
  -H "Content-Type: application/json" \
  -d '{"output_text": "The Great Wall of China is visible from space with the naked eye.", "original_prompt": "Is the Great Wall of China visible from space?"}'
```

## Going live with real models

Set `ARBITRATION_MODE=live` in `.env` and provide the relevant API keys
(`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`) and/or a running Ollama instance
(`OLLAMA_BASE_URL`). Each critic role can be independently pointed at
`openai`, `anthropic`, or `ollama` via `ACCURACY_PROVIDER` /
`LOGIC_PROVIDER` / `COMPLETENESS_PROVIDER`. Structured outputs are enforced
via the `instructor` library against the Pydantic schemas in `app/models.py`,
so swapping providers never changes the shape of a `CritiqueReport` or
`Verdict`.

## Docker

```bash
docker compose up --build
```

Spins up the FastAPI service, the Streamlit UI, and a local Ollama instance
(so reviewers can run the completeness critic without any paid API key). Pull
a model into the Ollama container once it's up:

```bash
docker compose exec ollama ollama pull llama3.1
```

## API

| Endpoint | Description |
|---|---|
| `POST /v1/arbitrate` | Arbitrate a single output. Body: `{output_text, original_prompt?}` |
| `POST /v1/arbitrate/batch` | Arbitrate a list of outputs |
| `GET /v1/arbitrations/{id}` | Retrieve a past verdict |
| `GET /v1/arbitrations` | List recent arbitrations |
| `GET /v1/analytics` | Meta-analysis: issues found per critic, overrule rates, common failure types |

Interactive OpenAPI docs at `/docs` once the server is running.

## Project layout

```
app/
  models.py        Pydantic schemas: Issue, CritiqueReport, Verdict, ...
  providers.py      LLM provider abstraction (OpenAI / Anthropic / Ollama / Mock)
  critics.py         The 3 critic agents (accuracy / logic / completeness)
  disagreement.py     Score-gap, severity-gap, and unique-issue detection
  adjudicator.py       Resolves disagreements into a final Verdict
  graph.py               LangGraph orchestration + parallel dispatch
  storage.py               SQLite audit trail
  analytics.py               Critic-behavior meta-analysis
  api.py                       FastAPI service
ui/
  streamlit_app.py   Verdict Explorer: annotated output, critic comparison, batch mode
tests/
  test_pipeline.py   Unit + end-to-end tests (run against mock providers)
```

## Design notes / what makes disagreements interesting

`detect_disagreements` in `app/disagreement.py` flags three kinds of
conflict:
- **score_gap** — two critics' 1-5 scores differ by 2 or more
- **severity_gap** — two critics flag the same quote but rate its severity very differently
- **unique_issue** — only one critic caught something the others missed entirely

The adjudicator (`app/adjudicator.py`) is prompted to resolve each of these
explicitly rather than just averaging scores: verifying disputed facts,
tracing disputed reasoning chains, and re-reading the original question for
disputed completeness gaps. Its output separates **confirmed issues**
(with the adjudicator's own supporting evidence) from **dismissed flags**
(false positives, with the reasoning for why they were overruled) — that
split is what `app/analytics.py` uses to compute per-critic overrule rates.

## Test cases worth screenshotting for a portfolio

1. A factually incorrect response (planted errors) — accuracy critic should dominate the confirmed issues.
2. A logically flawed argument — logic critic should dominate.
3. A response that technically answers but misses the point — completeness critic should dominate.
4. A genuinely good response — should hit the short-circuit high-confidence pass path.

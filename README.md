# Wikipedia Brand Info

A standalone Python 3.11+ FastAPI service using LangChain's `create_agent`,
OpenAI, and search/read tools restricted to English Wikipedia. It does not change
or require the existing Rails/Vue application.

## Run locally

```sh
cd brand-info
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
cp .env.example .env
```

Set `OPENAI_API_KEY` and a descriptive `WIKIPEDIA_USER_AGENT` with a real contact
URL or email in `.env`. Optionally change `OPENAI_MODEL` to an OpenAI model that
supports tool calling. Never commit `.env` or credentials.

```sh
uvicorn brand_agent.main:app --env-file .env --host 127.0.0.1 --port 8000
```

Interactive API documentation: <http://127.0.0.1:8000/docs>.

```sh
curl -X POST http://127.0.0.1:8000/brands/research \
  -H 'Content-Type: application/json' \
  -d '{"brand":"Nike"}'
```

The JSON response contains `name`, `overview`, `founding_date`, `founders`,
`headquarters`, `products`, `parent_company`, `total_income`, `net_profit`,
`source_urls`, and `warnings`. Each available financial figure has `value`
(including currency/scale), `fiscal_year`, `source_url`, and an exact `evidence`
quote. Missing scalar facts and financials are `null`; missing lists are empty.

## Financial and source limitations

- Uses the latest fiscal year explicitly reported on Wikipedia, **not necessarily
  the previous calendar year**. Each financial figure has its own year.
- Total income must be explicitly labeled **total income**. Revenue is not a
  substitute, so this field will often be unavailable.
- Net profit may be labeled net income or net loss. Operating profit is not
  substituted. Parent-company financials must not be attributed to a brand.
- Financial evidence is checked against the exact retrieved article text,
  including label, value and year; unverifiable output fails rather than being
  silently returned. This verifies quotes, not the truth of Wikipedia or the
  model's interpretation of them. Review warnings and source articles.
- Up to five articles and 60,000 visible characters per article are read per
  request. Financial tables/infoboxes are included, but late sections may be
  truncated. Wikipedia may be incomplete, outdated or ambiguous.
- Article text and the brand name are passed to OpenAI. Do not submit confidential
  data. No repository files or credentials are provided to the model.

## Errors and deployment

`422`: invalid/blank brand; `404`: no Wikipedia search results; `503`: missing
configuration; `502`: upstream or evidence-validation failure; `504`: timeout.
`GET /health` checks process liveness only, not credentials or upstream access.
The agent has a bounded loop and a 90-second execution timeout, in addition to
the initial Wikipedia search timeout.

This is a local service scaffold. Before exposing it, add authentication,
rate limiting, concurrency controls and a deployment-specific request budget at
your gateway. Each research request makes paid OpenAI calls. Bind locally until
those protections are in place. There is no automatic integration with Rails.

## Tests

```sh
pytest
```

Tests use fake Wikipedia/OpenAI responses and require no credentials or network.

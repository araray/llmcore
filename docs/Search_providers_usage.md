# LLMCore Search Providers — Usage

Practical, copy‑pasteable usage for `llmcore.search`. Every configuration key
is listed in [CONFIG_REFERENCE.md](CONFIG_REFERENCE.md), and the generated
provider table is in
[reference/providers.md](reference/providers.md#search-providers).

| Provider | `type` | Capabilities | Credential | Section |
|---|---|---|---|---|
| Bright Data | `brightdata` | `web_search`, `scrape`, `discover`, `dataset_search` | `BRIGHTDATA_API_TOKEN` | 1–8 |
| Serper.dev | `serper` | `web_search`, `batch_search`, `scrape` | `SERPER_API_KEY` | 9 |
| SerpApi | `serpapi` | `web_search`, `batch_search` | `SERPAPI_API_KEY` | 10 |
| Semantic Scholar | `semanticscholar` | `web_search`, `batch_search` | none (`SEMANTIC_SCHOLAR_API_KEY` optional) | 11 |
| SearXNG | `searxng` | `web_search` | none (an `endpoint` you run) | 12 |

`type` also accepts `bright_data`, `bright-data`, `serper_dev`, `serperdev`,
`serp_api`, `serpapi_search`, `semantic_scholar`, `semantic-scholar` and `s2`.

All snippets assume an initialized instance:

```python
from llmcore import LLMCore
llm = await LLMCore.create()          # search wiring is automatic & optional
# ... use llm ...
await llm.close()
```

---

## 1. Setup

```bash
pip install "namandu-llmcore[brightdata]"     # pulls httpx; the provider needs nothing else
export BRIGHTDATA_API_TOKEN="bd_..."  # a single token authenticates every endpoint
```

Configure zone names once (created in the Bright Data control panel,
<https://brightdata.com/cp/zones>). Either in your config file:

```toml
# ~/.config/llmcore/config.toml
[llmcore]
# default_search_provider = "brightdata"   # already the packaged default

[search_providers.brightdata]
serp_zone     = "my_serp_zone"
unlocker_zone = "my_unlocker_zone"
# default_engine = "google"   # google | bing | yandex
# timeout = 60
```

…or inline at construction time (handy for tests / scripts):

```python
llm = await LLMCore.create(config_overrides={
    "search_providers": {
        "brightdata": {"serp_zone": "my_serp_zone", "unlocker_zone": "my_unlocker_zone"}
    }
})
```

> Datasets and Discover need only the token — no zone required.

---

## 2. Web search (SERP)

```python
res = await llm.web_search(
    "best vector databases 2026",
    count=10,           # desired organic results
    country="US",       # ISO-3166 alpha-2 (geolocation)
    language="en",      # ISO-639-1
    device="desktop",   # or "mobile"
    engine="google",    # google | bing | yandex (defaults to provider's default_engine)
)

if res.success:
    print(f"{len(res.items)} results, total≈{res.total_results}, {res.elapsed_ms():.0f} ms")
    for item in res.items:
        print(item.position, item.title, item.url, item.displayed_url)
else:
    print("error:", res.error)
```

Engine‑specific extras pass through as keyword args (Google): `safe_search=True`,
`time_range="w"` (qdr: day/week/month/year). To get **raw HTML** instead of parsed
JSON, pass `parse=False` (then `res.items == []` and the HTML is in `res.raw`).

### Async (non‑blocking) mode

For the SERP/Unlocker async pipeline (trigger + poll), pass `mode="async"`:

```python
res = await llm.web_search("python 3.13 release notes", count=10, mode="async")
```

Async mode triggers `POST /unblocker/req` and polls `GET /unblocker/get_result`
every `poll_interval` seconds up to `poll_timeout`. (Sync mode is usually faster
for a single query; async shines when you fire many concurrently.)

---

## 3. Scrape a URL (Web Unlocker)

```python
page = await llm.scrape_url(
    "https://example.com/product/42",
    response_format="raw",   # "raw" (HTML/text) or "json" (provider-structured)
    country="DE",            # exit-node country (uppercased automatically)
)
if page.success:
    print(page.root_domain, page.content_char_size)
    html = page.content
else:
    print("scrape failed:", page.error)   # non-200 returns success=False, not an exception
```

---

## 4. Discover (AI‑relevance‑ranked search)

```python
disc = await llm.discover(
    "agentic AI frameworks",
    intent="compare open-source multi-agent orchestration libraries",
    include_content=True,    # include full-page markdown in each item.content
    count=5,
    country="us",
    timeout=60, poll_interval=2,
)
for item in disc.items:                    # ranked by relevance_score
    print(item.relevance_score, item.title, item.url)
    if item.content:
        print(item.content[:200])
```

`discover()` triggers `POST /discover`, then polls `GET /discover?task_id=` until
the task is `done` (or raises on `failed` / timeout).

---

## 5. Datasets (structured records)

```python
# Discover what's available
datasets = await llm.list_datasets()
for ds in datasets[:10]:
    print(ds.id, ds.name, ds.size)

# Inspect a dataset's filterable fields
meta = await llm.get_dataset_metadata("gd_l1viktl72bvl7bjuj0")
print(meta.field_names())

# Filter + wait + download in one call (the convenience method)
snapshot = await llm.dataset_search(
    "gd_l1viktl72bvl7bjuj0",
    {"name": "industry", "operator": "=", "value": "Technology"},
    records_limit=100,
    format="jsonl",      # json | jsonl | csv
    timeout=300, poll_interval=5,
)
if snapshot.success:
    print(snapshot.record_count, "records")
    for row in (snapshot.records or [])[:3]:
        print(row)
```

Compound filters are supported (provider schema):

```python
filt = {
    "operator": "and",
    "filters": [
        {"name": "industry",  "operator": "=", "value": "Technology"},
        {"name": "followers", "operator": ">", "value": 10000},
    ],
}
```

### Manual, two‑phase dataset workflow

If you want to do other work while the snapshot builds, drop to the provider and
split filter / poll / download:

```python
provider = llm.get_search_provider()                     # BaseSearchProvider
snap = await provider.dataset_filter("gd_...", filt, records_limit=500)
print("snapshot:", snap.snapshot_id, snap.status)        # returns immediately
# ... do other work ...
state = await provider.dataset_status(snap.snapshot_id)  # a DatasetSnapshot
print(state.status)                                      # "scheduled"|"building"|"ready"|"failed"
ready = await provider.dataset_download(snap.snapshot_id, format="jsonl")
print(ready.record_count)
```

---

## 6. Choosing / inspecting providers

```python
llm.get_available_search_providers()      # -> ["brightdata", "semanticscholar"]
p = llm.get_search_provider()             # default instance
p = llm.get_search_provider("brightdata") # by name
sorted(p.get_capabilities())              # ["dataset_search", "discover", "scrape", "web_search"]
p.supports("crawl")                        # False
await p.health_check()                     # True/False (GET /zone/get_active_zones)
```

`semanticscholar` is in the list because the packaged config enables it and it
needs no key. With no credential at all the list is `["semanticscholar"]`.

### Which provider is the default

`provider=None` (the default of every `llm.*` search call) resolves like this:

1. `llmcore.default_search_provider`, when that instance loaded. The packaged
   value is `"brightdata"`.
2. Otherwise, the only loaded instance, when exactly one loaded.
3. Otherwise `ConfigError`: `No search provider requested and no default
   configured. Set llmcore.default_search_provider or configure a
   [search_providers.<name>] section.`

Because Semantic Scholar loads without a key, rule 2 picks it when nothing
else is configured, and it stops applying as soon as you add Serper, SerpApi
or SearXNG without Bright Data: two instances are loaded and neither is the
default. Then set `default_search_provider`, or pass `provider=` on each
call:

```toml
[llmcore]
default_search_provider = "serper"
```

### Multiple Bright Data instances

Use distinct section names plus an explicit `type`:

```toml
[llmcore]
default_search_provider = "bd_us"

[search_providers.bd_us]
type = "brightdata"
serp_zone = "serp_us"

[search_providers.bd_eu]
type = "brightdata"
serp_zone = "serp_eu"
```

```python
await llm.web_search("q", provider="bd_eu")
```

---

## 7. Error handling

```python
from llmcore import SearchProviderError, ConfigError

try:
    res = await llm.web_search("q")
    if not res.success:
        ...  # recoverable: inspect res.error
except ConfigError:
    ...      # no search provider configured / none requested and no default
except SearchProviderError as e:
    ...      # transport/auth/protocol fault; e.status_code may be set
```

Rules of thumb:
- **Recoverable** issues (non‑200 scrape, empty results) → `success=False`, no exception.
- **Hard** faults (`401/403`, transport errors after retries, missing `task_id`,
  missing zone, async timeout) → `SearchProviderError`.
- **Configuration** problems (no provider, ambiguous default) → `ConfigError`.
- **Unsupported operation** (a call the provider has no capability for, such
  as `scrape_url` on SerpApi or `discover` on Semantic Scholar) → the built-in
  `NotImplementedError`, e.g. `Search provider 'serpapi' does not support URL
  scraping.` It is not a `SearchProviderError`; check `p.supports("scrape")`
  first if you need to branch.

---

## 8. Runtime controls

```python
llm.set_raw_payload_logging(True)   # also logs Bright Data request bodies at DEBUG
# (requires the llmcore logger at DEBUG level)
```

`reload_config()` rebuilds the search manager along with the rest of LLMCore, so
edits to `[search_providers.*]` take effect on reload.

---

## 9. Serper.dev (web search, verticals, batch, scrape)

Serper is a fast/cheap Google Search API. It authenticates with an `X-API-KEY`
header, needs **no zones**, and supports search verticals plus batched array
queries. Capabilities: `web_search`, `batch_search`, `scrape`.

### Setup

```bash
pip install "namandu-llmcore[serper]"
export SERPER_API_KEY="your-serper-key"
```

```toml
# ~/.config/llmcore/config.toml
[search_providers.serper]
# api_key via SERPER_API_KEY (recommended)
default_search_type = "search"   # search|news|images|videos|shopping|scholar|patents|maps|places|autocomplete
```

Serper is not adopted as the default on its own, because Semantic Scholar is
also loaded (section 6). Pass `provider="serper"`, as the examples below do,
or set `llmcore.default_search_provider = "serper"`.

### Web search + verticals

The vertical is chosen with `search_type`; time filtering with `tbs` (raw, e.g.
`"qdr:m"`) or `time_range` (shorthand: `"d"`/`"w"`/`"m"`/`"y"`). `device`,
`engine`, and `mode` are accepted for cross-provider compatibility but ignored.

```python
# standard web search
res = await llm.web_search("apple inc", provider="serper", count=10, country="us", language="en")
for it in res.items:
    print(it.position, it.title, it.url)

# Google News for the past day
news = await llm.web_search("apple inc", provider="serper", search_type="news", time_range="d")

# Scholar / patents, paginated
scholar = await llm.web_search("graph neural networks", provider="serper",
                               search_type="scholar", page=2, tbs="qdr:m")
```

SERP extras Serper returns — `knowledgeGraph`, `peopleAlsoAsk`,
`relatedSearches`, `sitelinks`, `attributes` — are preserved verbatim on
`res.raw` (the normalized `items` carry title/url/snippet/position):

```python
kg = res.raw.get("knowledgeGraph", {})
paa = res.raw.get("peopleAlsoAsk", [])
```

### Batched queries (one request, many searches)

Serper accepts a JSON array of query objects; `batch_web_search` returns one
`WebSearchResult` per input, in order.

```python
# list of strings (inherit count/country/language/time_range)
results = await llm.batch_web_search(
    ["apple inc", "tesla inc", "google inc"],
    provider="serper", country="us", time_range="m",
)

# list of ready Serper query objects (full per-query control)
results = await llm.batch_web_search(
    [
        {"q": "apple inc", "tbs": "qdr:m", "page": 2},
        {"q": "tesla inc", "tbs": "qdr:d"},
    ],
    provider="serper", search_type="patents",
)
for r in results:
    print(r.query, "->", len(r.items), "items")
```

### Scrape (markdown / json)

Serper scraping uses the separate `scrape.serper.dev` host and returns
structured JSON. `response_format="markdown"` requests and extracts markdown
into `content`; the full payload (text/markdown/metadata/jsonld) is always on
`raw`. Ask for markdown explicitly: `llm.scrape_url()` defaults to
`response_format="raw"`, which Serper answers with the full payload
(`page.response_format == "json"`, `page.content` a dict). Markdown is the
default only on the provider's own `serper.scrape()`.

```python
page = await llm.scrape_url("https://example.com/article", provider="serper",
                            response_format="markdown")
print(page.response_format, page.content_char_size)   # "markdown", <n>
md = page.content                                      # extracted markdown
meta = page.raw.get("metadata", {})                    # full payload preserved

# full structured payload instead of extracted markdown
raw = await llm.scrape_url("https://example.com", provider="serper", response_format="json")
```

> Note: Serper exposes no free health/balance endpoint, so
> `provider.health_check()` issues a minimal `/search` (`num=1`) and consumes
> **one credit**.

### Direct provider access (verticals not on the unified API)

```python
serper = llm.get_search_provider("serper")
res = await serper.web_search("nikon z9", search_type="shopping")
batch = await serper.batch_search(["a", "b"], search_type="images")
```

---

## 10. SerpApi (100+ engines, async, archive, free health check)

SerpApi is a real-time **meta-SERP** API: a single `GET /search` endpoint
scrapes 100+ search engines/verticals selected with the `engine` parameter. It
authenticates with an `api_key` **query parameter** (not a header), needs **no
zones**, and exposes a **free** Account API used for health checks.
Capabilities: `web_search`, `batch_search` (client-side fan-out).

### Setup

```bash
pip install "namandu-llmcore[serpapi]"
export SERPAPI_API_KEY="your-serpapi-key"   # SERPAPI_KEY is also honored
```

```toml
# ~/.config/llmcore/config.toml
[search_providers.serpapi]
# api_key via SERPAPI_API_KEY (recommended)
default_engine = "google"     # any SerpApi engine string (not enumerated; see docs)
default_output = "json"       # json | html
# no_cache = false            # force-fetch (cached reads are free); dropped in async mode
# zero_trace = false          # Enterprise ZeroTrace mode
# json_restrictor = "organic_results[].{title,link}"   # trim responses
# poll_interval = 2           # async: seconds between Search-Archive polls
# poll_timeout = 60           # async: max seconds to wait
# max_concurrency = 5         # batch_search fan-out width
```

SerpApi is not adopted as the default on its own, because Semantic Scholar is
also loaded (section 6). Pass `provider="serpapi"`, as the examples below do,
or set `llmcore.default_search_provider = "serpapi"`.

### Web search across engines

The engine/vertical is chosen with `engine`. Cross-provider arguments map onto
SerpApi parameters: `query`→the engine's query param (`q`/`query`/`p`/`text`/
`search_query`/`term`/`_nkw`/`find_desc`), `count`→`num` (best-effort — the
standard `google` web engine ignores it, use `start`), `country`→`gl`,
`language`→`hl`, `device`→`device`. Any other SerpApi parameter (e.g.
`location`, `uule`, `lat`/`lon`, `google_domain`, `tbm`, `tbs`, `safe`, `start`,
`no_cache`, `output`, `json_restrictor`) is passed through verbatim.

```python
# standard Google web search
res = await llm.web_search("apple inc", provider="serpapi", count=10, country="us", language="en")
for it in res.items:
    print(it.position, it.title, it.url)

# Google News
news = await llm.web_search("apple inc", provider="serpapi", engine="google_news")

# Bing, mobile, geolocated
bing = await llm.web_search("coffee", provider="serpapi", engine="bing",
                            device="mobile", location="Austin, TX")

# Google Scholar, paginated (this engine DOES honor num)
scholar = await llm.web_search("graph neural networks", provider="serpapi",
                               engine="google_scholar", num=20, start=20)
```

The full SerpApi payload — `knowledge_graph`, `answer_box`, `related_questions`,
`local_results`, `serpapi_pagination`, and every engine-specific block — is
preserved verbatim on `res.raw`; normalized `items` carry
title/url/snippet/position (resolved from the engine's primary result array:
`organic_results`, `news_results`, `images_results`, `shopping_results`, …):

```python
kg  = res.raw.get("knowledge_graph", {})
nxt = res.raw.get("serpapi_pagination", {}).get("next")
```

### Async (submit + poll the Search Archive)

`mode="async"` submits the search (`async=true`), extracts
`search_metadata.id`, then polls `GET /searches/{id}` until the status is
`Success`/`Error`. (`async` and `no_cache` are mutually exclusive; `no_cache`
is dropped automatically.)

```python
res = await llm.web_search("apple inc", provider="serpapi", mode="async")
```

### Batched queries (client-side fan-out)

SerpApi has **no** server-side batch endpoint, so `batch_web_search` issues
concurrent requests bounded by `max_concurrency` and returns one
`WebSearchResult` per input, in order. Each query consumes one credit.

```python
# strings (inherit count/country/language; engine via search_type)
results = await llm.batch_web_search(
    ["apple inc", "tesla inc", "google inc"],
    provider="serpapi", country="us", search_type="google_news",
)

# ready SerpApi parameter dicts (full per-query control, mixed engines)
results = await llm.batch_web_search(
    [
        {"engine": "google", "q": "apple inc", "tbm": "nws"},
        {"engine": "google_scholar", "q": "diffusion models", "num": 20},
    ],
    provider="serpapi",
)
for r in results:
    print(r.query, "->", len(r.items), "items")
```

### Direct provider access (archive, account, locations, raw search)

```python
serpapi = llm.get_search_provider("serpapi")

# Faithful low-level pass-through (engine-agnostic; mirrors the official SDK)
res = await serpapi.search({"engine": "google_jobs", "q": "python developer", "location": "Remote"})

# Re-fetch a past search by id (cached archive reads are free)
again = await serpapi.search_archive("64e9...id...")

# Plan / quota (FREE — does not consume a credit)
acct = await serpapi.account()
print(acct["plan_name"], acct["total_searches_left"])

# Canonical locations for the `location` parameter
locs = await serpapi.locations(q="Austin", limit=3)
```

> Note: unlike Serper, SerpApi exposes a **free** `/account.json` endpoint, so
> `provider.health_check()` consumes **zero** credits.

---

## 11. Semantic Scholar (academic papers; **no API key required**)

[Semantic Scholar](https://www.semanticscholar.org/product/api) is a free,
AI‑powered academic search engine over 200M+ papers. The provider wraps the
**Academic Graph**, **Recommendations**, and **Datasets** APIs. It advertises
`web_search` and `batch_search`; the recommendations/datasets/paper‑graph
endpoints are exposed as provider‑specific methods.

The S2 **API key is optional** — the provider works keyless against the shared
public pool (rate‑limited; a few thousand requests per 5 minutes shared across
all anonymous clients). Set `SEMANTIC_SCHOLAR_API_KEY` for a dedicated limit.

### Setup

```toml
# ~/.config/llmcore/config.toml
[search_providers.semanticscholar]
# api_key via SEMANTIC_SCHOLAR_API_KEY (OPTIONAL; S2_API_KEY also honored)
# default_search_type = "relevance"   # relevance | bulk | match | snippet
# default_fields = "title,abstract,url,venue,year,authors,citationCount,externalIds,openAccessPdf"
# timeout = 30
# max_retries = 3                      # S2 requires exponential backoff (applied automatically)
# max_concurrency = 1                  # batch_search fan-out; raise only with a key
# min_request_interval = 0             # optional request spacing (seconds); 1 ≈ 1 RPS
```

> The packaged `default_config.toml` ships this section **enabled**, so
> `semanticscholar` is loaded on every `LLMCore.create()` without a key. When
> no other search provider is configured it is also the default (section 6).

### Paper search (relevance / bulk / match / snippet)

```python
s2 = llm.get_search_provider("semanticscholar")

# relevance search (default) — rich filters pass straight through
res = await llm.web_search(
    "graph neural networks", provider="semanticscholar", count=20,
    year="2018-2024", fieldsOfStudy="Computer Science", openAccessPdf=True,
)
for item in res.items:
    print(item.title, "—", item.url)        # item.description = abstract or TLDR
print("approx total:", res.total_results)

# bulk search (large result sets; paginate via the continuation token)
page1 = await llm.web_search("transformers", provider="semanticscholar",
                             search_type="bulk", count=1000, sort="citationCount:desc")
token = page1.raw.get("token")              # feed back as token=... for the next page

# title match — resolve a free-text title/citation to one canonical paper
match = await s2.paper_match("Attention is all you need")

# snippet search — text passages ideal for RAG grounding (item.description = passage)
snips = await s2.snippet_search("retrieval augmented generation", limit=10)
```

`count` maps to S2's `limit` (clamped per endpoint: 100 relevance, 1000
bulk/snippet, 1 match). `country` / `language` / `device` / `engine` / `mode`
are accepted for cross‑provider compatibility but ignored (academic search is
not geolocated and is always synchronous).

### Paper & citation graph, authors, autocomplete

```python
paper   = await s2.paper("ARXIV:1706.03762", fields="title,abstract,tldr,citationCount")
papers  = await s2.paper_batch(["DOI:10.1038/nature14539", "CorpusId:215416146"])  # ≤500 ids
citing  = await s2.paper_citations(paper["paperId"], limit=100)   # items ← citingPaper
refs    = await s2.paper_references(paper["paperId"], limit=100)  # items ← citedPaper
authors = await s2.paper_authors(paper["paperId"])

who     = await s2.author("1741101", fields="name,affiliations,hIndex,paperCount")
hits    = await s2.author_search("Yoshua Bengio")
byauth  = await s2.author_papers("1741101", limit=50)
sugg    = await s2.autocomplete("attention is all")   # [{id, title, authorsYear}, ...]
```

### Recommendations

```python
# from a single seed paper (pool: "recent" | "all-cs")
recs = await s2.recommend_papers("ARXIV:1706.03762", limit=20, pool="recent")

# from positive/negative example lists
recs = await s2.recommend_from_examples(
    positive_paper_ids=["CorpusId:215416146", "ARXIV:1810.04805"],
    negative_paper_ids=["ARXIV:1805.02262"], limit=20,
)
```

### Datasets (bulk‑corpus download links)

```python
releases = await s2.list_releases()                      # ["2023-03-14", ...]
release  = await s2.get_release("latest")                # {release_id, README, datasets:[...]}
abstracts = await s2.get_dataset("abstracts")            # {name, README, files:[presigned URLs]}
diffs    = await s2.get_dataset_diffs("2023-08-01", "latest", "papers")
```

> The Datasets API returns pre‑signed S3 URLs for full‑corpus partitions (e.g.
> "100M records in 30 × 1.8 GB files"); these helpers return that metadata/links,
> they do not stream records in‑process. For local querying at higher throughput
> than the API allows, download the partitions and load them yourself.

### Connectivity check

```python
ok = await s2.health_check()   # tiny autocomplete probe; True ⇒ reachable
```

---

## 12. SearXNG (self-hosted metasearch; **no API key**)

SearXNG is a metasearch engine you host yourself. The provider sends one `GET`
to your instance's search URL with `format=json` and normalizes the answer. It
sends no credentials, ignores proxy environment variables, follows no
redirects and reads the response under a byte cap. Capabilities: `web_search`
only.

### Setup

```bash
pip install "namandu-llmcore[searxng]"     # pulls httpx; the provider needs nothing else
```

The instance must have JSON output enabled: `json` listed under
`search.formats` in SearXNG's own `settings.yml`.

```toml
# ~/.config/llmcore/config.toml
[llmcore]
default_search_provider = "local_search"

[search_providers.local_search]
type = "searxng"
endpoint = "http://127.0.0.1:8080/search"   # REQUIRED: the instance's search URL
# timeout = 20                  # seconds for the whole request
# max_response_bytes = 1048576  # largest response body accepted
# retain_raw = false            # true keeps the decoded JSON on res.raw
```

| Key | Default | Accepted values |
|---|---|---|
| `endpoint` | none, required | an absolute `http://` or `https://` URL with no `user:password@`, query string, fragment, whitespace or backslash |
| `timeout` | `20` | a positive, finite integer or float, in seconds; a string or boolean is rejected |
| `max_response_bytes` | `1048576` | an integer of 1 or more |
| `retain_raw` | `false` | `true` or `false` |

There is no API key. The section has to be in a config file or in
`config_overrides`: environment variables cannot create it, and the endpoint
cannot be changed per call. A section named `[search_providers.searxng]` needs
no `type`. A section with an invalid value is skipped with a WARNING, for
example `Search provider 'local_search' not configured: SearXNG requires an
HTTP(S) endpoint without credentials, query or fragment.`, and asking for that
instance raises `ConfigError`.

SearXNG is not adopted as the default on its own (section 6). Keep the
`default_search_provider` line above, or pass `provider="local_search"`.

### Web search

The output below comes from a mocked endpoint that answered with five rows:
three distinct pages (the last with `content` set to `null`), a duplicate of
the first that differed only in its `#fragment`, and an `ftp://` URL.

```python
res = await llm.web_search("self-hosted metasearch", count=5)
print(res.provider, res.engine, res.total_results, res.raw)
for item in res.items:
    print(item.position, item.title, item.url, "|", item.description or "-")
```

```text
local_search searxng 3 None
1 SearXNG documentation https://docs.searxng.org/ | SearXNG is a free internet metasearch engine.
2 searxng/searxng https://github.com/searxng/searxng | Privacy-respecting metasearch engine.
3 SearXNG - Wikipedia https://en.wikipedia.org/wiki/SearXNG | -
```

What the provider does with the answer:

- `items` come from the response's `results`, in order. Each row's `url`,
  `title` and `content` become `item.url`, `item.title` and
  `item.description`, with surrounding whitespace removed; a missing `title`
  or `content` becomes `""`. A row is dropped when its `url` is not a
  credential-free `http(s)` URL, or repeats an earlier one once the fragment
  is ignored. `count` cuts the list on the client.
- `res.provider` is the instance name. `res.engine` is the `engine=` you
  passed, else `"searxng"`.
- `res.total_results` is the response's `number_of_results` when that is an
  integer not smaller than the number of items, else `None`.
- `res.raw` is `None` unless `retain_raw = true`.
- `res.success` is always `True`: this provider raises instead of returning
  `success=False`.

Options:

```python
res = await llm.web_search(
    "llmcore", provider="local_search", count=3,
    language="pt",                 # sent as language (default "en")
    engine="duckduckgo,brave",     # sent as engines
    categories="general", time_range="month", safesearch=1, pageno=2,
)
print(res.engine)
```

```text
duckduckgo,brave
```

| Argument | Sent as | Notes |
|---|---|---|
| `query` | `q` | stripped; an empty query or a `count` below 1 raises `ValueError` |
| `language` | `language` | default `"en"` |
| `engine` | `engines` | optional; passed as given |
| `categories`, `time_range`, `safesearch`, `pageno` | the same name | each a non-empty string or a non-negative integer |
| `country`, `device`, `mode` | not supported | anything other than `country=None`, `device="desktop"` and `mode="sync"` raises `SearchProviderError` |
| any other keyword | not supported | raises `SearchProviderError` |

### What SearXNG does not support

`llm.batch_web_search`, `llm.scrape_url`, `llm.discover`, `llm.list_datasets`,
`llm.get_dataset_metadata` and `llm.dataset_search` raise
`NotImplementedError` for this provider, with a message such as `Search
provider 'searxng' does not support URL scraping.` There is no async mode and
no geolocation.

`provider.health_check()` always returns `False`, because the provider
implements no probe. Run a search to test the endpoint.

### Direct provider access

```python
searx = llm.get_search_provider("local_search")
print(searx.get_name(), sorted(searx.get_capabilities()), searx.supports("scrape"))
print(searx.disclosure_origin)             # scheme, host and port of the endpoint
print(len(searx.endpoint_fingerprint))     # SHA-256 hex digest of the endpoint URL
```

```text
searxng ['web_search'] False
http://127.0.0.1:8080
64
```

The research client uses the same instance when `[research] search_provider`
holds its section name (`"local_search"` here); see
[Research_usage.md](Research_usage.md).

### Errors

```python
from llmcore import SearchProviderError

try:
    res = await llm.web_search("q", country="DE")
except SearchProviderError as e:
    print(e)
    print(e.status_code)
```

```text
Error with search provider 'local_search': SearXNG supports synchronous search without a country or device override.
None
```

Every failure is a `SearchProviderError` whose text is `Error with search
provider '<instance>': <message>`. The message never contains the query, the
endpoint or the response body. `e.status_code` is set only for an HTTP
rejection, which also appends ` (HTTP <status>)` to the text.

| Message | Cause |
|---|---|
| `SearXNG rejected the JSON search request.` | any answer that is not 2xx; `e.status_code` holds the status. A redirect counts, because redirects are not followed |
| `SearXNG returned invalid JSON. Enable the JSON output format.` | the body is not JSON, for example an HTML page |
| `SearXNG returned an invalid search result.` | JSON that has no `results` list |
| `SearXNG returned no items and reported unresponsive engines.` | no usable row and a non-empty `unresponsive_engines`. No rows without that is a normal answer with `items == []` |
| `SearXNG search transport failed.` | connection refused and other transport faults |
| `SearXNG search deadline expired.` | `timeout` seconds passed |
| `SearXNG response exceeds max_response_bytes.` | the body is larger than the cap |
| `SearXNG returned an unsupported content encoding.` | a compressed answer; the provider asks for `Accept-Encoding: identity` |
| `SearXNG supports synchronous search without a country or device override.` | `country`, `device` or `mode` was given |
| `Use SearXNG options categories, pageno, time_range or safesearch.` | an unknown keyword |
| `SearXNG options must be nonempty strings or non-negative integers.` | a bad option value, such as a list or a boolean |
| `SearXNG language must be a nonempty string.`, `SearXNG engine must be a nonempty string.` | an empty `language` or `engine` |

---

## 13. Validation / how to verify it works

1. **Offline (no account):** run the unit tests — they intercept all HTTP with
   `respx` and assert exact endpoints/payloads:
   ```bash
   pip install "namandu-llmcore[test,brightdata,serper,serpapi,semanticscholar,searxng]"
   pytest tests/search/ -q
   ```
2. **Credential/connectivity smoke test:**
   ```python
   llm = await LLMCore.create()
   ok = await llm.get_search_provider().health_check()   # True ⇒ token valid & reachable
   ```
   This does not work for SearXNG, whose `health_check()` always returns
   `False`; run a search instead.
3. **End‑to‑end:** run `examples/brightdata_search_example.py` (with
   `BRIGHTDATA_API_TOKEN` + zone env vars), `examples/serper_search_example.py`
   (with `SERPER_API_KEY`), `examples/serpapi_search_example.py` (with
   `SERPAPI_API_KEY`), or `examples/semanticscholar_search_example.py` (which
   runs **without** a key — `SEMANTIC_SCHOLAR_API_KEY` is optional). There is
   no SearXNG example script; its tests are
   `tests/search/test_searxng_provider.py`.
4. **Config wizard:** the confy‑curator schema exposes "Search Provider: Bright
   Data", "Search Provider: Serper.dev", "Search Provider: SerpApi" and "Search
   Provider: Semantic Scholar" sections for guided setup. It has no SearXNG
   section.

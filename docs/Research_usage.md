# Research — usage guide

`llmcore.research` collects web sources and keeps proof of what they said. It
sends search queries to a search service you configure, downloads public pages
with anonymous HTTP `GET` requests, stores each response body with its SHA-256
hash, extracts the text, and checks that a quotation is present, character for
character, in a stored page. Jobs, attempts and results are saved in SQLite
files, so a collection run can be paused, resumed and audited.

Use it when a program or an agent must cite web sources and each citation has
to stay checkable against the bytes that were fetched. It calls no language
model: nothing in it summarises, ranks or judges text.

**It does nothing until you call it.** Importing `llmcore` does not start it,
and the `LLMCore` facade has no research methods. Fetching needs no
configuration and no API key. Search stays off until `[research]` names a
search provider.

> **Run against llmcore 0.53.0 on 2026-12-08, with Python 3.13.** The quick
> start fetched the live `https://example.com/` once, and the command-line
> examples read the store it left. The other examples ran offline with the
> in-memory site from section 3, and the search example with a stub in place
> of the SearXNG endpoint. All output shown is real output.

---

## Contents

- [1. Main objects and imports](#1-main-objects-and-imports)
- [2. Quick start](#2-quick-start)
- [3. Fetch one URL](#3-fetch-one-url)
- [4. Jobs](#4-jobs)
- [5. Searching](#5-searching)
- [6. Evidence: passages and anchors](#6-evidence-passages-and-anchors)
- [7. Claims and the report](#7-claims-and-the-report)
- [8. The ledger and the store](#8-the-ledger-and-the-store)
- [9. Fetch policy and safety](#9-fetch-policy-and-safety)
- [10. Configuration](#10-configuration)
- [11. Command line](#11-command-line)
- [12. Errors](#12-errors)
- [13. Limits and what it does not claim](#13-limits-and-what-it-does-not-claim)

---

## 1. Main objects and imports

| Term | Class | What it is |
|---|---|---|
| store | — | A directory with two SQLite files: fetched bodies and extracted text in one, jobs and their history in the other |
| client | `ResearchClient` | The entry point. It opens one store and offers every operation in this guide |
| task | `TaskSpec` | One unit of work: `TaskSpec("fetch", url)` or `TaskSpec("search", query)` |
| job | — | A saved list of tasks with a status, named by a `job_id` |
| snapshot | `Snapshot` | The record of one successful fetch: URLs, time, a few headers, the body hash. The body is stored with it |
| extraction | `Extraction`, `ExtractedPage` | The plain text derived from one snapshot body |
| anchor | `PassageAnchor` | An exact quotation located in an extraction by character offsets |
| lead | — | A search result (URL, title, snippet). A lead is not evidence until its URL has been fetched |
| claim | `ClaimDraft`, `ClaimCheck` | A statement about an entity with the anchors offered as evidence, and the result of checking it |
| entity binding | `EntityBinding` | Anchors showing that a source is about the entity a claim names |
| event | `LedgerEvent` | One row of a job's history. Events are hash-chained |
| ledger | `ResearchLedger` | The job database, reached as `client.ledger` |
| fetch policy | `FetchPolicy` | The limits every fetch obeys (section 9) |

A `job_id` is a random 32-character hex string. A `snapshot_id`, an
`extraction_id` and a `claim_id` are 64-character SHA-256 hex strings computed
from the record's content.

### Import paths

| Import from | Names |
|---|---|
| `llmcore.research` | `ResearchClient`, `SourceEvidence`, `FetchBroker`, `FetchPolicy`, `FetchRequest`, `TaskSpec`, `SearchBinding`, `Snapshot`, `Extraction`, `PassageAnchor`, `SnapshotStore`, `StoredSnapshot`, `ClaimDraft`, `EntityBinding`, `ClaimCheck` |
| `llmcore.research.errors` | `ResearchError`, `URLNotPermitted`, `RetrievalError`, `DeadlineExceeded`, `RobotsDisallowed`, `AccessGated`, `ResearchIntegrityError`, `UnsupportedContentError`, `SearchRouteNotPermitted` |
| `llmcore.research.ledger` | `ResearchLedger`, `LedgerEvent`, `JobStateError`, `LeaseLostError` |
| `llmcore.research.claims` | `ClaimIssue`, `IssueCode`, `check_claim` |
| `llmcore.research.evidence` | `ExtractedPage`, `extract_document`, `find_in_page`, `make_anchor`, `verify_anchor` |
| `llmcore.research.transport` | `Transport`, `TransportRequest`, `TransportResponse`, `AiohttpTransport` |
| `llmcore.research.policy` | `public_url` |

The first row is everything `llmcore.research` exports. The exception classes
are not re-exported from it.

### Install

```bash
pip install namandu-llmcore               # fetching, extraction, claims, the command line
pip install "namandu-llmcore[searxng]"    # adds httpx, needed for a SearXNG search provider
pip install "namandu-llmcore[serper]"     # adds httpx, needed for the Serper search provider
```

### `ResearchClient` at a glance

| Call | Returns | Purpose |
|---|---|---|
| `ResearchClient(directory, **options)` | client | Open the store in `directory`, creating it if missing. Options: section 10 |
| `ResearchClient.from_config(directory, config, *, transport=None)` | client | Build a client from the `[research]` section of a configuration mapping |
| `client.create_job(tasks, *, task_limit=None, search_result_limit=None)` | `str` | Save a job and return its `job_id`. Sends nothing. Not a coroutine |
| `await client.run(job_id)` | status string | Run every task of the job that can run now |
| `await client.cancel(job_id)` | `None` | Cancel a job and stop its tasks in flight |
| `await client.search(query, *, result_limit=None)` | `dict` | Run one search and return its leads. Fetches no page |
| `await client.fetch(request)` | `SourceEvidence` | Fetch one URL outside any job |
| `await client.read_passage(snapshot_id, extraction_id, start, end)` | `PassageAnchor` | Make the anchor for a character range |
| `await client.find_in_snapshot(snapshot_id, extraction_id, quote)` | `list[PassageAnchor]` | Find every occurrence of a quotation |
| `await client.verify_citation(anchor)` | `bool` | Check an anchor against the stored bytes |
| `await client.propose_claim(job_id, draft, entity)` | `(claim_id, ClaimCheck)` | Check a claim and record the result in the job |
| `await client.report(job_id)` | `dict` | Sources, claims, failures, disclosures and usage of a job |
| `client.admission_fingerprint()` | `str` | A hash of the store path, the fetch policy, the search route and the limits (section 10) |
| `await client.aclose()` | `None` | Close the search providers. Needed only when search is configured |

Three attributes are public: `client.ledger` (a `ResearchLedger`; its methods
are plain functions), `client.store` (a `SnapshotStore`; its methods are
coroutines) and `client.fetch_policy` (a `FetchPolicy`).

---

## 2. Quick start

Fetch one page as a job, read its text, find a quotation and verify it.

```python
import asyncio
from pathlib import Path

from llmcore.research import ResearchClient, TaskSpec


async def main() -> None:
    client = ResearchClient(Path("research-store"))

    job_id = client.create_job((TaskSpec("fetch", "https://example.com/"),))
    print("job", job_id, await client.run(job_id))

    source = (await client.report(job_id))["sources"][0]
    snapshot_id, extraction_id = source["snapshot_id"], source["extraction_id"]
    print("snapshot", snapshot_id)
    print("extraction", extraction_id)

    page = await client.store.get_extraction(snapshot_id, extraction_id)
    print(page.text)

    for anchor in await client.find_in_snapshot(snapshot_id, extraction_id, "Example Domain"):
        verified = await client.verify_citation(anchor)
        print(anchor.text_start, anchor.text_end, repr(anchor.exact), verified)


asyncio.run(main())
```

```text
job 25f41d65fe0b4498a1bc42d51f0e6ea0 completed
snapshot 2f152eee108b8f484aab837347c9284052a44cc7db463a9880a6707e42dc0327
extraction dbca9bcccee4e6053f31c88ff240253b8be8953a0a7de6999b35c77d3675d75d
Example Domain
This domain is for use in documentation examples without needing permission. This is not a service; avoid relying on it for testing and monitoring purposes.
0 14 'Example Domain' True
```

What happened:

- The client created `research-store/` in the working directory.
- `run()` sent two requests: `https://example.com/robots.txt` (the host has
  none), then the page. Requests to one host are spaced one second apart by
  default, so a first fetch from a host takes at least a second.
- The body and its hash were stored as a snapshot. The visible text of the
  HTML was stored as an extraction: the page title, then its one paragraph.
- `find_in_snapshot` returned an anchor for characters 0 to 14, and
  `verify_citation` confirmed it against the stored bytes.

Your run prints different IDs, and whatever text the page serves that day.
Running the script again creates a second job and fetches the page again:
nothing is reused between jobs.

---

## 3. Fetch one URL

```python
evidence = await client.fetch(FetchRequest(url, max_bytes=None, deadline_s=None))
```

`fetch()` downloads one URL under the fetch policy and returns a
`SourceEvidence` with three fields:

| Field | Type | Meaning |
|---|---|---|
| `snapshot` | `Snapshot` | What was fetched |
| `extraction` | `ExtractedPage` or `None` | The extracted text, or `None` when the content cannot be turned into text |
| `extraction_issue` | `str` or `None` | Why `extraction` is `None` |

The snapshot and the extraction are saved in the store, but they belong to no
job: `fetch()` writes no event, and a snapshot fetched this way cannot back a
claim (section 7). Use a job when you need either. `fetch()` raises its errors
directly (section 12).

`max_bytes` and `deadline_s` can only lower the policy's limits for this one
request. A value above the policy's, or not positive, raises `ValueError`.

### An offline site for examples

A client takes a `transport=` argument that replaces the network. The examples
in sections 3 to 9 use this one, so they run with no connection. Save it as
`canned_site.py`:

```python
"""An in-memory site for running llmcore.research without the network."""

from llmcore.research.transport import TransportRequest, TransportResponse

PAGES = {
    "/guide": ("text/markdown", b"# Widget guide\nThe default concurrency is four.\n"),
    "/faq": (
        "text/html; charset=utf-8",
        b"<html><head><title>Widget FAQ</title><script>track()</script></head>"
        b"<body><h1>Widget FAQ</h1><p>Retries are <b>off</b> by default.</p>"
        b"<p hidden>draft note</p></body></html>",
    ),
    "/manual.pdf": ("application/pdf", b"%PDF-1.7\n"),
}


class CannedSite:
    """Serve fixed pages. Implements llmcore.research.transport.Transport."""

    def __init__(self, pages=PAGES, robots: bytes | None = None):
        self.pages, self.robots = pages, robots

    async def resolve(self, hostname: str, port: int) -> tuple[str, ...]:
        return ("93.184.216.34",)  # must be public; private addresses are refused

    async def request(self, request: TransportRequest) -> TransportResponse:
        path = request.url.path
        if path == "/robots.txt":
            if self.robots is None:
                return TransportResponse(404, ())
            return TransportResponse(200, (), self.robots)
        if path not in self.pages:
            return TransportResponse(404, ())
        content_type, body = self.pages[path]
        return TransportResponse(
            200,
            (("Content-Type", content_type),),
            body[: request.max_bytes],
            truncated=len(body) > request.max_bytes,
        )
```

Then:

```python
import asyncio
from pathlib import Path

from canned_site import CannedSite
from llmcore.research import FetchPolicy, FetchRequest, ResearchClient


async def main() -> None:
    client = ResearchClient(
        Path("offline-store"),
        fetch_policy=FetchPolicy(min_origin_interval_s=0),
        transport=CannedSite(),
    )

    evidence = await client.fetch(FetchRequest("https://docs.example.org/faq"))
    snap = evidence.snapshot
    print(snap.status, snap.content_type, snap.declared_charset, snap.body_len)
    print(snap.robots, snap.tier, snap.fetcher_id, snap.retention)
    page = evidence.extraction
    print(page.extraction.extractor, page.extraction.byte_mapping, page.limitations)
    print(repr(page.text))

    pdf = await client.fetch(FetchRequest("https://docs.example.org/manual.pdf"))
    print(pdf.snapshot.content_type, pdf.extraction, pdf.extraction_issue)

    short = await client.fetch(
        FetchRequest("https://docs.example.org/guide", max_bytes=14)
    )
    print(short.snapshot.truncated, repr(short.extraction.text))
    print(short.extraction.limitations)


asyncio.run(main())
```

```text
200 text/html utf-8 172
no_robots T1_host_bytes host_direct durable
llmcore.research.html unavailable ('markup_extracted',)
'Widget FAQ\nWidget FAQ\nRetries are off by default.'
application/pdf None content type is not supported for extraction
True '# Widget guide'
('source_truncated',)
```

The HTML page lost its script and its hidden paragraph, and kept its title and
its visible text. The PDF was stored as a snapshot with no extraction. The
third fetch was cut at 14 bytes and says so in two places.

`min_origin_interval_s=0` removes the one-second spacing between requests to a
host. It is set here only because the site is in memory.

### What a snapshot records

| Field | Type | Meaning |
|---|---|---|
| `snapshot_id` | `str` | SHA-256 over all the other fields. Two fetches of one URL get different IDs, because `fetched_at` differs |
| `requested_url` | `str` | The URL asked for, with the fragment removed and the host in lower case |
| `final_url` | `str` | The URL that answered, after redirects |
| `redirect_chain` | `tuple[str, ...]` | Each redirect target in order. Empty when there was no redirect |
| `status` | `int` | Always `200`: no other response is stored |
| `fetched_at` | `datetime` | When the response was read, in UTC |
| `content_type` | `str` | The media type from `Content-Type`, in lower case, without parameters. `application/octet-stream` when the header is missing. `text/plain` when its value is not a valid media type |
| `declared_charset` | `str` or `None` | The `charset` parameter of `Content-Type` |
| `etag`, `last_modified` | `str` or `None` | Those response headers, as received |
| `body_sha256`, `body_len` | `str`, `int` | Hash and length of the stored body, after gzip decoding and after any cut |
| `truncated` | `bool` | The body was longer than the size limit and was cut |
| `tier` | `str` | `"T1_host_bytes"` on every snapshot this subsystem creates |
| `fetcher_id` | `str` | `"host_direct"` on every snapshot this subsystem creates |
| `robots` | `str` | `"allowed"` (robots.txt permits the path), `"no_robots"` (the host has no robots.txt) or `"override"` (the host is in `robots_overrides`). After redirects: `"override"` if any host on the way was overridden, else `"allowed"` if any had a robots.txt |
| `retention` | `str` | `"durable"` when saved in a store, `"ephemeral"` when a `FetchBroker` has no store |

### How text is extracted

| `content_type` | Result |
|---|---|
| `text/plain`, `text/markdown`, `text/x-markdown`, `application/json`, `application/xml`, `text/xml` | The body as text, unparsed. Extractor `llmcore.research.text` |
| `text/html`, `application/xhtml+xml` | The visible text. Extractor `llmcore.research.html` |
| anything else | No extraction. The snapshot is still stored |

- **HTML.** `script`, `style`, `noscript` and `template` elements, comments,
  and elements with the `hidden` attribute or an inline `display:none` or
  `visibility:hidden` style are left out. If such an element is never closed,
  the rest of the page is left out too. Block elements become line breaks,
  runs of whitespace become one space and empty lines are dropped, so the
  layout of `<pre>` is not kept. The `<title>` text is included. No script
  runs and nothing else is loaded.
- **Character set.** Taken from the `charset` parameter of `Content-Type`, and
  UTF-8 when there is none. Accepted labels: `utf-8`, `utf8`, `us-ascii`,
  `ascii`, `iso-8859-1`, `latin1`, `latin-1`, `windows-1252`, `cp1252`. Any
  other declared charset gives no extraction. A `<meta charset>` tag in the
  page is not read. Bytes that do not decode become U+FFFD.
- **Normal form.** The text is Unicode NFC with `\n` line ends. All offsets in
  this guide count Unicode code points in that text.
- **Size.** A body over 25 MiB is not extracted.

`ExtractedPage` has three fields: `extraction` (an `Extraction` record with
`extraction_id`, `snapshot_id`, `extractor`, `extractor_version`,
`text_sha256`, `text_len` and `byte_mapping`), `text` and `limitations`.

`limitations` is a tuple of the ways the text differs from the bytes:

| Value | Meaning |
|---|---|
| `source_truncated` | The body was cut at the size limit |
| `incomplete_utf8_tail_dropped` | The cut fell inside a UTF-8 character, and the partial character was dropped |
| `bom_removed` | A UTF-8 byte order mark was removed |
| `decode_replacement` | Some bytes did not decode and were replaced |
| `newlines_normalized` | CR or CRLF line ends were changed to LF |
| `unicode_normalized` | NFC normalization changed the text |
| `markup_extracted` | HTML was reduced to its visible text |

`byte_mapping` is `"utf8_identity"` when the text, encoded as UTF-8, is exactly
the stored bytes, or those bytes less a partial character dropped at a cut.
Only then do anchors carry byte offsets. In every other case it is
`"unavailable"`: always for HTML, and for text that needed a BOM removed, a
replacement, or a change of line ends or normal form.

`extractor_version` is `1+ucd` followed by the Unicode database version of the
running Python, for example `1+ucd15.1.0` on Python 3.13.

### Custom transports

`transport=` accepts any object with these two coroutine methods:

```python
async def resolve(self, hostname: str, port: int) -> tuple[str, ...]: ...
async def request(self, request: TransportRequest) -> TransportResponse: ...
```

- `resolve` returns IP addresses as strings. The fetch is refused if any of
  them is not a public address.
- `request` receives `TransportRequest(url, addresses, max_bytes)`: a
  `yarl.URL`, the checked addresses, and the body limit. It returns
  `TransportResponse(status, headers, body=b"", truncated=False)`, where
  `headers` is a tuple of `(name, value)` pairs.
- It must not follow redirects. Return the 3xx response with its `Location`
  header.
- It must return at most `max_bytes` of body and set `truncated=True` when it
  cut. A longer body raises `RetrievalError`.

With a custom transport the client still applies the URL rules, the address
check, robots.txt, redirects, per-host spacing and `deadline_s`. The settings
`connect_timeout_s`, `read_timeout_s`, `max_wire_bytes` and `max_header_bytes`,
the sending of `user_agent` and the decoding of gzip bodies are the work of
the default transport, `AiohttpTransport`. A custom transport that needs them
must do them itself.

### `FetchBroker`: fetching without a client

`FetchBroker` is the part of the client that fetches. Use it alone when you
want the bytes and no extraction, no job and, optionally, no store.

```python
FetchBroker(policy=None, *, transport=None, store=None, clock=None)
await broker.fetch(request, *, effect_id=None)   # -> StoredSnapshot
```

- `fetch` returns `StoredSnapshot(snapshot, body)`.
- With no `store`, nothing is written and `snapshot.retention` is
  `"ephemeral"`.
- `effect_id` needs a store. If the store already holds a snapshot saved under
  that ID, it is returned and no request is sent. Jobs use it, with the value
  `"<job_id>:<task ordinal>"`, so that a task is never fetched twice.
- `clock` is a function returning a timezone-aware `datetime`, used for
  `fetched_at`.

Section 9 has a runnable example.

---

## 4. Jobs

A job is a list of tasks saved in the ledger. A task is
`TaskSpec("fetch", url)` or `TaskSpec("search", query)`; any other kind, or a
blank input, raises `ValueError`.

The blocks in this section and in sections 6, 7 and 8 are one script, shown in
pieces. Each piece continues inside the same `main()`. It needs
`canned_site.py` from section 3.

```python
import asyncio
from dataclasses import replace
from pathlib import Path

from canned_site import CannedSite
from llmcore.research import (
    ClaimDraft,
    EntityBinding,
    FetchPolicy,
    ResearchClient,
    TaskSpec,
)

SITE = "https://docs.example.org"


async def main() -> None:
    client = ResearchClient(
        Path("offline-store"),
        fetch_policy=FetchPolicy(min_origin_interval_s=0),
        transport=CannedSite(),
    )

    job_id = client.create_job(
        (
            TaskSpec("fetch", f"{SITE}/guide"),
            TaskSpec("fetch", f"{SITE}/guide#limits"),  # duplicate of the first
            TaskSpec("fetch", f"{SITE}/faq"),
        )
    )
    print(client.ledger.status(job_id))
    print(await client.run(job_id))
    report = await client.report(job_id)
    for source in report["sources"]:
        print(source["url"], source["tier"], source["truncated"])
```

```text
running
completed
https://docs.example.org/guide T1_host_bytes False
https://docs.example.org/faq T1_host_bytes False
```

### Creating a job

`client.create_job(tasks, *, task_limit=None, search_result_limit=None)` takes
a tuple of `TaskSpec` and returns the `job_id`. It sends no request.

- Every fetch URL is checked against the fetch policy at once. A URL the policy
  rejects raises `URLNotPermitted`, and no job is saved.
- URLs are stored without their fragment and with the host in lower case.
  Tasks that are then equal are stored once, as in the example.
- `task_limit` caps the number of tasks the job may ever hold, including fetch
  tasks added later from search results. It defaults to the client's
  `task_limit` (40) and cannot exceed it or be smaller than the number of
  tasks given.
- `search_result_limit` caps the results taken from each search in this job.
  It defaults to the client's `search_result_limit` and cannot exceed it.
- A `search` task needs a search provider (section 5). Without one,
  `create_job` raises `SearchRouteNotPermitted`.
- An empty tuple or a limit out of range raises `ValueError`.

A new job has the status `running` before any work is done.

### Running a job

`await client.run(job_id)` works through the tasks until none can run, and
returns the job's status. It runs up to `parallelism` tasks at once (default
4), and never more than `global_concurrency` of the fetch policy.

| Status | Meaning |
|---|---|
| `running` | Tasks remain. `run()` returns this when the remaining tasks are held by another worker, or by one that died, and their lease has not expired |
| `paused` | The job was paused. Attempts in flight finish; no new attempt starts |
| `completed` | Every task succeeded |
| `failed` | Every task finished and at least one failed. The results of the others stay usable |
| `cancelled` | The job was cancelled. Results recorded before that stay |

`completed`, `failed` and `cancelled` are final. `run()` on such a job returns
the status and does nothing else. A failed task is never retried: create a new
job for it.

`run()` does not raise when a fetch or a search fails. It records the
exception class and its message as the task's result and goes on:

```python
    failing = client.create_job((TaskSpec("fetch", f"{SITE}/missing"),))
    print(await client.run(failing))
    print((await client.report(failing))["failures"][0]["outcome"])
```

```text
failed
{'error': 'RetrievalError', 'message': 'Origin did not return a complete representation (HTTP 404)'}
```

### Pausing, resuming, cancelling

```python
    held = client.create_job((TaskSpec("fetch", f"{SITE}/faq"),))
    client.ledger.pause(held)
    print(await client.run(held))  # nothing is sent while paused
    client.ledger.resume(held)
    print(await client.run(held))

    dropped = client.create_job((TaskSpec("fetch", f"{SITE}/faq"),))
    await client.cancel(dropped)
    print(client.ledger.status(dropped))
```

```text
paused
completed
cancelled
```

- `client.ledger.pause(job_id)` stops new attempts.
  `client.ledger.resume(job_id)` only sets the status back to `running`; call
  `run()` to continue.
- `await client.cancel(job_id)` marks every unfinished task cancelled and
  aborts the requests this client has in flight for the job. Workers in
  another process check for cancellation every `cancel_poll_s` (default
  0.5 s) between database operations and abort their own requests when
  the ledger reports cancellation.
- Pausing or resuming a job that is `completed`, `failed` or `cancelled`
  raises `JobStateError`. So does cancelling one that is `completed` or
  `failed`. Cancelling a cancelled job does nothing.

A busy or locked SQLite lease check is retried at the cancellation poll
interval while the last confirmed lease is valid. A successful heartbeat
advances that expiry. Once a worker observes cancellation or expiry, it
stops the active attempt. Each SQLite operation uses the configured busy
timeout. If SQLite is busy when a result is ready to commit, the worker
retries that transaction with the original outcome and lease. It neither
sends a new request nor opens a second budget reservation. The ledger
checks the token and expiry before accepting the result, accounting receipt
and follow-up tasks together.

### A job keeps the policy it was created with

`create_job` saves the client's fetch policy and search settings in the job.
`run()` may be called later by a client with other settings. The job then runs
under the stricter of the two, setting by setting:

- for each numeric limit, the smaller value; for `min_origin_interval_s`, the
  larger;
- `allow_http` only if both allow it;
- `allowed_hosts`: the hosts in both lists. If only one list has entries, that
  list. If both have entries and share none, `run()` raises `JobStateError`;
- `robots_overrides`: only the hosts in both lists;
- `user_agent`: the running client's.

A task whose URL the running client's `allowed_hosts` excludes fails with
`URLNotPermitted`. A job created with search tasks also records its search
provider and endpoint. The running client must be configured with the same
provider name and the same endpoint; otherwise `run()` raises
`SearchRouteNotPermitted` before any request is sent.

### Interrupted runs and several workers

- A worker takes each task under a lease of `lease_s` seconds (default 120)
  and renews it while it works.
- If the process stops in the middle of a task, the task stays leased. `run()`
  returns `running` without touching it until the lease expires. The next
  `run()` after that takes the task again.
- A fetch whose snapshot was already saved when the process stopped is not
  requested again. The saved snapshot becomes the task's result.
- A SearXNG query that was interrupted is sent again. A Serper query is never
  sent twice: the task fails instead (section 5).
- Several processes may call `run()` on one job in one store. A task is held
  by one worker at a time. One client refuses a second `run()` of a job while
  its first is active, with `JobStateError`.
- An exception inside a task that is not a `ResearchError`, a `ConfigError` or
  a `SearchProviderError` leaves `run()` inside an `ExceptionGroup`. The task
  then waits for its lease to expire, as above.

---

## 5. Searching

A `search` task sends its query to one search provider, records the results as
leads, and adds a fetch task for each lead to the same job. Two provider types
are accepted: a [SearXNG](https://docs.searxng.org/) instance you run or
choose, and Serper, which is paid per request. Any other type raises
`SearchRouteNotPermitted`. Providers are declared in
`[search_providers.<name>]`, the same section `llm.web_search()` uses
(see [Search_providers_usage.md](Search_providers_usage.md)).

### With SearXNG

```toml
[research]
search_provider = "local_search"   # the name of the section below
search_result_limit = 5

[search_providers.local_search]
type = "searxng"
endpoint = "http://127.0.0.1:8080/search"
```

| `[search_providers.<name>]` key | Type | Default | Meaning |
|---|---|---|---|
| `type` | string | section name | Must be `"searxng"` |
| `endpoint` | string | required | The instance's search URL, `http` or `https`, with no credentials, query or fragment. The fetch policy does not apply to it, so it may be a local address |
| `timeout` | number | `20` | Seconds allowed for one query. `deadline_s` of the fetch policy also applies, so the smaller of the two wins |
| `max_response_bytes` | integer | `1048576` | Largest response accepted |
| `retain_raw` | boolean | `false` | Keeps the raw response on the provider's result object. Research does not read it |

The instance must have its JSON output format enabled. The request is a `GET`
to the endpoint carrying the query, `format=json` and `language=en`. It
follows no redirect and ignores proxy environment variables.

The same settings as a Python mapping, with a search job and a single search:

```python
import asyncio
from pathlib import Path

from canned_site import CannedSite
from llmcore.research import ResearchClient, TaskSpec

CONFIG = {
    "research": {
        "search_provider": "local_search",
        "search_result_limit": 5,
        "fetch": {"min_origin_interval_s": 0},
    },
    "search_providers": {
        "local_search": {"type": "searxng", "endpoint": "http://127.0.0.1:8080/search"},
    },
}


async def main() -> None:
    client = ResearchClient.from_config(
        Path("offline-store"), CONFIG, transport=CannedSite()
    )
    try:
        job_id = client.create_job((TaskSpec("search", "widget concurrency"),))
        print(await client.run(job_id))
        report = await client.report(job_id)
        print([source["url"] for source in report["sources"]])
        print(report["disclosures"])

        leads = await client.search("widget retries", result_limit=1)
        print(leads)
    finally:
        await client.aclose()


asyncio.run(main())
```

```text
completed
['https://docs.example.org/guide', 'https://docs.example.org/faq']
[{'attempt_id': '4bed1d7a260742bda2e3ad5cceb75a8d', 'operation': 'query', 'ordinal': 0, 'origin': 'http://127.0.0.1:8080', 'provider': 'local_search', 'route': 'operator_configured_searxng'}]
{'job_id': '2466cb347d47445488fef035595a965a', 'job_status': 'completed', 'hits': [{'snippet': 'Concurrency and limits', 'title': 'Widget guide', 'url': 'https://docs.example.org/guide'}], 'provenance': 'search_leads', 'provider': 'local_search'}
```

For this run the endpoint was a stub that answered every query with three
results: `https://docs.example.org/guide`,
`https://docs.example.org/faq#retries` and `https://10.0.0.5/internal`. The
pages came from `canned_site.py`.

What a search task does, in order:

1. It records a `disclosure.recorded` event naming the provider, the origin of
   its endpoint and the route (`operator_configured_searxng` or
   `metered_serper`). This happens before the query leaves the machine.
2. It sends the query and keeps at most `search_result_limit` results.
3. It checks each result URL against the fetch policy. A URL the policy rejects
   is dropped and not recorded: the third result above is an IP address.
4. The URLs that remain are the task's `hits`, each with `url`, `title` and
   `snippet`. They are stored in the `search.result` event.
5. Each hit becomes a fetch task in the same job, unless the job already has
   that URL or has reached its `task_limit`. A hit past the limit stays in
   `hits` and is not fetched. The `task.scheduled` event lists the tasks that
   were added.

So one `run()` both searches and fetches.

### One search, no fetching

`await client.search(query, *, result_limit=None)` creates a job that can hold
one task, runs the search, and returns a dictionary:

| Key | Present | Meaning |
|---|---|---|
| `job_id` | always | The job created for this search. `client.report(job_id)` has its disclosure and usage |
| `job_status` | always | `completed` or `failed` |
| `provider`, `hits`, `provenance` | on success | The provider name, the leads, and the constant `"search_leads"` |
| `reported_credits` | on success with Serper | The credit count Serper reported, or `None` |
| `error`, `message` | on failure | The exception class name and a message. A provider failure is reported as `SearchProviderError` with the fixed message `Search provider request failed`. A Serper request refused for lack of budget is reported as `budget_exhausted`, whichever of the two limits refused it |

`search()` does not raise when the provider fails. It raises
`SearchRouteNotPermitted` when no provider is admitted, `ConfigError` when the
named provider is not loaded, and `ValueError` when `result_limit` is above
`search_result_limit`.

### With Serper

Serper charges for each request, so it has to be admitted in two places:

```toml
[research]
search_provider = "serper"
search_max_metered_attempts = 3     # Serper requests allowed in one job
store_metered_limit = 25            # optional: Serper requests allowed in this store, ever

[search_providers.serper]
max_retries = 1
max_response_bytes = 1048576
trust_env = false
```

The key is read from the `SERPER_API_KEY` environment variable. A job with a
search task is refused with `SearchRouteNotPermitted` unless all of these hold:

- `search_max_metered_attempts` is above zero;
- the provider uses the default `base_url` and verifies TLS (`ssl_verify`, on
  by default);
- `max_retries = 1`, `trust_env = false` and `max_response_bytes` is set;
- `[llmcore] log_raw_payloads` is off, as it is by default.

Each Serper request is counted before it is sent:

| Event | When |
|---|---|
| `budget.reserved` | Before the request. One per request |
| `search.not_admitted` | Instead of the request, when the job has used `search_max_metered_attempts` (`reason: budget_exhausted`) or the store has used `store_metered_limit` (`reason: store_budget_exhausted`). The task fails |
| `budget.settled` | The request succeeded. Carries `reported_credits` |
| `budget.assumed_billed` | The request failed, or its worker stopped, or the job was cancelled, while the request was out |

A Serper request that may have reached Serper is never sent again. If its
worker stopped, the next `run()` after the lease expires marks the task failed
with the error `unsettled_metered_attempt`. `store_metered_limit` counts every
`budget.reserved` event in the store and never resets. The `usage` entry of
`report()` gives `metered_attempts`, `reported_credits` (a list) and
`assumed_billed`.

Research always asks Serper for ordinary web results.

---

## 6. Evidence: passages and anchors

An anchor names a quotation by where it is: the snapshot, the extraction, and
the character offsets. It also carries the quotation, the text around it and a
hash, so it can be checked again later against the stored bytes.

The script from section 4 continues:

```python
    guide = next(s for s in report["sources"] if s["url"].endswith("/guide"))
    snapshot_id, extraction_id = guide["snapshot_id"], guide["extraction_id"]

    heading = await client.read_passage(snapshot_id, extraction_id, 2, 14)
    print(repr(heading.exact), heading.byte_spans)

    (fact,) = await client.find_in_snapshot(
        snapshot_id, extraction_id, "The default concurrency is four."
    )
    print(fact.text_start, fact.text_end, fact.byte_spans)
    print(repr(fact.prefix), repr(fact.suffix))
    print(await client.verify_citation(fact))
    altered = replace(fact, exact="The default concurrency is five.")
    print(await client.verify_citation(altered))
```

```text
'Widget guide' ((2, 14),)
15 47 ((15, 47),)
'# Widget guide\n' '\n'
True
False
```

| Call | Behaviour |
|---|---|
| `read_passage(snapshot_id, extraction_id, start, end)` | The anchor for `text[start:end]`. Needs `0 <= start < end <= len(text)` and `end - start <= passage_limit` (default 8000), else `ValueError` |
| `find_in_snapshot(snapshot_id, extraction_id, quote)` | An anchor for every occurrence, in text order, overlapping ones included, at most 100. The quotation is first put in the text's normal form (NFC, `\n` line ends); the match is then exact and case-sensitive. No match gives `[]`. An empty quotation, or one longer than `passage_limit`, raises `ValueError` |
| `verify_citation(anchor)` | `True` only when every field of the anchor agrees with the store. `False` when a field differs, or when the snapshot or the extraction is not in the store |

`read_passage` and `find_in_snapshot` raise `JobStateError` when the store has
no such extraction.

`verify_citation` reads the body and the extraction from the store, extracts
the text from the body again, and compares. It raises
`ResearchIntegrityError` when the stored body or text no longer matches its
hash, and `UnsupportedContentError` when the extraction was made by another
extractor version (section 13).

A quotation is never searched for again during verification. If the offsets
do not select exactly the quoted text, the answer is `False`.

`PassageAnchor` fields:

| Field | Meaning |
|---|---|
| `snapshot_id`, `extraction_id` | The stored text the anchor points into |
| `text_start`, `text_end` | Code-point offsets into the extracted text. `text_end` is exclusive |
| `exact` | The quotation |
| `prefix`, `suffix` | Up to 32 characters before and after it |
| `quote_sha256` | SHA-256 of `exact` encoded as UTF-8 |
| `byte_spans` | `((start, end),)`, the byte range in the stored body, when the extraction's `byte_mapping` is `"utf8_identity"`. Otherwise `()` |

`dataclasses.asdict(anchor)` gives a JSON-ready dictionary, and
`PassageAnchor.from_dict(data)` reads one back.

For HTML, quote the extracted text, not the markup: whitespace was collapsed
and tags are gone.

---

## 7. Claims and the report

A claim says something about an entity and offers anchors as evidence.
`propose_claim` checks the claim against the sources the job collected and
records the outcome in the job. It does not read the statement: it checks that
the evidence exists and belongs to the entity.

```python
    (name,) = await client.find_in_snapshot(snapshot_id, extraction_id, "Widget guide")
    draft = ClaimDraft(
        entity_id="widget",
        feature_key="concurrency.default",
        statement="Widget runs four tasks at once by default.",
        evidence=(fact,),
    )
    binding = EntityBinding("widget", anchors=(name,))
    claim_id, check = await client.propose_claim(job_id, draft, binding)
    print(len(claim_id), check.status, check.verified, check.issues, check.entailment)

    _, unbound = await client.propose_claim(job_id, draft, None)
    print(unbound.status, [(i.code.value, i.subject) for i in unbound.issues])

    absent = ClaimDraft(
        "widget",
        "pricing",
        "No price is stated.",
        (),
        status="not_observed",
        examined_source_ids=(snapshot_id,),
    )
    _, scope = await client.propose_claim(job_id, absent, None)
    print(scope.status, scope.verified, scope.issues)
```

```text
64 supported True () not_checked
unverified [('entity_unbound', 'evidence')]
not_observed False ()
```

### The inputs

`ClaimDraft(entity_id, feature_key, statement, evidence, status="supported",
examined_source_ids=())`:

| Field | Meaning |
|---|---|
| `entity_id` | The thing the claim is about. A non-empty string |
| `feature_key` | Your label for the property claimed. A non-empty string |
| `statement` | The claim in words. A non-empty string. It is stored and never interpreted |
| `evidence` | A tuple of `PassageAnchor` |
| `status` | What you assert: `"supported"`, `"unverified"` or `"not_observed"` |
| `examined_source_ids` | Snapshot IDs you examined. Required for `"not_observed"` |

`EntityBinding(entity_id, anchors, aliases=())` holds at least one anchor whose
quotation names the entity. The quotation must contain `entity_id`, or one of
`aliases`, as whole words. The comparison ignores case and treats punctuation
as spaces, so `widget` is found in `Widget guide`, and `acme-widget` in
`Acme Widget 3`.

### The check

A draft with status `supported` stays `supported` only when all of this holds:

1. It has at least one evidence anchor.
2. Every evidence anchor and every binding anchor points at a snapshot that a
   fetch task of this job produced, the snapshot and its extraction load intact
   from the store, and the anchor verifies exactly.
3. A binding is given, it has the draft's `entity_id`, and its quotations name
   the entity.
4. Every evidence anchor is in a snapshot that also holds a verified binding
   anchor. Evidence from a source not shown to be about the entity does not
   count.
5. Every evidence quotation is at most `max_quote_chars` long (default 300).
6. When `max_source_age_s` is above zero, no snapshot used as evidence or
   listed in `examined_source_ids` is older than that.
7. Every ID in `examined_source_ids`, if any, is a snapshot of this job.

Otherwise the result is `unverified`, and `issues` says why. Nothing is raised
for a claim that fails.

- A `not_observed` draft must carry no evidence and at least one examined
  snapshot from this job. It records which sources were examined. It is not
  proof that something is absent.
- A draft you mark `unverified` keeps that status. Its evidence is checked all
  the same, and the issues found are listed.

`propose_claim` returns `(claim_id, check)`. `ClaimCheck` has `status` (the
status after checking), `issues` (a tuple of `ClaimIssue(code, subject,
snapshot_id)`), `examined_source_ids` and `entailment`, which is always
`"not_checked"`. `check.verified` is true when the status is `supported` with
no issue. `check.codes` is the set of issue codes.

A call records a `claim.checked` event in the job whether the claim passed or
not. The `claim_id` is the SHA-256 of the draft, the binding and the check
result together. Proposing the same draft with the same binding again, with
the same result, returns the same `claim_id` and records nothing new. The same
draft with another binding is another claim, as in the example.

| Issue code | Subject | Meaning |
|---|---|---|
| `no_evidence` | `claim` | Status `supported` with no evidence |
| `evidence_on_not_observed` | `claim` | Status `not_observed` with evidence |
| `no_examined_sources` | `claim` | Status `not_observed` with no examined snapshot |
| `source_not_admitted` | `evidence`, `binding`, `examined` | The snapshot did not come from a successful fetch task of this job |
| `source_missing` | `evidence`, `binding`, `examined` | The snapshot is not in the store |
| `extraction_missing` | `evidence`, `binding` | The anchor's extraction is not in the store |
| `integrity` | `evidence`, `binding`, `examined` | A stored snapshot or extraction no longer matches its hash |
| `unsupported_content` | `evidence`, `binding` | The extraction cannot be reproduced by this extractor version |
| `anchor_mismatch` | `evidence`, `binding` | The anchor does not match the stored text exactly |
| `model_reported` | `evidence`, `binding`, `examined` | The snapshot's `tier` is `T3_model_reported` |
| `tier_not_admitted` | `evidence`, `binding`, `examined` | The snapshot is neither `T1_host_bytes` from `host_direct` nor an admitted `T2_provider_mediated` |
| `stale_source` | `evidence`, `examined` | The snapshot is older than `max_source_age_s` |
| `fetched_in_future` | `evidence`, `examined` | The snapshot's `fetched_at` is later than now. Checked only with `max_source_age_s` set |
| `quote_too_long` | `evidence` | The quotation is longer than `max_quote_chars` |
| `entity_mismatch` | `binding` | The binding names another entity |
| `entity_unbound` | `evidence` | No verified binding anchor shares the evidence's snapshot, or no binding was given |
| `entity_name_not_cited` | `binding` | The binding's quotation does not contain the entity's name |

`ClaimIssue.subject` is `claim`, `evidence`, `binding` or `examined`, and tells
which part of the input the issue is about.

### The report

```python
    report = await client.report(job_id)
    print(report["job_status"], report["report_status"])
    for claim in report["claims"]:
        print(claim["feature_key"], claim["status"], len(claim["evidence"]))
    print(report["usage"])
```

```text
completed draft
concurrency.default supported 1
concurrency.default unverified 0
pricing not_observed 0
{'metered_attempts': 0, 'reported_credits': [], 'assumed_billed': 0}
```

`await client.report(job_id)` returns a dictionary built from the job's events.
Section 11 shows one in full.

| Key | Content |
|---|---|
| `job_id`, `job_status` | The job and its status |
| `report_status` | Always `"draft"` |
| `sources` | One entry for each fetch that succeeded: `url` (the final URL), `snapshot_id`, `extraction_id`, `extraction_issue`, `truncated`, `fetched_at`, `body_sha256`, `tier` |
| `claims` | One entry for each recorded claim: `claim_id`, `entity_id`, `feature_key`, `statement`, `evidence`, `status`, `issues`, `examined_source_ids`, `entailment` |
| `failures` | Failed fetches and searches, refused metered searches and assumed-billed requests. Each has `operation` (the event kind) and the event's payload |
| `disclosures` | One entry for each search query sent |
| `usage` | `metered_attempts`, `reported_credits`, `assumed_billed` |

Each call to `report()` checks again every claim that was recorded as
`supported` or `not_observed`, against the store as it is at that moment and
with the calling client's `max_quote_chars` and `max_source_age_s`. A claim
that no longer passes is listed as `unverified`. `evidence` is filled only for
claims that are `supported`.

`report()` raises `ResearchIntegrityError` when a source's snapshot is missing
from the store or damaged, or when the job's event chain is broken.

---

## 8. The ledger and the store

The script from section 4 ends:

```python
    print([event.kind for event in client.ledger.events(job_id)])
    record = await client.store.get(snapshot_id)
    print(record.snapshot.final_url, record.snapshot.body_len, record.body)
    page = await client.store.get_extraction(snapshot_id, extraction_id)
    print(repr(page.text), page.limitations)


asyncio.run(main())
```

```text
['job.created', 'policy.bound', 'task.leased', 'task.leased', 'fetch.attempted', 'fetch.attempted', 'fetch.result', 'fetch.result', 'job.completed', 'claim.checked', 'claim.checked', 'claim.checked']
https://docs.example.org/guide 48 b'# Widget guide\nThe default concurrency is four.\n'
'# Widget guide\nThe default concurrency is four.\n' ()
```

### Files

| File in the store directory | Class | Holds |
|---|---|---|
| `research-jobs.sqlite3` | `ResearchLedger` | Jobs, tasks and events. While a process has it open, SQLite keeps `-wal` and `-shm` files beside it |
| `snapshots.sqlite3` | `SnapshotStore` | Bodies, snapshots and extractions. A body is stored once however many snapshots share it |

A directory the client creates gets mode `0700`, and the files mode `0600`.
Copy or move the whole directory to move a store.

### Ledger

`client.ledger` is a `ResearchLedger`. Its methods are plain functions that
block on SQLite.

| Method | Purpose |
|---|---|
| `status(job_id)` | The job's status |
| `events(job_id, *, after=0)` | The job's events with `sequence` above `after`, as a tuple of `LedgerEvent` |
| `pause(job_id)`, `resume(job_id)` | Section 4 |
| `cancel(job_id)` | Marks the job cancelled. Prefer `client.cancel()`, which also aborts requests in flight |

An unknown `job_id` raises `JobStateError`.

`LedgerEvent` has `job_id`, `sequence` (from 1), `recorded_at` (Unix seconds),
`kind`, `payload` (a dictionary), `previous_digest` and `digest`. Each `digest`
is a SHA-256 over the event and the digest before it. `events()` recomputes the
whole chain of the job on every call and raises `ResearchIntegrityError` when a
row was changed, inserted or removed in the middle.

| `kind` | Recorded when | Payload |
|---|---|---|
| `job.created` | The job is created | `tasks` (a count) |
| `policy.bound` | The job is created | `policy` with `fetch`, `search` and `task_limit` |
| `task.leased` | A worker takes a task | `ordinal`, `worker`, `expires_at` |
| `task.lease_expired` | A task is taken again after its lease ran out | `ordinal`, `worker` (the previous one) |
| `disclosure.recorded` | Before a search query is sent | `ordinal`, `attempt_id`, `provider`, `origin`, `operation`, `route` |
| `fetch.attempted`, `search.attempted` | Before the request | `ordinal`, `worker`, `attempt_id` |
| `fetch.result`, `search.result` | The attempt ended | `ordinal`, `attempt_id`, `status` (`succeeded` or `failed`), `outcome` |
| `task.scheduled` | Fetch tasks were added from search hits | `ordinals` |
| `budget.reserved` | Before a Serper request | `ordinal`, `attempt_id`, `provider`, `requests` (always 1) |
| `budget.settled` | A Serper request succeeded | `ordinal`, `attempt_id`, `reported_credits` |
| `budget.assumed_billed` | A Serper request failed or was left unfinished | `ordinal`, `attempt_id`, and `reported_credits` or `reason` (`lease_expired`, `job_cancelled`) |
| `search.not_admitted` | A Serper request was refused for lack of budget | `ordinal`, `reason` (`budget_exhausted`, `store_budget_exhausted`) |
| `claim.checked` | `propose_claim` | `claim_id`, `draft`, `entity`, `check` |
| `job.paused`, `job.running`, `job.cancelled`, `job.completed`, `job.failed` | The status changed | empty |

The `outcome` of a successful `fetch.result` has `url`, `snapshot_id`,
`extraction_id`, `extraction_issue` and `truncated`. The `outcome` of a
successful `search.result` has `provider`, `hits` and `provenance`. A failed
result has `error` (the exception class name) and `message`.

### Store

`client.store` is a `SnapshotStore`. Its methods are coroutines.

| Method | Returns |
|---|---|
| `get(snapshot_id)` | `StoredSnapshot(snapshot, body)`, or `None` |
| `get_extraction(snapshot_id, extraction_id)` | `ExtractedPage`, or `None` |
| `put(record, *, effect_id=None)`, `put_extraction(page)` | Used by the client. They refuse a record whose hashes do not match its content |

Every read checks the record against its hashes and raises
`ResearchIntegrityError` on a mismatch.

Both classes can be opened without a client, for example to read a store from
another program: `ResearchLedger(directory)` and `SnapshotStore(directory)`.

---

## 9. Fetch policy and safety

Every fetch, in a job or not, obeys one `FetchPolicy`. Its fields are the keys
of `[research.fetch]` (section 10), and
`FetchPolicy(allowed_hosts=("docs.example.org",))` sets them in Python. The
policy only lets the subsystem read public pages as an anonymous visitor.

### What is sent

The default transport sends a `GET` with the configured `User-Agent` and
`Accept-Encoding: identity`. It keeps no cookies, sends no credentials, ignores
proxy environment variables, and verifies TLS certificates against the
system's trusted roots. It opens a new connection for each request.

### Which URLs are accepted

| Rule | Example that is rejected | `URLNotPermitted` message |
|---|---|---|
| `https` only. `http` too when `allow_http` is true | `http://docs.example.org/` | `URL scheme is not enabled` |
| No user name or password | `https://u:p@docs.example.org/` | `URL credentials are prohibited` |
| Default port only: 443, or 80 for `http` | `https://docs.example.org:8443/` | `URL port is not enabled` |
| A DNS name with at least two labels. No IP address, no single-label name | `https://localhost/`, `https://192.168.1.1/` | `URL must use a DNS hostname` |
| No whitespace, control character or backslash | `https://docs.example.org/a b` | `URL contains whitespace, a control character or a backslash` |
| When `allowed_hosts` has entries, the host is one of them | `https://www.docs.example.org/` with `allowed_hosts = ["docs.example.org"]` | `URL hostname is outside the configured scope` |

- `allowed_hosts` is an allow list of exact host names. It has no wildcards,
  and a subdomain is a different host. Empty means any public host. There is
  no deny list.
- The rules apply to seed URLs when a job is created, to every search result,
  and to every redirect target.
- `llmcore.research.policy.public_url(url, policy)` applies them to one URL
  and returns the normalized `yarl.URL` or raises `URLNotPermitted`.

### Addresses

The host name is resolved before every request, and every address in the
answer must be a globally routable unicast address. One address that is
private, loopback, link-local, shared (`100.64.0.0/10`), reserved for
documentation, multicast or otherwise reserved fails the whole fetch with
`URLNotPermitted` and the message `DNS returned a nonpublic address`. So does
an IPv6 address that is IPv4-mapped, 6to4, Teredo, site-local or scoped. The
connection then goes only to the addresses that were checked. No setting turns
this off, so the subsystem cannot fetch from a private network.

### robots.txt

Before the first request to a host, the client fetches `/robots.txt` from it.

| robots.txt answer | Effect |
|---|---|
| 200 | The rules are applied. A disallowed path fails with `RobotsDisallowed` |
| 404 or 410 | No rules. Everything is allowed, and snapshots record `robots="no_robots"` |
| Any other status, or a file larger than `robots_max_bytes` | The fetch fails with `RobotsDisallowed` and the message `Origin robots policy is unavailable or denied`. The next fetch asks again |

- The group used is the one whose `User-agent` line equals the product token
  of `user_agent`: the part before the first `/` or space, `llmcore-research`
  by default. Case is ignored. If no group names the token, the `*` groups
  apply.
- `Allow` and `Disallow` rules are matched against the path and query string.
  `*` matches any characters and a final `$` matches the end. The longest
  matching rule wins, and `Allow` wins a tie. A rule whose value does not
  start with `/`, such as an empty `Disallow:`, is ignored.
- `Crawl-delay` and all other directives are ignored.
- A redirect of `/robots.txt` is followed, at most `max_redirects` times. Each
  target passes the URL rules and the address check.
- A successful or absent robots.txt is remembered in memory for `robots_ttl_s`
  (default 24 hours), per client.
- A host listed in `robots_overrides` is fetched without reading its
  robots.txt, and its snapshots record `robots="override"`.

A `FetchBroker` on its own, with a robots.txt:

```python
import asyncio

from canned_site import CannedSite
from llmcore.research import FetchBroker, FetchPolicy, FetchRequest
from llmcore.research.errors import ResearchError

ROBOTS = b"""\
User-agent: *
Disallow: /private/
Allow: /private/press$
"""
PATHS = ("/guide", "/private/plan", "/private/press", "/private/press?year=2026")
PAGES = {path: ("text/plain", b"ok\n") for path in PATHS[:3]}


async def main() -> None:
    broker = FetchBroker(
        FetchPolicy(min_origin_interval_s=0),
        transport=CannedSite(PAGES, robots=ROBOTS),
    )
    for path in PATHS:
        try:
            record = await broker.fetch(FetchRequest("https://docs.example.org" + path))
            print(path, "->", record.snapshot.robots)
        except ResearchError as error:
            print(path, "->", f"{type(error).__name__}: {error}")


asyncio.run(main())
```

```text
/guide -> allowed
/private/plan -> RobotsDisallowed: Origin robots policy disallows this path
/private/press -> allowed
/private/press?year=2026 -> RobotsDisallowed: Origin robots policy disallows this path
```

### Responses and redirects

| Status | Effect |
|---|---|
| 200 | Stored as a snapshot |
| 301, 302, 303, 307, 308 | Followed |
| 401, 403, 407, 451 | `AccessGated` |
| anything else | `RetrievalError`, with the status in the message |

- At most `max_redirects` redirects are followed (default 5). One more raises
  `RetrievalError`.
- Each redirect target passes the URL rules, the address check and the
  robots.txt of its own host.
- A redirect from `https` to `http` is refused with `URLNotPermitted`, even
  when `allow_http` is true.
- A redirect loop, or a redirect with no `Location`, raises `RetrievalError`.

### Size and time

| Limit | Default | When it is reached |
|---|---|---|
| `max_bytes` | 5 MiB | The body is cut there and the snapshot has `truncated=True`. Not an error |
| `max_wire_bytes` | 25 MiB | `RetrievalError`. Counts bytes as received, before gzip decoding |
| `max_header_bytes` | 64 KiB | `RetrievalError` |
| `deadline_s` | 30 s | `DeadlineExceeded`. Covers the whole fetch: robots.txt, waiting for the host's turn, redirects and the body |
| `connect_timeout_s` | 5 s | `DeadlineExceeded`. Applies to the DNS lookup and to connecting |
| `read_timeout_s` | 10 s | `DeadlineExceeded`. The longest wait for more data |

The request asks for an unencoded body. A gzip-encoded body is decoded; any
other `Content-Encoding` raises `RetrievalError`.

### Pace

- Requests to one host run one at a time, and each starts at least
  `min_origin_interval_s` (default 1 s) after the previous one started.
  robots.txt counts as a request.
- At most `global_concurrency` requests (default 8) are in flight per client,
  over all hosts.
- Both are kept in memory, per client. Two processes do not share them. A
  `run()` of a job whose saved policy differs from the client's keeps its own
  spacing and its own robots.txt memory for that call.
- A `Retry-After` header is not read, and nothing is retried.

### What is reused

- There is no HTTP cache. Every fetch sends a full `GET`. `ETag` and
  `Last-Modified` are recorded on the snapshot and never sent back.
- Identical bodies are stored once.
- robots.txt answers are remembered for `robots_ttl_s`.
- Inside one job, a URL is fetched once.

---

## 10. Configuration

All keys are optional. These are the packaged defaults:

```toml
[research]
search_provider = ""
search_result_limit = 10
search_max_metered_attempts = 0
# store_metered_limit = 25
task_limit = 40
parallelism = 4
passage_limit = 8000
lease_s = 120.0
cancel_poll_s = 0.5
sqlite_timeout_s = 10.0
max_quote_chars = 300
max_source_age_s = 0.0

[research.fetch]
allow_http = false
allowed_hosts = []
max_bytes = 5242880
max_wire_bytes = 26214400
max_header_bytes = 65536
max_redirects = 5
deadline_s = 30.0
connect_timeout_s = 5.0
read_timeout_s = 10.0
global_concurrency = 8
min_origin_interval_s = 1.0
robots_ttl_s = 86400.0
robots_max_bytes = 524288
robots_overrides = []
user_agent = "llmcore-research/1.0"
```

### `[research]`

| Key | Type | Default | Meaning and valid values |
|---|---|---|---|
| `search_provider` | string | `""` | Name of a `[search_providers.<name>]` section of type `searxng` or `serper`. Empty: no search, fetch tasks only |
| `search_result_limit` | integer | `10` | Results asked from each search, and the most hits kept. 1 or more |
| `search_max_metered_attempts` | integer | `0` | Serper requests allowed in one job. `0` refuses Serper. Not used with SearXNG. 0 or more |
| `store_metered_limit` | integer | not set | Serper requests allowed in the store over all jobs. Not set: no such limit. 0 or more |
| `task_limit` | integer | `40` | Most tasks one job may hold, counting fetch tasks added from search hits. 1 or more |
| `parallelism` | integer | `4` | Tasks one `run()` works on at once. 1 or more |
| `passage_limit` | integer | `8000` | Longest range for `read_passage` and longest quotation for `find_in_snapshot`, in characters. 1 or more |
| `lease_s` | number | `120.0` | Seconds a worker holds a task before another may take it. Above 0 |
| `cancel_poll_s` | number | `0.5` | Seconds between a running task's checks that its job was not cancelled. Above 0 |
| `sqlite_timeout_s` | number | `10.0` | Seconds to wait for a locked SQLite file. Above 0 |
| `max_quote_chars` | integer | `300` | Longest evidence quotation in a claim, in characters. 1 or more |
| `max_source_age_s` | number | `0.0` | Oldest snapshot a claim may use, in seconds. `0` means no limit. 0 or more |

### `[research.fetch]`

| Key | Type | Default | Meaning and valid values |
|---|---|---|---|
| `allow_http` | boolean | `false` | Accept `http://` URLs |
| `allowed_hosts` | list of strings | `[]` | Exact host names that may be fetched. Empty: any public host. Bare host names only |
| `max_bytes` | integer | `5242880` | Largest stored body. Longer bodies are cut. 1 or more |
| `max_wire_bytes` | integer | `26214400` | Most bytes read for one body. 1 or more |
| `max_header_bytes` | integer | `65536` | Largest response headers, per line and in total. 1 or more |
| `max_redirects` | integer | `5` | Redirects followed per fetch. `0` makes any redirect fail. 0 or more |
| `deadline_s` | number | `30.0` | Seconds for one whole fetch. Also the time allowed for one search query. Above 0 |
| `connect_timeout_s` | number | `5.0` | Seconds for the DNS lookup, and for connecting. Above 0 |
| `read_timeout_s` | number | `10.0` | Longest wait for more data, in seconds. Above 0 |
| `global_concurrency` | integer | `8` | Requests in flight at once, per client. 1 or more |
| `min_origin_interval_s` | number | `1.0` | Seconds between the starts of two requests to one host. 0 or more |
| `robots_ttl_s` | number | `86400.0` | Seconds a robots.txt answer is remembered. `0` asks before every request. 0 or more |
| `robots_max_bytes` | integer | `524288` | Largest robots.txt read. A larger one blocks the host. 1 or more |
| `robots_overrides` | list of strings | `[]` | Hosts fetched without consulting robots.txt. Bare host names only |
| `user_agent` | string | `"llmcore-research/1.0"` | The `User-Agent` header and the robots.txt group name. A product token of letters, `_` and `-`, then optionally `/version`, then optionally a space and a comment, in printable ASCII |

An integer key must be a TOML integer: `task_limit = 40.0` is rejected. A
number key takes an integer or a float. A value out of range raises
`ValueError`. An entry of `allowed_hosts` or `robots_overrides` that contains
`/`, `:`, `#`, `?` or `@` raises `ValueError`; one that is not a public DNS
name, such as `localhost` or an IP address, raises `URLNotPermitted`.

### How settings reach a client

`ResearchClient.from_config(directory, config, *, transport=None)` reads
`config.get("research", {})`. `config` can be a plain dictionary, as in
section 5, or an llmcore configuration object. It builds the `FetchPolicy` from
the `fetch` table, takes the three `search_*` keys, and passes every other key
to the constructor under the same name. With a dictionary, a key you leave out
has the default from the tables above. A key that is in neither table raises
`TypeError`.

An `LLMCore` instance carries the full configuration, with the user's file and
environment applied:

```python
import asyncio
from pathlib import Path

from llmcore import LLMCore
from llmcore.research import ResearchClient


async def main() -> None:
    llm = await LLMCore.create()
    try:
        client = ResearchClient.from_config(Path("research-store"), llm.config)
        print(client.fetch_policy.user_agent, client.fetch_policy.max_bytes)
    finally:
        await llm.close()


asyncio.run(main())
```

```text
llmcore-research/1.0 5242880
```

The constructor takes the same settings directly, plus three objects:

```python
ResearchClient(
    directory: Path,
    *,
    fetch_policy: FetchPolicy | None = None,
    search_manager: SearchProviderManager | None = None,
    search: SearchBinding | None = None,
    transport: Transport | None = None,
    task_limit: int = 40,
    parallelism: int = 4,
    passage_limit: int = 8_000,
    lease_s: float = 120.0,
    cancel_poll_s: float = 0.5,
    max_quote_chars: int = 300,
    max_source_age_s: float = 0.0,
    store_metered_limit: int | None = None,
    sqlite_timeout_s: float = 10.0,
)
```

`search_manager` is an `llmcore.search.manager.SearchProviderManager`.
`search` is a `SearchBinding`:

```python
SearchBinding(
    provider: str,
    result_limit: int,
    fingerprint: str | None = None,
    disclosure_origin: str | None = None,
    max_metered_attempts: int = 0,
    metered: bool = False,
)
```

Set `provider`, `result_limit` and, for Serper, `max_metered_attempts`. The
client fills in the other three when it creates a job. Search works only when
both `search_manager` and `search` are given. `from_config` builds both when
`search_provider` is not empty.

### Environment variables

When the configuration is loaded by `LLMCore.create()` or by the command line,
a key can be set from the environment. The name is `LLMCORE_`, then the section
and the key in upper case, with two underscores between levels:

```bash
export LLMCORE_RESEARCH__TASK_LIMIT=10
export LLMCORE_RESEARCH__SEARCH_PROVIDER=local_search
export LLMCORE_RESEARCH__FETCH__ALLOWED_HOSTS='["docs.example.org"]'
```

A variable changes only a key that the packaged defaults or a loaded file
already set. Two consequences:

- `store_metered_limit` is commented out in the packaged defaults. Setting
  only `LLMCORE_RESEARCH__STORE_METERED_LIMIT` does not set the key: put it
  in a file.
- A `[search_providers.<name>]` section for SearXNG has to be in a file. It
  cannot be created from variables.

A `.env` file in the working directory, or in a directory above it, is read
into the environment first. `from_config` itself reads no variable: with a
plain dictionary, the environment plays no part.

### Detecting a changed setup

`client.admission_fingerprint()` returns a SHA-256 hex string over the
resolved store path, every field of the fetch policy, the search settings with
the provider type and endpoint, and `task_limit`, `parallelism`,
`passage_limit`, `max_quote_chars`, `max_source_age_s` and
`store_metered_limit`. Two clients with the same fingerprint read the same
store under the same policy and search route. `lease_s`, `cancel_poll_s` and
`sqlite_timeout_s` are not part of it. When search is configured, the call
raises whatever `create_job` would raise for a search task.

---

## 11. Command line

```text
python -m llmcore.research --store STORE [--config CONFIG] COMMAND ...
```

There is no console script: run the module with `python -m`. `--store` and
`--config` go before the command. For every flag, see
[reference/cli.md](reference/cli.md).

| Option | Meaning |
|---|---|
| `--store STORE` | Required. The store directory. It is created if it does not exist, by every command, so a mistyped path gives a new empty store |
| `--config CONFIG` | An extra TOML file |

Configuration is read in this order, later sources winning: the packaged
defaults, `~/.config/llmcore/config.toml` if it exists, the `--config` file,
then `LLMCORE_` environment variables.

| Command | Does | Prints |
|---|---|---|
| `start [--query Q]... [--seed URL]... [--enqueue-only]` | Creates a job from search queries and seed URLs, queries first, and runs it. With `--enqueue-only` it saves the job and sends nothing | job and status |
| `run JOB` | Runs every task that can run now | job and status |
| `status JOB` | Reads the job's status and changes nothing | job and status |
| `pause JOB` | Pauses the job | job and status |
| `resume JOB` | Resumes a paused job and runs it | job and status |
| `cancel JOB` | Cancels the job | job and status |
| `events JOB [--after N]` | Verifies the event chain | the events with `sequence` above `N` |
| `report JOB` | Builds the report of section 7 | the report |
| `quote SNAPSHOT EXTRACTION TEXT` | Finds `TEXT` in a stored extraction | the anchors that verify |
| `claim JOB DRAFT` | Checks the claim in the JSON file `DRAFT` and records the result | the claim ID and the check |

`start` needs at least one `--query` or `--seed`. `--query` needs a search
provider (section 5).

Output is JSON on standard output, indented by two spaces, with non-ASCII
characters written as `\uXXXX`.

| Exit status | When |
|---|---|
| 0 | The command worked |
| 1 | The printed job status is `failed`; or `claim` found at least one issue; or an error occurred. An error prints `Research error: <message>` on standard error and nothing on standard output |
| 2 | The arguments are wrong |
| 130 | Interrupted from the keyboard |

A key that `[research]` or `[research.fetch]` does not define, or a value of
the wrong type such as a string where a number belongs, ends the command with
a Python traceback instead of a `Research error` line.

### A session

These commands were run in the directory of the quick start, on its store. The
job, snapshot and extraction IDs are the ones the quick start printed.

Create a job without running it, pause it, cancel it:

```bash
python -m llmcore.research --store research-store start --seed https://example.com/ --enqueue-only
```

```json
{
  "job_id": "225e53d1e07c4209b938911abeede352",
  "status": "running"
}
```

```bash
python -m llmcore.research --store research-store pause 225e53d1e07c4209b938911abeede352
```

```json
{
  "job_id": "225e53d1e07c4209b938911abeede352",
  "status": "paused"
}
```

```bash
python -m llmcore.research --store research-store cancel 225e53d1e07c4209b938911abeede352
```

```json
{
  "job_id": "225e53d1e07c4209b938911abeede352",
  "status": "cancelled"
}
```

Without `--enqueue-only`, `start` also runs the job and prints the same object
with the final status. `run`, `status` and `resume` print the same object too.
`run` on the quick start's finished job sends nothing:

```bash
python -m llmcore.research --store research-store run 25f41d65fe0b4498a1bc42d51f0e6ea0
```

```json
{
  "job_id": "25f41d65fe0b4498a1bc42d51f0e6ea0",
  "status": "completed"
}
```

The last two events of that job:

```bash
python -m llmcore.research --store research-store events 25f41d65fe0b4498a1bc42d51f0e6ea0 --after 4
```

```json
[
  {
    "job_id": "25f41d65fe0b4498a1bc42d51f0e6ea0",
    "sequence": 5,
    "recorded_at": 1796781258.90056,
    "kind": "fetch.result",
    "payload": {
      "attempt_id": "7a16439a7396447d8f38537be6c56050",
      "ordinal": 0,
      "outcome": {
        "extraction_id": "dbca9bcccee4e6053f31c88ff240253b8be8953a0a7de6999b35c77d3675d75d",
        "extraction_issue": null,
        "snapshot_id": "2f152eee108b8f484aab837347c9284052a44cc7db463a9880a6707e42dc0327",
        "truncated": false,
        "url": "https://example.com/"
      },
      "status": "succeeded"
    },
    "previous_digest": "95255bcde6c0ea8d095c57f45327cd3de2a8da698b0b65301cd19f47cfc5c5be",
    "digest": "67a319b370c7de91365d9bf3b82489d6c51492d693bd5e062158284cdc73c67e"
  },
  {
    "job_id": "25f41d65fe0b4498a1bc42d51f0e6ea0",
    "sequence": 6,
    "recorded_at": 1796781258.9008038,
    "kind": "job.completed",
    "payload": {},
    "previous_digest": "67a319b370c7de91365d9bf3b82489d6c51492d693bd5e062158284cdc73c67e",
    "digest": "2708fa364f8ede35af0b035db10338cb3982660c5cff565e12071d42906297d1"
  }
]
```

Find a quotation. The result is a list, empty when the text is not there:

```bash
python -m llmcore.research --store research-store quote \
  2f152eee108b8f484aab837347c9284052a44cc7db463a9880a6707e42dc0327 \
  dbca9bcccee4e6053f31c88ff240253b8be8953a0a7de6999b35c77d3675d75d \
  "documentation examples"
```

```json
[
  {
    "snapshot_id": "2f152eee108b8f484aab837347c9284052a44cc7db463a9880a6707e42dc0327",
    "extraction_id": "dbca9bcccee4e6053f31c88ff240253b8be8953a0a7de6999b35c77d3675d75d",
    "text_start": 41,
    "text_end": 63,
    "byte_spans": [],
    "exact": "documentation examples",
    "prefix": "omain\nThis domain is for use in ",
    "suffix": " without needing permission. Thi",
    "quote_sha256": "9038e4ec6cdfa3b4223f169a232a9401c666573c9761dc9c495a84850383fd7d"
  }
]
```

Check a claim. The file holds a `draft` object with the fields of `ClaimDraft`
and, optionally, an `entity` object with the fields of `EntityBinding`. The
anchors are objects as `quote` prints them. This is `claim.json`:

```json
{
  "draft": {
    "entity_id": "example-domain",
    "feature_key": "purpose",
    "statement": "The domain is reserved for documentation examples.",
    "evidence": [
      {
        "snapshot_id": "2f152eee108b8f484aab837347c9284052a44cc7db463a9880a6707e42dc0327",
        "extraction_id": "dbca9bcccee4e6053f31c88ff240253b8be8953a0a7de6999b35c77d3675d75d",
        "text_start": 41,
        "text_end": 63,
        "byte_spans": [],
        "exact": "documentation examples",
        "prefix": "omain\nThis domain is for use in ",
        "suffix": " without needing permission. Thi",
        "quote_sha256": "9038e4ec6cdfa3b4223f169a232a9401c666573c9761dc9c495a84850383fd7d"
      }
    ]
  },
  "entity": {
    "entity_id": "example-domain",
    "anchors": [
      {
        "snapshot_id": "2f152eee108b8f484aab837347c9284052a44cc7db463a9880a6707e42dc0327",
        "extraction_id": "dbca9bcccee4e6053f31c88ff240253b8be8953a0a7de6999b35c77d3675d75d",
        "text_start": 0,
        "text_end": 14,
        "byte_spans": [],
        "exact": "Example Domain",
        "prefix": "",
        "suffix": "\nThis domain is for use in docum",
        "quote_sha256": "162b81548a8db0ab220f7137405fb003019c266883d4181869662ad7eafdbc4d"
      }
    ]
  }
}
```

```bash
python -m llmcore.research --store research-store claim 25f41d65fe0b4498a1bc42d51f0e6ea0 claim.json
```

```json
{
  "claim_id": "acdcbb0a818718500609c6fd3c6f1a43479b347da2aca37cd1d6e971a3537d5f",
  "status": "supported",
  "issues": [],
  "examined_source_ids": [],
  "entailment": "not_checked"
}
```

The report now has one source and one claim:

```bash
python -m llmcore.research --store research-store report 25f41d65fe0b4498a1bc42d51f0e6ea0
```

```json
{
  "job_id": "25f41d65fe0b4498a1bc42d51f0e6ea0",
  "job_status": "completed",
  "report_status": "draft",
  "sources": [
    {
      "extraction_id": "dbca9bcccee4e6053f31c88ff240253b8be8953a0a7de6999b35c77d3675d75d",
      "extraction_issue": null,
      "snapshot_id": "2f152eee108b8f484aab837347c9284052a44cc7db463a9880a6707e42dc0327",
      "truncated": false,
      "url": "https://example.com/",
      "fetched_at": "2026-12-09T01:54:18.884523+00:00",
      "body_sha256": "25ddf2c883e0d1958ea971d279a7e4f0fd446724ee3db7db19dadabd4a62e484",
      "tier": "T1_host_bytes"
    }
  ],
  "claims": [
    {
      "claim_id": "acdcbb0a818718500609c6fd3c6f1a43479b347da2aca37cd1d6e971a3537d5f",
      "entity_id": "example-domain",
      "feature_key": "purpose",
      "statement": "The domain is reserved for documentation examples.",
      "evidence": [
        {
          "snapshot_id": "2f152eee108b8f484aab837347c9284052a44cc7db463a9880a6707e42dc0327",
          "extraction_id": "dbca9bcccee4e6053f31c88ff240253b8be8953a0a7de6999b35c77d3675d75d",
          "text_start": 41,
          "text_end": 63,
          "byte_spans": [],
          "exact": "documentation examples",
          "prefix": "omain\nThis domain is for use in ",
          "suffix": " without needing permission. Thi",
          "quote_sha256": "9038e4ec6cdfa3b4223f169a232a9401c666573c9761dc9c495a84850383fd7d"
        }
      ],
      "status": "supported",
      "issues": [],
      "examined_source_ids": [],
      "entailment": "not_checked"
    }
  ],
  "failures": [],
  "disclosures": [],
  "usage": {
    "metered_attempts": 0,
    "reported_credits": [],
    "assumed_billed": 0
  }
}
```

An error:

```bash
python -m llmcore.research --store research-store status nosuchjob
```

```text
Research error: Research job does not exist
```

The exit status is 1.

### With a search provider

`research.toml`:

```toml
[research]
search_provider = "local_search"
search_result_limit = 5

[research.fetch]
allowed_hosts = ["docs.example.org"]

[search_providers.local_search]
type = "searxng"
endpoint = "http://127.0.0.1:8080/search"
```

```bash
python -m llmcore.research --store research-store --config research.toml \
  start --query "widget concurrency" --enqueue-only
```

```json
{
  "job_id": "634d29549bbd4f639d640a4eab76c4fc",
  "status": "running"
}
```

`run 634d29549bbd4f639d640a4eab76c4fc` with the same `--config` would send the
query to the SearXNG instance and fetch the hits on `docs.example.org`. `run`
and `resume` need the same `--config` as `start`: without the search provider
they fail with `Research error: Configure and admit a named research search
provider`.

When `search_provider` is set, the command also prints warnings on standard
error for the other search providers in the packaged defaults whose API keys
are not set, such as:

```text
Search provider 'brightdata' not configured: Bright Data API token not found. Set BRIGHTDATA_API_TOKEN or configure search_providers.brightdata.api_key / api_key_env_var.
```

They do not affect the job or the JSON on standard output.

---

## 12. Errors

Errors reach you in one of three ways:

- **Raised.** `fetch()`, `create_job()`, `search()` before it starts, the
  evidence methods and the ledger methods raise.
- **Recorded.** Inside `run()`, a `ResearchError`, a `ConfigError` or a
  `SearchProviderError` in a task becomes that task's failed result:
  `{"error": "<class name>", "message": "<text>"}`, visible in the events and
  under `failures` in the report. `run()` returns `failed` once every task is
  done.
- **Printed.** The command line prints `Research error: <message>` and exits
  with status 1.

Nothing in the subsystem retries. "Retry" below means: is it worth trying the
same thing again yourself, in a new job or a new call.

| Exception | Raised when | Retry |
|---|---|---|
| `ResearchError` | Base class of all the others in this table | — |
| `URLNotPermitted` | A URL, a redirect target or a DNS answer breaks the fetch policy (section 9) | No. The same URL under the same policy fails again |
| `RetrievalError` | The response cannot be kept: a status other than 200, a redirect loop or too many redirects, an unsupported `Content-Encoding`, headers or body over the wire limits, a header such as `Content-Type` sent twice, a failed DNS lookup, a connection or TLS failure | Sometimes. Yes for a connection failure, a 429 or a 5xx. No for a 404 |
| `DeadlineExceeded` | A subclass of `RetrievalError`. `deadline_s`, `connect_timeout_s` or `read_timeout_s` ran out, or a search took longer than `deadline_s` | Yes, later |
| `RobotsDisallowed` | A subclass of `RetrievalError`. robots.txt disallows the path, or robots.txt could not be read | No for a disallowed path. Later, if robots.txt was unavailable |
| `AccessGated` | A subclass of `RetrievalError`. The origin answered 401, 403, 407 or 451 | No. The subsystem sends no credentials |
| `ResearchIntegrityError` | Stored data does not match its hash: a body, a snapshot, an extraction or a job's event chain | No. The store was changed or damaged |
| `UnsupportedContentError` | Raised by `verify_citation` for an extraction made by another extractor version. For a new fetch it is not raised: `extraction_issue` carries the message | No |
| `SearchRouteNotPermitted` | A search task with no search provider; a provider type other than SearXNG and Serper; Serper without its admission (section 5); a search endpoint that changed since the job was created | No. Fix the configuration |
| `JobStateError` | An unknown `job_id`; pausing or resuming a finished job, or cancelling a completed or failed one; a second `run()` of a job on one client while the first is active; an unknown extraction; host scopes that do not overlap | No |
| `LeaseLostError` | A subclass of `JobStateError`. A worker lost its task. `run()` handles it; you see it only when driving `ResearchLedger` yourself | — |

`JobStateError` and `LeaseLostError` live in `llmcore.research.ledger`. The
others live in `llmcore.research.errors`.

Exceptions from outside the subsystem:

| Exception | Raised when |
|---|---|
| `ValueError` | An argument or a configuration value is out of range: a limit, a `FetchRequest` override, an empty quotation, bad offsets, an empty task list, a malformed `ClaimDraft` |
| `TypeError` | An unknown key passed through `from_config`; a value of the wrong type |
| `llmcore.exceptions.ConfigError` | The named search provider is not configured or failed to load, for example because its API key is missing |
| `llmcore.exceptions.SearchProviderError` | Never raised by `run()` or `search()`: a provider failure is recorded as a failed task |
| `ExceptionGroup` | Raised by `run()` when a task fails with an exception not listed above |

---

## 13. Limits and what it does not claim

- **A supported claim is not a true claim.** The check proves that the quoted
  text is in a page this job fetched, and that the page names the entity. It
  does not judge whether the quotation supports the statement: `entailment` is
  always `not_checked`, and no model is involved.
- **A lead is not a source.** Search results are recorded as leads. Only a
  fetched snapshot can back a claim.
- **A report is a draft.** `report_status` is always `"draft"`. The report is
  a dictionary; nothing renders it.
- **Public, anonymous pages only.** `GET` requests, no login, no cookies, no
  proxy, no JavaScript. No IP-address URLs, no non-default ports, no
  single-label hosts, no private addresses. None of this can be switched off.
- **Text and HTML only.** PDF, office documents, images and other types are
  stored and not extracted. Four character sets are supported, and
  `<meta charset>` is not read.
- **No retries, no revalidation.** A failed task stays failed. `Retry-After`
  and `Crawl-delay` are ignored. There are no conditional requests.
- **Pacing is per process.** The per-host interval, the concurrency limit and
  the robots.txt memory live in one client. Two processes fetching from one
  host do not coordinate, and each command-line run starts with none of them.
- **`allowed_hosts` is exact.** No wildcards, no deny list.
- **Jobs cannot be listed or deleted.** Keep the `job_id` that `create_job` or
  `start` returns. Nothing removes snapshots, bodies or events, so a store
  only grows.
- **The event chain detects edits, not everything.** It catches a changed,
  inserted or removed event in the middle of a job's history. It does not
  catch the removal of a job's newest events, and nothing is signed.
- **Extractions are tied to the Python that made them.** `extractor_version`
  includes the Unicode database version. Under a Python with another version,
  anchors into older extractions cannot be verified: `verify_citation` raises
  `UnsupportedContentError`, and claims get the issue `unsupported_content`.
- **Two search provider types.** SearXNG and Serper, and for Serper ordinary
  web results only.
- **`T2_provider_mediated` and `T3_model_reported` are never produced.** The
  `tier` field allows them, and `check_claim` has a
  `provider_mediated_fetchers` argument for the first, but every snapshot this
  subsystem creates is `T1_host_bytes`, and `ResearchClient` admits no other.
- **No facade, no console script.** Build a `ResearchClient` yourself, and run
  the command line with `python -m llmcore.research`.

"""Render retained research evidence as Markdown."""

from __future__ import annotations

import html
from datetime import UTC, datetime
from urllib.parse import quote

from .errors import URLNotPermitted
from .policy import FetchPolicy, public_url

# Escape source data independently of the report's own Markdown structure.
_MARKUP = str.maketrans({char: "\\" + char for char in r"\`*_{}[]#!|~+().-=^$:@"})
_LINK_POLICY = FetchPolicy(allow_http=True)


def _text(value: object) -> str:
    visible = "".join(char if char.isprintable() else f"\\u{ord(char):04x}" for char in str(value))
    return html.escape(visible, quote=False).translate(_MARKUP)


def _label(value: str) -> str:
    return _text(value.replace("_", " ").capitalize())


def _time(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _link(url: str) -> str:
    try:
        target = public_url(url, _LINK_POLICY, check_scope=False)
    except URLNotPermitted:
        return _text(url)
    destination = quote(str(target), safe=":/?#[]@!$&'()*+,;=%")
    return f"[{_text(url)}](<{destination}>)"


def _findings(lines: list[str], claims: list[dict], sources: dict[str, str]) -> None:
    lines.extend(["## Findings", ""])
    if not claims:
        lines.extend(["No claims recorded.", ""])
    for claim in claims:
        lines.extend([
            f"### {_text(claim['feature_key'])}",
            "",
            _text(claim["statement"]),
            "",
            f"- **Finding** · {_label(claim['status'])}",
            f"- **Entity** · {_text(claim['entity_id'])}",
            f"- **Claim ID** · `{claim['claim_id']}`",
            f"- **Entailment** · {_label(claim.get('entailment', 'not_checked'))}",
        ])
        if claim["status"] != claim.get("requested_status", claim["status"]):
            lines.append(f"- **Submitted as** · {_label(claim['requested_status'])}")
        examined = claim.get("examined_source_ids", ())
        if examined:
            labels = ", ".join(sources.get(snapshot, _text(snapshot)) for snapshot in examined)
            lines.append(f"- **Sources examined** · {labels}")
        for issue in claim["issues"]:
            source = sources.get(issue.get("snapshot_id"))
            subject = _text(issue["subject"])
            if source is not None:
                subject += f", {source}"
            lines.append(f"- **Evidence issue** · {_label(issue['code'])} ({subject})")
        lines.append("")
        for entry in claim["evidence"]:
            anchor = entry.get("anchor", entry)
            stance = _label(entry.get("stance", "supports"))
            source = sources.get(anchor["snapshot_id"], _text(anchor["snapshot_id"]))
            lines.extend([f"#### {stance} · {source}", ""])
            lines.extend(f"> {_text(line)}" for line in anchor["exact"].split("\n"))
            lines.extend([
                "",
                f"- **Passage** · Characters {anchor['text_start']} to {anchor['text_end']} (end exclusive) "
                f"in extraction `{anchor['extraction_id']}`",
                f"- **Quote SHA-256** · `{anchor['quote_sha256']}`",
                "",
            ])


def _sources(lines: list[str], sources: list[dict], labels: dict[str, str]) -> None:
    lines.extend(["## Sources", ""])
    if not sources:
        lines.extend(["No sources retained.", ""])
    for source in sources:
        label = labels[source["snapshot_id"]]
        lines.extend([
            f"### {label}",
            "",
            f"- **URL** · {_link(source['url'])}",
            f"- **Retrieved** · {_text(source['fetched_at'])}",
            f"- **Evidence tier** · {_text(source['tier'])}",
            f"- **Snapshot** · `{source['snapshot_id']}`",
            f"- **Body SHA-256** · `{source['body_sha256']}`",
        ])
        if source.get("truncated"):
            lines.append("- Only part of this source was retained.")
        if issue := source.get("extraction_issue"):
            lines.append(f"- **Extraction issue** · {_text(issue)}")
        if checked := source.get("revalidation"):
            lines.append(
                f"- **Source check** · {_label(checked['outcome'])} · {_text(checked['checked_at'])}"
            )
        lines.append("")


def _disclosures(lines: list[str], report: dict) -> None:
    lines.extend(["## Usage and disclosures", ""])
    usage = report["usage"]
    reported_credits = ", ".join(str(amount) for amount in usage["reported_credits"])
    lines.extend([
        f"- **Metered attempts** · {usage['metered_attempts']}",
        f"- **Reported credits** · {reported_credits or 'None reported'}",
        f"- **Assumed billed attempts** · {usage['assumed_billed']}",
    ])
    summary = report.get("disclosure_summary", {})
    for key, label in (
        ("search_providers", "Search providers"),
        ("source_fetchers", "Source fetchers"),
        ("unresolved_entities", "Unresolved entities"),
    ):
        if values := summary.get(key):
            lines.append(f"- **{label}** · {', '.join(_text(value) for value in values)}")
    for disclosure in report["disclosures"]:
        lines.append(
            f"- **Disclosure** · {_text(disclosure['operation'])} to {_text(disclosure['provider'])}"
            + (f" at {_text(disclosure['origin'])}" if disclosure.get("origin") else "")
            + (f" via {_text(disclosure['route'])}" if disclosure.get("route") else "")
        )
    lines.append("")
    if report["failures"]:
        lines.extend(["## Failed or degraded tasks", ""])
        for failure in report["failures"]:
            label = _text(failure["operation"])
            if "ordinal" in failure:
                label = f"Task {failure['ordinal'] + 1} · {label}"
            detail = failure.get("reason") or failure.get("outcome", {}).get("error")
            lines.append(f"- {label}" + (f" · {_text(detail)}" if detail else ""))
        lines.append("")


def render_report_markdown(payload: dict) -> str:
    """Render a draft or checked receipt as Markdown with its canonical report identity."""
    report = payload.get("report", payload)
    lines = [
        "# Research report",
        "",
        f"- **Report state** · {_label(payload['report_status'])}",
        f"- **Research job** · `{report['job_id']}` · {_label(report['job_status'])}",
        f"- **Report SHA-256** · `{payload['report_sha256']}`",
    ]
    if "validated_at_unix" in payload:
        lines.append(f"- **Validated at** · {_time(payload['validated_at_unix'])}")
    if approval := payload.get("approval"):
        lines.extend([
            f"- **Approved by** · {_text(approval['approved_by'])} · {_time(approval['approved_at_unix'])}",
            f"- **Approval SHA-256** · `{payload['approval_sha256']}`",
        ])
    lines.append("")
    sources: dict[str, dict] = {}
    for row in report["sources"]:
        sources.setdefault(row["snapshot_id"], row)
    numbered = {snapshot: f"Source {index}" for index, snapshot in enumerate(sources, 1)}
    _findings(lines, report["claims"], numbered)
    _sources(lines, list(sources.values()), numbered)
    if report["leads"]:
        lines.extend(["## Search leads", "", "Discovery results from search providers.", ""])
        for lead in report["leads"]:
            lines.append(f"- **{_text(lead['title'])}** · {_text(lead['provider'])} · {_link(lead['url'])}")
            if lead.get("snippet"):
                lines.append(f"  {_text(lead['snippet'])}")
        lines.append("")
    _disclosures(lines, report)
    return "\n".join(lines)

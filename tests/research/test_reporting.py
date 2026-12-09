"""Check human-readable projections of the native research report contract."""

from llmcore.research import render_report_markdown


def _report():
    support, opposition = "a" * 64, "b" * 64
    sources = [
        {
            "snapshot_id": snapshot_id,
            "url": f"https://fixture.example/{path}",
            "fetched_at": "2026-12-08T21:00:00+00:00",
            "tier": "T1_host_bytes",
            "body_sha256": digest * 64,
        }
        for snapshot_id, path, digest in ((support, "manual", "c"), (opposition, "release", "d"))
    ]
    evidence = [
        {
            "stance": stance,
            "anchor": {
                "snapshot_id": snapshot,
                "extraction_id": "e" * 64,
                "text_start": 13,
                "text_end": 30,
                "exact": phrase,
                "quote_sha256": "f" * 64,
            },
        }
        for stance, snapshot, phrase in (
            ("supports", support, "SSO is enabled"),
            ("contradicts", opposition, "SSO is disabled"),
        )
    ]
    return {
        "job_id": "1" * 32,
        "job_status": "completed",
        "report_status": "draft",
        "report_sha256": "2" * 64,
        "sources": sources,
        "claims": [
            {
                "claim_id": "3" * 64,
                "entity_id": "fixture",
                "feature_key": "sso-default",
                "statement": "The fixture enables SSO",
                "status": "contested",
                "requested_status": "supported",
                "entailment": "not_checked",
                "evidence": evidence,
                "issues": (),
            },
            {
                "claim_id": "4" * 64,
                "entity_id": "fixture",
                "feature_key": "discovery",
                "statement": "Discovery was not observed in the manual",
                "status": "not_observed",
                "examined_source_ids": [support],
                "evidence": [],
                "issues": [],
            },
        ],
        "leads": [],
        "failures": [],
        "disclosures": [{"operation": "query", "provider": "example", "route": "metered"}],
        "usage": {"metered_attempts": 2, "reported_credits": [1.0], "assumed_billed": 1},
    }


def test_markdown_preserves_both_stances_scope_and_approval():
    draft = _report()
    digest = draft.pop("report_sha256")
    receipt = {
        "report_status": "published",
        "report_sha256": digest,
        "approval_sha256": "5" * 64,
        "validated_at_unix": 0.0,
        "approval": {"approved_by": "Fixture operator", "approved_at_unix": 1.0},
        "report": draft,
    }
    markdown = render_report_markdown(receipt)
    assert "**Report state** · Published" in markdown
    assert f"**Report SHA-256** · `{digest}`" in markdown
    assert "**Approved by** · Fixture operator" in markdown
    assert "#### Supports · Source 1\n\n> SSO is enabled" in markdown
    assert "#### Contradicts · Source 2\n\n> SSO is disabled" in markdown
    assert "**Sources examined** · Source 1" in markdown
    assert "**Entailment** · Not checked" in markdown
    assert "](<https://fixture.example/manual>)" in markdown
    assert "**Reported credits** · 1.0" in markdown
    assert "**Assumed billed attempts** · 1" in markdown
    assert "**Disclosure** · query to example via metered" in markdown
    assert markdown == render_report_markdown(receipt)


def test_markdown_escapes_source_text_and_renders_flat_legacy_anchors():
    draft = _report()
    hostile = "![remote](https://external.example/image)\n<script>alert(1)</script>"
    asserted_heading = "# Injected section"
    draft["claims"][0]["statement"] = hostile + "\n" + asserted_heading
    draft["claims"][0]["evidence"] = [
        {**draft["claims"][0]["evidence"][0]["anchor"], "exact": hostile},
    ]
    draft["leads"] = [{"title": "[remote]", "url": "javascript:alert(1)", "provider": "fixture"}]
    draft["sources"] += [draft["sources"][0]]
    rendered = render_report_markdown(draft)
    assert "**Report state** · Draft" in rendered
    assert "#### Supports · Source 1" in rendered
    assert r"\!\[remote\]\(" in rendered
    assert "&lt;script&gt;" in rendered
    assert f"\n{asserted_heading}\n" not in rendered
    assert r"\# Injected section" in rendered
    assert "](<javascript:" not in rendered
    assert rendered.count("### Source 1\n") == 1
    assert rendered.endswith("\n")

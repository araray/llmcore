"""Operate native research jobs without starting a model provider."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path

from confy.loader import Config

from llmcore import LLMCore
from llmcore.exceptions import ConfigError

from .api import ReportApproval, ResearchClient
from .claims import ClaimDraft, EntityBinding
from .errors import ResearchError
from .ledger import TaskSpec
from .reporting import render_report_markdown


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m llmcore.research")
    parser.add_argument(
        "--store", type=Path, required=True, help="Directory for private research state"
    )
    parser.add_argument("--config", type=Path, help="Additional Confy TOML configuration")
    commands = parser.add_subparsers(dest="command", required=True)
    report_format = argparse.ArgumentParser(add_help=False)
    report_format.add_argument("--format", choices=("json", "md"), default="json", help="Report output format")
    start = commands.add_parser("start", help="Create a source collection job")
    start.add_argument("--query", action="append", default=[], help="Search query (repeatable)")
    start.add_argument(
        "--seed", action="append", default=[], help="Starting public URL (repeatable)"
    )
    start.add_argument(
        "--enqueue-only", action="store_true", help="Save the job without sending requests"
    )
    start.add_argument("--request-id", help="Return the same job on a retry with the same inputs")
    for name, help_text in (
        ("run", "Run available work"),
        ("status", "Print job status"),
        ("progress", "Show task counts and the next active lease expiration"),
        ("pause", "Pause admission of new attempts"),
        ("resume", "Resume a paused job and run available work"),
        ("cancel", "Cancel an active job"),
        ("events", "Print verified attempt history"),
        ("report", "Print the draft report with evidence and usage"),
    ):
        command = commands.add_parser(name, help=help_text, parents=[report_format] if name == "report" else [])
        command.add_argument("job")
        if name == "events":
            command.add_argument("--after", type=int, default=0)
    quote = commands.add_parser("quote", help="Locate an exact verified quotation")
    quote.add_argument("snapshot")
    quote.add_argument("extraction")
    quote.add_argument("text")
    validate = commands.add_parser("validate-report", parents=[report_format],
                                   help="Check and save the reviewed draft locally")
    validate.add_argument("job")
    validate.add_argument("--draft-sha256", required=True, help="Hash from the reviewed draft report")
    saved = commands.add_parser("read-validated-report", parents=[report_format],
                                help="Reopen a saved validation by its report hash")
    saved.add_argument("job")
    saved.add_argument("report_sha256")
    publish = commands.add_parser("publish-report", parents=[report_format],
                                  help="Approve and print a validated report")
    publish.add_argument("job")
    publish.add_argument("--approve-sha256", required=True, help="Exact report hash this operator approves")
    publish.add_argument("--approved-by", required=True, help="Operator name to record on the approval")
    published = commands.add_parser("read-published-report", parents=[report_format],
                                    help="Print an approved report from its saved receipt")
    published.add_argument("job")
    published.add_argument("report_sha256")
    revalidate = commands.add_parser("revalidate", help="Check whether an archived host-direct source has changed")
    revalidate.add_argument("snapshot")
    recheck = commands.add_parser("recheck-citation", help="Compare one quote with a retained source revalidation")
    recheck.add_argument("snapshot")
    recheck.add_argument("extraction")
    recheck.add_argument("revalidation")
    recheck.add_argument("quote_sha256")
    recheck.add_argument("--start", type=int, required=True)
    recheck.add_argument("--end", type=int, required=True)
    admit = commands.add_parser("admit-source", help="Add a refreshed snapshot to a job's draft evidence")
    admit.add_argument("job")
    admit.add_argument("snapshot")
    admit.add_argument("revalidation")
    claim = commands.add_parser("claim", help="Check a JSON claim draft against collected sources")
    claim.add_argument("job")
    claim.add_argument("draft", type=Path)
    claim.add_argument("--request-id", help="Recover the original verdict for the same claim and request id")
    read_claim = commands.add_parser("read-claim", help="Recheck one recorded research claim")
    read_claim.add_argument("job")
    read_claim.add_argument("claim_id")
    return parser


def _config(path: Path | None) -> Config:
    user = Path("~/.config/llmcore/config.toml").expanduser()
    paths = [str(user)] if user.is_file() else []
    if path is not None:
        if not path.is_file():
            raise ValueError("The given config file does not exist")
        paths.append(str(path))
    return Config(
        defaults=LLMCore._load_package_defaults(),
        file_paths=paths or None,
        prefix="LLMCORE",
    )


async def _run(client: ResearchClient, args: argparse.Namespace) -> tuple[object, int]:
    command = args.command
    if command == "quote":
        anchors = await client.find_verified_citations(args.snapshot, args.extraction, args.text)
        return [asdict(anchor) for anchor in anchors], 0
    if command == "revalidate":
        checked = await client.revalidate_source(args.snapshot)
        page = checked.current.extraction if checked.current is not None else None
        return {
            **asdict(checked.receipt), "checked_at": checked.receipt.checked_at.isoformat(),
            **({"extraction_id": page.extraction.extraction_id} if page is not None else {}),
        }, 0
    if command == "recheck-citation":
        checked = await client.recheck_citation(
            args.snapshot, args.extraction, args.start, args.end, args.quote_sha256, args.revalidation,
        )
        return asdict(checked), 0
    if command == "admit-source":
        return await client.admit_revalidated_source(args.job, args.snapshot, args.revalidation), 0
    ledger = client.ledger
    if command == "start":
        job_id = client.create_job(
            tuple(
                [TaskSpec("search", query) for query in args.query]
                + [TaskSpec("fetch", url) for url in args.seed]
            ),
            request_id=args.request_id,
        )
        if args.enqueue_only:
            return {"job_id": job_id, "status": ledger.status(job_id)}, 0
        status = await client.run(job_id)
    else:
        job_id = args.job
        if command == "progress":
            return asdict(await client.job_progress(job_id)), 0
        if command == "report":
            return await client.report(job_id), 0
        if command == "validate-report":
            return await client.validate_report(job_id, draft_sha256=args.draft_sha256), 0
        if command == "read-validated-report":
            return await client.read_validated_report(job_id, args.report_sha256), 0
        if command == "publish-report":
            return await client.publish_report(
                job_id, approval=ReportApproval(args.approve_sha256, args.approved_by),
            ), 0
        if command == "read-published-report":
            return await client.read_published_report(job_id, args.report_sha256), 0
        if command == "read-claim":
            return await client.read_claim(job_id, args.claim_id), 0
        if command == "claim":
            try:
                data = json.loads(args.draft.read_text(encoding="utf-8"))
                draft = ClaimDraft.from_dict(data["draft"])
                entity = EntityBinding.from_dict(data["entity"]) if data.get("entity") else None
            except (OSError, ValueError, TypeError, KeyError):
                raise ValueError(
                    "Read a JSON document containing a claim draft and optional entity binding"
                ) from None
            claim_id, check = await client.propose_claim(job_id, draft, entity, request_id=args.request_id)
            return {"claim_id": claim_id, **asdict(check)}, int(bool(check.issues))
        if command == "events":
            return [asdict(event) for event in ledger.events(job_id, after=args.after)], 0
        if command == "cancel":
            await client.cancel(job_id)
        if command == "pause":
            ledger.pause(job_id)
        if command == "resume":
            status = (await client.resume(job_id)).job_status
        else:
            status = await client.run(job_id) if command == "run" else ledger.status(job_id)
    return {"job_id": job_id, "status": status}, int(status == "failed")


async def _dispatch(client: ResearchClient, args: argparse.Namespace) -> tuple[object, int]:
    try:
        return await _run(client, args)
    finally:
        await client.aclose()


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        client = ResearchClient.from_config(args.store, _config(args.config))
        payload, result_code = asyncio.run(_dispatch(client, args))
    except (ResearchError, ConfigError, ValueError) as error:
        parser.exit(1, f"Research error: {error}\n")
    except KeyboardInterrupt:
        return 130
    if getattr(args, "format", "json") == "md":
        print(render_report_markdown(payload), end="")
    else:
        print(json.dumps(payload, ensure_ascii=True, indent=2))
    return result_code


if __name__ == "__main__":
    raise SystemExit(main())

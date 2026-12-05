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

from .api import ResearchClient
from .errors import ResearchError
from .ledger import TaskSpec


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m llmcore.research")
    parser.add_argument(
        "--store", type=Path, required=True, help="Directory for private research state"
    )
    parser.add_argument("--config", type=Path, help="Additional Confy TOML configuration")
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start", help="Create a source collection job")
    start.add_argument("--query", action="append", default=[], help="Search query (repeatable)")
    start.add_argument(
        "--seed", action="append", default=[], help="Starting public URL (repeatable)"
    )
    start.add_argument(
        "--enqueue-only", action="store_true", help="Save the job without sending requests"
    )
    for name, help_text in (
        ("run", "Run available work"),
        ("status", "Print job status"),
        ("pause", "Pause admission of new attempts"),
        ("resume", "Resume a paused job and run available work"),
        ("cancel", "Cancel an active job"),
        ("events", "Print verified attempt history"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("job")
        if name == "events":
            command.add_argument("--after", type=int, default=0)
    quote = commands.add_parser("quote", help="Locate an exact verified quotation")
    quote.add_argument("snapshot")
    quote.add_argument("extraction")
    quote.add_argument("text")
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
        anchors = await client.find_in_snapshot(args.snapshot, args.extraction, args.text)
        return [asdict(anchor) for anchor in anchors if await client.verify_citation(anchor)], 0
    ledger = client.ledger
    if command == "start":
        job_id = client.create_job(
            tuple(
                [TaskSpec("search", query) for query in args.query]
                + [TaskSpec("fetch", url) for url in args.seed]
            )
        )
        if args.enqueue_only:
            return {"job_id": job_id, "status": ledger.status(job_id)}, 0
        status = await client.run(job_id)
    else:
        job_id = args.job
        if command == "events":
            return [asdict(event) for event in ledger.events(job_id, after=args.after)], 0
        if command == "cancel":
            await client.cancel(job_id)
        if command == "pause":
            ledger.pause(job_id)
        if command == "resume":
            ledger.resume(job_id)
        status = await client.run(job_id) if command in {"run", "resume"} else ledger.status(job_id)
    return {"job_id": job_id, "status": status}, int(status == "failed")


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        client = ResearchClient.from_config(args.store, _config(args.config))
        payload, result_code = asyncio.run(_run(client, args))
    except (ResearchError, ConfigError, ValueError) as error:
        parser.exit(1, f"Research error: {error}\n")
    except KeyboardInterrupt:
        return 130
    print(json.dumps(payload, ensure_ascii=True, indent=2))
    return result_code


if __name__ == "__main__":
    raise SystemExit(main())

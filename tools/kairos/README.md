# Scheduled jobs that keep llmcore's data current

kairos workflow definitions, versioned here because they describe how this
repo's packaged data gets refreshed. The code they invoke lives in a separate
tool: these jobs reach out to the network on a timer, and that dependency
does not belong inside the library.

The copies here are machine-neutral — they call the tool from `PATH` and let
it locate the card tree. A deployment will usually want absolute paths and a
logging wrapper; keep those in the installed copy.

## pricewatch.yaml

Kairos runs this workflow every four hours at minute 17. `fetch` reads
vendor APIs and pricing pages. `publish` updates the packaged cards, commits
changes and pushes them to the configured upstream branch. `gpu-index`
records compute rates independently.

The template uses the installed package's card tree. For a development
checkout, configure both card steps to use `pricewatch --card-repo PATH`
before the subcommand. This reads and publishes in temporary clones of
origin/main, keeping the developer's branch, index and working tree intact.
Keep deployment paths and credential loading in the installed workflow.

View the plan and history with the same configuration the daemon uses.

```bash
kairos -c "$KAIROS_CONFIG" workflows show pricewatch
kairos -c "$KAIROS_CONFIG" runs list --workflow pricewatch
```

A manual `kairos -c "$KAIROS_CONFIG" workflows run pricewatch` can push
changes. To check the candidate first, use `pricewatch --card-repo PATH
publish --max-age-days 2 --dry-run` after a successful fetch.

### Failure handling

Keep `jobs` as a mapping keyed by job name. The `needs: [fetch]` edge
allows publishing only after the current fetch succeeds. A condition on
`job("fetch").last_success` would check an earlier run.

A mass disappearance of models can signal a changed vendor page. Inspect
the fetch diagnostics and the held snapshot against the vendor source.
The last accepted snapshot remains in force until the gate passes. The
publisher also rejects snapshots older than two days.

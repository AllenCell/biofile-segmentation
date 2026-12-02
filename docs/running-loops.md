# Running Loops (Automation)

BFS ships three **loops** — repeatable tasks you run on a cadence instead of by hand:

| Loop | Command | What one pass does |
|---|---|---|
| **Dataset watcher** | `/process-datasets` | Turn new dataset-tracking GitHub issues into finished `bfs batch` runs (+ optional label-free training). |
| **PR babysitter** | `/babysit-prs` | Drive open pull requests toward green CI + resolved review comments. |
| **PR pruner** | `/pr-pruner` | Surface (and, with confirmation, close) stale pull requests. |

Every loop runs in one of two **modes**:

- **Interactive** — you invoke it in a live Claude Code session; it asks questions, reports findings, and waits for you at decision points.
- **Autonomous** — it runs unattended on a cadence, making every decision from a config/policy with no human in the loop.

This page is the end-to-end walkthrough for both. Start with the `/loop` mechanic (shared by all three), then jump to the loop you want.

---

## The `/loop` mechanic (shared)

`/loop` re-invokes a command on a schedule **inside the current Claude Code session**:

```
/loop <interval> <command>      # fixed cadence, e.g. every 30 minutes
/loop <command>                  # self-paced — Claude picks the next wake-up itself
```

Examples:

```
/loop 1h  /process-datasets --auto
/loop 30m /babysit-prs
/loop 1h  /pr-pruner
```

**Properties and limits:**

- **Supervised, not durable.** The loop lives in the session. It survives context summarization but **dies when the session ends**, and Claude Code sessions have a **7-day cap**. Good for "watch this with me today"; not for "run forever on a server."
- **One pass per tick.** Each interval is one full invocation of the command. Never `sleep`-poll inside a tick — the next interval *is* the next tick.
- **Full agent reasoning every tick.** Because it runs in a session, it has the GitHub **MCP tools** and can reason about ambiguity (and escalate to you when a decision is genuinely yours).
- **To stop it:** tell Claude "stop the loop" (or end the session). Nothing is left running afterward.

For work that must **survive a closed laptop**, you need the durable OS-timer tier — that's the autonomous dataset watcher below, which runs as a headless shell script under `cron`/`systemd` with **no Claude session at all**.

**Durability ladder** (least → most durable):

| Tier | Runs in | Survives session end? | GitHub access |
|---|---|---|---|
| One-shot | your session | — (single pass) | MCP |
| `/loop` (supervised) | your session | ❌ (7-day cap) | MCP |
| `cron` / `systemd` (durable) | headless host, no Claude | ✅ | REST + `GITHUB_TOKEN` |

---

## Loop A — Dataset watcher (`/process-datasets`)

Turns dataset-tracking GitHub issues (title = plate barcode) into finished BFS runs. Full feature reference: [Process Datasets from GitHub Issues](process-datasets.md). This section is the **loop** setup for all three tiers.

### A1. Interactive (supervised, one pass)

Run it in a session and answer the prompts (scope, params CSV, run target, state tracking):

```
/process-datasets 69-76                     # explicit issue range
/process-datasets --label dataset --skip-done   # every open 'dataset' issue not yet done
/process-datasets 69-76 --target beaker     # dispatch to Beaker instead of local
/process-datasets 69-76 --dry-run           # parse + FMS preview only, run nothing
```

Per barcode it: reads the issue → previews position count + channel layout → writes the filelist + a per-plate params CSV → runs `bfs tune analyze` → launches `bfs batch`/`bfs beaker` → records state. At each checkpoint it reports and waits for you.

### A2. Supervised loop (`/loop`)

Same steps, on a cadence, still in your session — but non-interactive per tick (`--auto` reads the config instead of prompting):

```
/loop 1h /process-datasets --auto
```

`--auto` reads `~/.bfs-issue-watcher/config.json` (below) and applies the **auto-skip** policy instead of stopping to ask. Because it runs in a session it uses the GitHub MCP tools. Dies with the session (7-day cap) — for "watch the queue with me today."

### A3. Autonomous durable watcher (cron / systemd) — full walkthrough

This is the only tier that survives a closed laptop. It runs **headless on the GPU/data host** (where `bfs`, the `\\allen` mounts, and the GPU live — the cloud can't run `bfs batch`), so there is **no Claude session and no MCP**: GitHub state goes through `bfs2/tools/github_issue_state.py` (REST + a `GITHUB_TOKEN`), and every interactive stop-and-ask is replaced by an auto-skip policy.

#### Prerequisites

| Requirement | Notes |
|---|---|
| **`GITHUB_TOKEN`** | An SSO-authorized PAT with `issues:read` + `issues:write` on the tracker repo. Exported in the watcher's environment (see cron/systemd below). |
| **`bfs` CLI on `PATH`** | The host must run `bfs batch` locally. |
| **`aicsfiles` reachable** | For the FMS barcode query (see the [feature doc](process-datasets.md) prerequisites). |
| **A tuned `processing_parameters.csv`** | From `/tune-pipeline`; its channel indices get remapped per plate. |
| **GPU + `\\allen` mounts** | Local processing needs both. |

#### Step 1 — Write the config

Copy the template and edit it:

```bash
mkdir -p ~/.bfs-issue-watcher
cp scripts/templates/bfs-issue-watcher.config.json ~/.bfs-issue-watcher/config.json
$EDITOR ~/.bfs-issue-watcher/config.json
```

The config drives every unattended decision. Annotated example (JSON has no comments; the `_help_*` keys are documentation the watcher ignores):

```jsonc
{
  "repo": "AllenCell/lumenoid-program",   // issue tracker
  "scope": "label",                        // process issues by label
  "label": "dataset",                      // the label to match
  "skip_done": true,                       // drop issues already marked bfs-done/-processing

  "params_csv": "/allen/aics/.../configs/processing_parameters.csv",  // REQUIRED, tuned base config
  "stages": "preprocess,segment,features,track,plugins,postprocess",
  "output_root": "/data/project",          // outputs land in <output_root>/<barcode>/
  "target": "local",                       // 'local' (bfs batch) or 'beaker' (bfs beaker spec)
  "file_types": "nd2,czi",                 // FMS file types that count as positions
  "exclude_channels": "cam2 back,dummy,em b525/50",  // channel NAMES dropped as empty
  "variants": "windows,linux,beaker",      // path forms to emit

  "state_mode": "labels",                  // 'local' | 'labels' | 'both'
  "state_file": "~/.bfs-issue-watcher/processed.json",

  // In --auto there is no human to stop-and-ask. Each policy is:
  //   'flag' = skip + record + comment bfs-failed   |   'skip' = skip silently
  "auto_skip": {
    "zero_position": "flag",
    "validation_error": "flag",
    "missing_role": "flag"
  },

  // Chain label-free training after bfs batch. enabled=false to process only.
  "training": {
    "enabled": true,
    "target": "local",
    "compartments": "nuclei,cell",
    "scope": "both",
    "init_nuclei": "/models/labelfree/Nikon_40x_WI_case1/nuclei/epoch_590.ckpt,...",
    "init_cell":   "/models/labelfree/Nikon_40x_WI_case1/cell/epoch_707.ckpt,...",
    "output_dir": "/data/training",
    "gpu_devices": "0,1"
  },

  // Only used when target=beaker (batch) or training.target=beaker. workspace required to submit.
  "beaker": {
    "cluster": "ai2/jupiter-cirrascale-2",
    "budget": "ai2/bfs2",
    "workspace": "ai2/bfs2",
    "gpu_count": 8,
    "gpu_type": "h100",
    "num_nodes": 1,
    "projects_source": "",
    "zoo_source": ""
  }
}
```

**`state_mode` governs write-back to the shared tracker.** Use `local` to only dedupe against a local file (no issue labels touched); `labels`/`both` to write `bfs-processing` → `bfs-done`/`bfs-failed` labels and comments (opt-in — this touches a shared program tracker).

#### Step 2 — Install and read the tick script

```bash
cp scripts/watcher_tick.sh ~/.bfs-issue-watcher/watcher_tick.sh
chmod +x ~/.bfs-issue-watcher/watcher_tick.sh
less ~/.bfs-issue-watcher/watcher_tick.sh   # READ IT before scheduling
```

One tick does Steps 1→7 headless: discover the queue via `github_issue_state.py` → parse each issue → build filelists + per-plate params from FMS → `bfs tune analyze` → `bfs batch` (or `bfs beaker spec`) → optional label-free training → record the outcome. Titles are reduced to a safe path segment (a title with `/` or `..` can't escape `output_root`), and each failure case branches on your `auto_skip` policy.

#### Step 3 — Dry-run it once by hand

Before scheduling anything, run a single tick manually and read the log:

```bash
export GITHUB_TOKEN=ghp_...        # the SSO-authorized PAT
~/.bfs-issue-watcher/watcher_tick.sh
```

It prints `[watcher <ts>] N processable issue(s)` and processes each. `N processable issue(s) … nothing to do` with an empty queue means the wiring is correct; a config or token problem fails loudly here (missing config, unset `GITHUB_TOKEN`) rather than silently at 6am.

#### Step 4 — Schedule it (pick one)

A long batch must never let the next tick double-launch, so **guard every tick with `flock -n`**.

**cron:**

```cron
# Daily at 06:00 — one guarded tick, appending to a log.
0 6 * * * GITHUB_TOKEN=ghp_... flock -n ~/.bfs-issue-watcher/.lock \
    ~/.bfs-issue-watcher/watcher_tick.sh >> ~/.bfs-issue-watcher/watcher.log 2>&1
```

**systemd `--user` timer** (survives across logins with `loginctl enable-linger`):

```ini
# ~/.config/systemd/user/bfs-watcher.service
[Unit]
Description=BFS dataset watcher tick

[Service]
Type=oneshot
Environment=GITHUB_TOKEN=ghp_...
ExecStart=/usr/bin/flock -n %h/.bfs-issue-watcher/.lock %h/.bfs-issue-watcher/watcher_tick.sh
```

```ini
# ~/.config/systemd/user/bfs-watcher.timer
[Unit]
Description=Run the BFS dataset watcher daily

[Timer]
OnCalendar=*-*-* 06:00:00
Persistent=true

[Install]
WantedBy=timers.target
```

```bash
loginctl enable-linger "$USER"                 # let the timer run while logged out
systemctl --user daemon-reload
systemctl --user enable --now bfs-watcher.timer
```

> Keep `GITHUB_TOKEN` out of world-readable files. For systemd prefer `EnvironmentFile=%h/.bfs-issue-watcher/env` (mode `600`) over an inline `Environment=` line.

#### Step 5 — Verify it's working

```bash
tail -f ~/.bfs-issue-watcher/watcher.log          # cron: watch ticks land
systemctl --user list-timers bfs-watcher.timer    # systemd: next/last fire time
journalctl --user -u bfs-watcher.service -e        # systemd: last tick's output
```

When `state_mode` includes `labels`, also confirm issues gain `bfs-processing` → `bfs-done`/`bfs-failed` and a result comment. The `state_file` (`processed.json`) accumulates completed barcodes so a broken input isn't retried forever.

#### Step 6 — Stop / disable it

```bash
crontab -e                                        # cron: delete the line
systemctl --user disable --now bfs-watcher.timer  # systemd: stop + disable
```

#### Auto-skip policy (why the watcher never blocks)

Unattended, there is no human to hand-fix a bad input, so **a loop must never block on a stop-and-ask.** Each case is `flag` or `skip`:

| Case | Trigger | `flag` (default) | `skip` |
|---|---|---|---|
| `zero_position` | FMS returns 0 positions / unresolved barcode | skip + `bfs-failed` comment | skip silently |
| `validation_error` | `bfs tune analyze` reports ERRORs | skip + `bfs-failed` comment | skip silently |
| `missing_role` | Channel layout missing a required role | skip + `bfs-failed` comment | skip silently |

Use `skip` on a shared, SSO-gated tracker where noisy failure comments aren't wanted; `flag` everywhere you want the failure recorded so it's visible and not retried.

#### `github_issue_state.py` (the no-MCP GitHub layer)

The durable tier can't use the MCP tools, so the tick script calls this REST helper (it needs `GITHUB_TOKEN`):

```bash
# List processable open issues as JSON (what the tick consumes)
python -m bfs2.tools.github_issue_state list --repo <owner/repo> --label dataset \
    --skip-done --state-file ~/.bfs-issue-watcher/processed.json

# Record an outcome (status label + comment) on an issue
python -m bfs2.tools.github_issue_state record --repo <owner/repo> --number 70 \
    --outcome done --comment "processed -> /data/project/3500008806"
```

`--outcome` is one of `claim` (adds `bfs-processing`), `done` (swaps to `bfs-done`), or `failed` (swaps to `bfs-failed`).

---

## Loop B — PR babysitter (`/babysit-prs`)

Drives open pull requests toward green CI + resolved review comments, one pass per invocation. Reference: `.claude/commands/babysit-prs.md`.

```
/loop 30m /babysit-prs      # every 30 min, sweep your open PRs
/babysit-prs 512            # one pass over a single PR
/babysit-prs                # one pass over all your open PRs
```

Each pass, per PR: reads check state → fixes CI failures at the root cause and pushes → addresses each CodeRabbit inline comment (fix-and-push, or reply why it doesn't apply) → refreshes a single status-checklist comment. It merges **only** when the full gate is clean — every blocking check green (Lint, Test Linux/Windows, Docs, Codecov; docker is non-blocking), every CodeRabbit comment resolved, and a *genuine* (non-rate-limited) review has run — **and only if you asked it to merge**. Ambiguous or large-refactor fixes escalate to you rather than guessing.

Repo scope is `derekthirstrup/BFS` (not SSO-gated, so `gh` works here). This is the same logic as the session's "Handling PR Activity Events" flow, packaged as a repeatable command — so `/loop /babysit-prs` and PR-activity subscriptions cover the same ground two ways.

---

## Loop C — PR pruner (`/pr-pruner`)

Surfaces stale open pull requests and, **with confirmation**, closes them. **Report-only by default.** Reference: `.claude/commands/pr-pruner.md`.

```
/loop 1h /pr-pruner         # hourly: report stale PRs (no closing)
/pr-pruner --stale 30d      # set the staleness window (default 21d)
/pr-pruner --close          # actually close the flagged ones (still confirms first)
```

A PR is a prune candidate only when it's open, non-draft, has had no real (non-bot) activity within the window, isn't a release-please PR, and carries no `keep`/`pinned`/`blocked` label. With `--close` it uses `AskUserQuestion` to confirm which to close (never batch-closes), and closes each with a courteous "reopen anytime" note. If nothing is stale, the tick is silent.

---

## Choosing a loop and cadence

| You want to… | Use |
|---|---|
| Process a known set of issues now, watching each step | `/process-datasets <scope>` (interactive) |
| Watch the dataset queue during a work session | `/loop 1h /process-datasets --auto` |
| Process new datasets unattended, indefinitely | Durable `cron`/`systemd` watcher (§A3) |
| Keep your PRs green while you work | `/loop 30m /babysit-prs` |
| Periodically tidy the PR queue | `/loop 1h /pr-pruner` (report-only) |

**Cadence rule of thumb:** match the interval to how fast the underlying state changes and how expensive a tick is. Dataset ticks launch multi-hour GPU batches → daily. PR babysitting reacts to CI + reviews → 30 min. PR pruning is slow-moving → hourly or slower. Never set an interval shorter than a tick's own runtime.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Watcher exits `no config at …` | Copy `scripts/templates/bfs-issue-watcher.config.json` → `~/.bfs-issue-watcher/config.json`. |
| Watcher exits `set GITHUB_TOKEN …` | Export an SSO-authorized PAT in the tick's environment (cron `VAR=… cmd`, systemd `Environment=`/`EnvironmentFile=`). |
| Two ticks running at once / double-launch | The `flock -n` guard is missing from the schedule line — add it. |
| Issues never leave `bfs-processing` | `state_mode` didn't reach `done` — check the tick log for the failing stage; a flagged input stays recorded so it isn't retried. |
| A broken barcode is retried every tick | It isn't being flagged/recorded — confirm `auto_skip` isn't all `skip`, or that `state_mode` writes back. |
| `/loop` stopped overnight | Supervised loops die with the session (7-day cap). Move to the durable `cron`/`systemd` tier (§A3). |
| Supervised loop can't reach the SSO tracker | In-session loops use the MCP tools (need an SSO session); the durable tier uses `github_issue_state.py` + `GITHUB_TOKEN` instead. |

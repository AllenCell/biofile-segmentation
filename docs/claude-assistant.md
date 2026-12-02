# Ask Claude to set up your analysis

Describe your images and what you want to measure in plain language, and Claude inspects
the data, sets up each page, tests the settings on a small subset and, when you ask, runs
the pipeline. You watch it work: it opens each page and changes the widgets there, and
explains every value it sets.

## What you need

- [Claude Code](https://claude.com/claude-code) installed on the machine that runs BFS2,
  signed in with `claude auth login` (a Claude subscription) or with `ANTHROPIC_API_KEY`
  set in the environment BFS2 starts from.
- BFS2 holds no key and makes no model call itself: each message starts your local
  `claude` in print mode. Press **Check sign-in** to confirm the sign-in works.

## How it works

1. On **Home**, pick a **Model** and **Effort** (leave either on *CLI default* to use Claude
   Code's own setting; the choice is remembered per project) and press **Open Claude
   window**. It opens the conversation in a new browser tab: put it beside the BFS2 tab.
   Home also keeps a compact chat (the latest exchange and a prompt box) for a single screen.
2. Claude works through BFS2's tools only. It cannot run shell commands, read other files
   or browse the web. Its steps appear under the reply while it works.
3. **Claude changes settings as it goes.** It opens the page that owns them, so the BFS2
   tab follows it and you see each widget change. A banner at the top of that page lists
   every setting Claude changed there: the value before, the value now, why, and the
   evidence it came from (for example `bfs_inspect_data: voxel_size_z_um`). Tick settings
   and press **Undo** to restore them (a setting you edited again since is left alone), or
   **Keep, hide these**. Each write keeps a backup of the parameters CSV.
4. **Typing while Claude works?** Switch off *Follow Claude to each page* in the sidebar. The
   tab then stays where you are and offers **Go to <page>** when Claude opens one: opening
   another page drops an entry you have not committed yet (Enter or leaving the field). Claude's
   settings are still saved and listed on their pages; a setting Claude changes while you are
   editing that same field takes Claude's value (Undo restores it).
5. Prefer to approve each change first? Switch off *Apply Claude's settings as it goes*;
   changes then wait on Home for **Apply** or **Reject**.
6. Follow-up messages continue the same conversation. **New chat** starts over.

## What Claude can run

| Tool | What it does |
|---|---|
| Check setup | Required values that are empty, metadata mismatches, empty outputs (`bfs tune analyze`) |
| Preprocessing contrast | Preprocesses a subset (optionally sweeping settings such as `selfcal_black_k` or `selfcal_headroom`) and reports, per step and channel, the share of pixels saturated or at 0, P1/P50/P99.9 and the range used, plus the batch-norm Constant Rescaling recast the denoise statistics imply |
| Tuning sweep | Grid over segmentation parameters: the subset is preprocessed once, then each combination is segmented and ranked by object counts |
| Tracking auto-tune | Estimates tracking parameters from segmentation masks, with confidence and rationale |
| Recipes | Find, apply and save recipes, and record known-bad settings (see below) |
| Pipeline run | `bfs batch` with the saved parameters. A *trial* (a few files, timepoints or one scene) writes to a new `assistant_trials/<name>/` and leaves the project's outputs alone; it adds the stages the requested ones need, since the subset is cut at preprocessing. A full run writes to the project |

Runs, sweeps and auto-tunes are background jobs: they appear in the sidebar, survive a
page reload, and keep going after Claude replies. **Stop Processing** (on Home and in the Claude window) ends a run
(with everything it started) or a sweep (before its next combination); the tracking
auto-tune always finishes. Claude will not start a run while other
background work for the project is running.

Figures in Claude's replies come from these tools, from file metadata or from you. An
object count is not a quality score: review results on the Visualize page before a full run.

## Recipes: settings reused across sessions

Claude does not remember earlier conversations. BFS2 keeps what worked instead, and gives
Claude the list with every message.

- **Every run is logged.** Each pipeline run Claude starts is recorded with the parameters
  it used, the dataset's fingerprint, the software and GPU, and an outcome: `ok`, `failed`
  (a stage or file failed), `qc_fail` (it finished but missed a QC threshold) or `stopped`.
- **Fingerprint.** Read from file metadata, no pixels: channel count and names, voxel
  size, stack shape (Z, Y, X) and frame interval. BFS2 does not read the objective or
  instrument from files yet, so voxel size and channel names stand in for them.
- **Recipes.** After a run of new settings ends `ok`, Claude offers to save them as a
  *candidate* recipe (`bfs_propose_recipe`). A run that failed or missed QC cannot become
  one. **Only you validate a recipe**: in the Claude window, open *Recipes*, pick it and
  press **Validate**. BFS2 first checks that its run still passes the QC thresholds.
  **Retire** stops Claude offering one.
- **Reuse.** For new data Claude calls `bfs_find_recipe` first:
  - a *strong* match (same kind of data within tolerance) that you validated is applied
    as it is and checked with one small trial, with no re-optimization;
  - a *weak* match (same channel count; each difference is listed), a candidate, or a
    recipe recorded in a different environment is a starting point. Claude names the
    differences, runs a trial and changes only what the trial shows is wrong.

  The environment check compares the BFS2 version (and commit), GPU, Cellpose, PyTorch
  and TensorRT versions and any custom model file with those of the recipe's last
  successful run. Any change comes with a warning that some re-optimization may be needed.
- **A recipe holds processing settings only**: cropping method, preprocessing, denoise,
  segmentation, features, classification and tracking. The input, channel roles,
  calibration, crop box and pipeline toggles are always set from the data in hand.
  Applying a recipe goes through the same banners and Undo as any change Claude makes.
- **Known-bad settings.** When settings make a run fail, Claude can record them
  (`bfs_mark_known_bad`). They come back with every lookup for the same kind of data.

Later runs record which recipe they used and any setting changed since; only runs that
used a recipe unchanged count toward it.

**Presets.** A validated recipe that has run cleanly again (by default at least two runs
`ok` and no failures, set under `preset` in `config.json`) becomes a *preset* you can use
without Claude: on the **Pipeline** page open *Presets*, pick one, check the settings it
would change and press **Apply preset**, or run `bfs presets --apply <id> --params-csv
<file>` (see the [CLI guide](cli.md#presets-validated-recipes)). Like a recipe, a preset
sets processing settings only.

**Provenance.** Applying a recipe or preset records its id in the parameters file
(`recipe_id`). Each OME-Zarr store the Postprocess stage writes then carries, under
`bfs.run` in its metadata:

- `params_sha256`: a digest of the parameters the run used;
- `recipe_id`, `recipe_sha256` and `recipe_modified_params`: the recipe, its saved settings,
  and every setting changed since it was applied;
- `run_id`, when Claude started the run, naming its log in the store.

The Postprocess stage converts through per-position folders, which is how BFS2 lays out
its outputs. Folders of loose files and timepoint-combined stores get no `bfs` block yet.

The store is a folder of plain files, `~/.bfs/memory` by default. Set `BFS_MEMORY_DIR`
to a network share (or a git working copy, for an audit trail) to share recipes between
workstations and users:

- `config.json`: match tolerances and QC thresholds. The only threshold by default is
  at least one object per mask, as a placeholder: set yours.
- `index.md`: one line per recipe
- `recipes/<id>.json` and `.csv`: fingerprint, environment, status, notes, and the parameters
- `runs/<date>/<run_id>.json` and `.csv`: each run and its parameters, with `.files.csv`,
  the file list it read
- `known_bad.jsonl`

Files are replaced atomically and run counts are derived from the run logs, so two
workstations logging runs at once cannot overwrite each other's counts.

### Recipes shipped with BFS2

The [training guides](workflows/training/index.md) come with **shipped recipes** in
`bfs2/recipe_library/<id>/`, one per guide, each bound to the guide's example dataset:

- `params.csv`: the processing settings;
- `example_params.csv`: the example dataset's own settings (channels, calibration, crops);
- `file_list.csv`: its inputs, as `s3://` or `https://` URLs;
- `recipe.json`: status, revision, the dataset, the guide, and the evidence its author
  recorded (validation counts, the QC of the run it came from, the environment).

A shipped recipe is found, applied and counted like your own, and is read-only: you
cannot validate or retire it. A *draft* holds a guide's starter settings and has not been
run to a validated result yet; treat it like a candidate. To run a guide's example:

```bash
bfs recipes list
bfs recipes check 40x-spinning-disk-seg-track     # can this machine read its inputs?
bfs recipes prepare 40x-spinning-disk-seg-track my-40x
```

`prepare` writes a project whose parameters and file list run the example as its author
did, and prints the `bfs batch` command. Data that is not public yet needs AWS credentials
in the environment; BFS2 reads `s3://` anonymously when none are set.

A guide's author makes its shipped recipe on the workstation with the example data, using
the `/author-recipe` command in `.claude/commands/`: run the example headless through the
assistant's tools, validate the result in the Claude window, then
`bfs recipes export <your recipe> --as-id <guide>`. Export refuses a recipe whose file list
or settings name a path on the author's machine.

`bfs assistant_mcp --project <folder>` serves the Claude window's tools over stdio, so a
Claude Code session can use them too:
`claude mcp add bfs -- bfs assistant_mcp --project /path/to/project`.

## Denoise contrast: self-calibrated by default

New projects denoise with the **self-calibrated** recast (`denoise_method = selfcal`): each
position's contrast stretch is computed in one pass and held constant across its
timepoints. Its `selfcal_*` settings on the Preprocess page trade clipping against range;
ask Claude to check the contrast when bright nuclei saturate or dim nuclei disappear. When
several plates or positions must share one intensity scale, use **Constant Rescaling** with
the batch-norm recast (Preprocess page, *Optimize contrast*; Claude reports the same values).

## Files it writes

In the project folder (recipes and run logs are in the memory store, see above):

- `.bfs_assistant/state.json`: conversation history, pending proposals, the changes listed
  on each page, model and effort
- `.bfs_assistant/changes.jsonl`: every applied, rejected or undone change, with its reason and evidence
- `.bfs_assistant/run_*.log`: output of each pipeline run Claude started
- `paths_csv/<name>.csv`: file lists Claude built for multi-file projects
- `tuning/assistant_*`: tuning sweep and preprocessing-contrast outputs (`ranking.csv` for sweeps)

## Settings

| Environment variable | Effect |
|---|---|
| `BFS_ASSISTANT_MODE=off` | Turns the assistant off |
| `BFS_ASSISTANT_COMMAND` | How to start Claude Code, for example `npx claude` (default `claude`) |
| `BFS_MEMORY_DIR` | Where recipes and run logs are kept (default `~/.bfs/memory`) |
| `ANTHROPIC_API_KEY` | Bill an API key instead of the signed-in account (runs Claude Code with `--bare`) |

## For developers

The assistant runs `claude -p` from `<project>/.bfs_assistant/cli/` with hooks switched off
and only the `mcp__bfs__*` tools allowed. The repo's `CLAUDE.md`, skills and hooks never
reach it. Its working procedure is `SYSTEM_PROMPT` in `bfs2/ui/assistant/router.py`, and the
recipe list is added to each message by `build_prompt`.

# Ask Claude to set up your analysis

Describe your images and what you want to measure in plain language, and Claude inspects
the data, sets up each page, tests the settings on a small subset and, when you ask, runs
the pipeline. You watch it work: it opens each page and changes the widgets there, and
explains every value it sets.

## Setup

You need three things: a Claude account, the **Claude Code** command-line program on the
computer that runs BFS2, and one sign-in. It takes about five minutes and you only do it
once per computer. You do **not** need WSL, Python or any programming experience.

**Account.** Claude Code works with a paid Claude plan (Pro, Max, Team or Enterprise) or
an Anthropic Console account (pay per use). A free Claude account cannot sign in.

**Already have the Claude desktop app?** Install Claude Code anyway. BFS2 starts the
`claude` command-line program itself, and the desktop app is not documented to provide it.
The two work side by side.

### On Windows

1. **Open PowerShell.** Click **Start**, type `PowerShell`, and click **Windows
   PowerShell**. A window with a blue or black background and a blinking cursor opens.
   You do not need "Run as administrator".
2. **Install Claude Code.** Copy this line, paste it into the PowerShell window
   (right-click pastes), and press **Enter**:

   ```powershell
   irm https://claude.ai/install.ps1 | iex
   ```

   It downloads and installs Claude Code for your Windows user only, into
   `C:\Users\<you>\.local\bin\claude.exe`. Wait until the prompt (`PS C:\Users\<you>>`)
   comes back.
3. **Close the PowerShell window and open a new one** (step 1 again). A window that was
   already open does not see newly installed programs.
4. **Check the install.** In the new window, run these two lines one at a time:

   ```powershell
   claude --version
   where.exe claude
   ```

   You should see a version number such as `2.1.281 (Claude Code)`, and a path ending in
   `\.local\bin\claude.exe`.
   - If you see `'claude' is not recognized` (or `The term 'claude' is not recognized`),
     sign out of Windows and back in, then try again.
   - If `where.exe` lists more than one line, the **first** one is used. If the first
     line is not the `.local\bin\claude.exe` path (an older Claude desktop app can put
     its own `Claude.exe` first), see [Troubleshooting](#troubleshooting-the-sign-in).
5. **Sign in.** Run:

   ```powershell
   claude auth login
   ```

   Your web browser opens a Claude sign-in page. Sign in with your Claude account and
   approve the request, then return to PowerShell; it reports that you are signed in.
   For an Anthropic Console (pay-per-use) account, run `claude auth login --console`
   instead. You can close PowerShell afterwards.
6. **Restart BFS2.** BFS2 only looks for `claude` when it starts, so a BFS2 that was
   already open will not find it. Close the BFS2 window **and** the minimized BFS2
   console window in the taskbar, then start BFS2 again from **Start > BFS2**.
7. **Open a project and check.** In BFS2, choose a project folder in the sidebar
   (*Change project*); until you do, Home shows "Choose a project folder in the sidebar"
   instead of the assistant. On **Home**, find the panel *Ask Claude to set up your
   analysis*. The line under its title should read "Uses your local Claude Code, signed
   in with ...". Press **Check sign-in**: it sends one small request and confirms that it
   was accepted.

### On macOS or Linux

Open **Terminal** and run:

```bash
curl -fsSL https://claude.ai/install.sh | bash
claude --version
claude auth login
```

For an Anthropic Console (pay-per-use) account, run `claude auth login --console` instead
of `claude auth login`. Open a new Terminal window if `claude` is not found right after
installing. Then restart
BFS2 and do step 7 above. Homebrew (`brew install --cask claude-code`) also works. The
[Claude Code setup page](https://code.claude.com/docs/en/setup) lists every install option.

### Troubleshooting the sign-in

| What the panel says | What to do |
|---|---|
| `'claude' was not found` | Claude Code is not installed, or BFS2 was started before it was. Do steps 2-4, then restart BFS2 (step 6). Reloading the browser page is not enough. |
| `Claude Code is installed but not signed in` | Run `claude auth login` in PowerShell or Terminal (step 5), then press **Check sign-in**. |
| `Anthropic rejected Claude Code's sign-in` | The sign-in expired, or the account cannot use Claude Code: a Claude account needs a paid plan, and an Anthropic Console account needs the `Claude Code` or `Developer` role. Run `claude auth login` (or `claude auth login --console`) again, and check the account's plan or role. |
| **Send** and **Check sign-in** are greyed out | Same as `'claude' was not found`. |

If `where.exe claude` shows an older Claude desktop app's `Claude.exe` above the
`.local\bin\claude.exe` line, `claude` starts the desktop app instead of Claude Code.
Either update the Claude desktop app, or tell BFS2 exactly which program to run: set the
environment variable `BFS_ASSISTANT_COMMAND` to the full path from `where.exe`, for
example `C:\Users\<you>\.local\bin\claude.exe` (see [Settings](#settings)), and
restart BFS2.

### Other ways to sign in

- **A long-lived token**, for a shared or unattended workstation: run
  `claude setup-token`, then set the token it prints as the environment variable
  `CLAUDE_CODE_OAUTH_TOKEN` for the user account that runs BFS2. This needs a Claude Pro,
  Max, Team or Enterprise plan; with an Anthropic Console account, use
  `claude auth login --console` or an API key instead.
- **An API key**: set `ANTHROPIC_API_KEY` in the environment BFS2 starts from. Requests
  are then billed to that key, and Claude Code runs with `--bare`.

BFS2 does not store any key and makes no model call itself: each message you send starts
your local `claude` in print mode (`claude -p`). If you set `ANTHROPIC_API_KEY`, it is
present in BFS2's environment, which the `claude` process inherits.

Where the controls are:

| Where | What is there |
|---|---|
| **Home**, panel *Ask Claude to set up your analysis* | **Open Claude window**, example prompts (*Set up my data*, *Check contrast*, *Segment nuclei*, *Tune tracking*, *Run everything*), the latest exchange, a message box, **Model**, **Effort**, **Send**, **Check sign-in** (or **Stop** while Claude replies), **New chat**, the *Apply Claude's settings as it goes* toggle, changes waiting for approval, and *Claude's jobs* with **Stop Processing** |
| **Claude window** (`?view=claude`, opened from Home) | The whole conversation, the message box and the same controls (without the example prompts), changes waiting for approval, *Claude's jobs*, plus *Settings Claude changed* (every change, with Undo), *Recipes*, *Notes Claude keeps* and *Report a problem* |
| **Sidebar**, after the first message | The *Follow Claude to each page* toggle and **Go to <page>** when following is off; on pages other than Home also Claude's status (working, answered or failed, and how many changes wait on Home) and **Open Claude window** |
| **Top of each stage page** | A banner listing the settings Claude changed on that page, with **Undo** |

To switch the assistant off, set `BFS_ASSISTANT_MODE=off`.

## How it works

1. On **Home**, pick a **Model** (`opus`, `sonnet`, `haiku` or `fable`) and an **Effort**
   (`low` to `max`), or leave either on *CLI default* to use Claude Code's own setting;
   the choice is remembered per project. Press **Open Claude window**: it opens the
   conversation in a new browser tab or window, which you put beside the BFS2 one. Home
   also keeps a compact chat (the latest exchange and a message box) for a single screen.
2. Claude works through BFS2's tools only. It cannot run shell commands, read other files
   or browse the web. Its steps appear under the reply while it works. **Stop** ends the
   reply; background jobs Claude started keep running.
3. **Claude changes settings as it goes.** It opens the page that owns them, so the BFS2
   tab follows it and you see each widget change. A banner at the top of that page lists
   every setting Claude changed there: the value before, the value now, why, and the
   evidence it came from (for example `bfs_inspect_data: voxel_size_z_um`). Tick settings
   and press **Undo N selected** to restore them (a setting you edited again since is left
   alone), or **Keep, hide these**. Each write keeps a backup of the parameters CSV.
4. **Typing while Claude works?** Switch off *Follow Claude to each page* in the sidebar. The
   tab then stays where you are and offers **Go to <page>** when Claude opens one: opening
   another page drops an entry you have not committed yet (Enter or leaving the field). Claude's
   settings are still saved and listed on their pages; a setting Claude changes while you are
   editing that same field takes Claude's value (Undo restores it).
5. Prefer to approve each change first? Switch off *Apply Claude's settings as it goes*;
   changes then wait on Home (and in the Claude window) for **Apply N selected** or
   **Reject selected**.
6. Follow-up messages continue the same conversation. **New chat** starts over.

## What Claude can run

| Tool | What it does |
|---|---|
| Project status | Input, channels and calibration, which stages have outputs on disk, which stages the Pipeline page runs, pending changes and background jobs (`bfs_status`) |
| Inspect data | Reads an image's metadata: dimensions, voxel sizes, channel names, timepoints, scenes, time interval and objective; a folder is listed and its first supported file read (`bfs_inspect_data`) |
| File lists | Writes a file-list CSV under `paths_csv/` from paths, `s3://`/`https://` URLs or a folder (`bfs_make_file_list`) |
| Settings | Looks up parameters (name, stage, owning page, value, default, description) and changes them, each with a reason and evidence; invalid names, values or choices are refused (`bfs_list_params`, `bfs_propose_params`) |
| Pages and buttons | Opens a page in your BFS2 tab, and presses a Load Data button: **Load Preview**, the crop calculation for one or all scenes, or the crop for this file or all files of a file list. Claude cannot see the result and asks you what it shows (`bfs_focus_page`, `bfs_press_button`) |
| Check setup | Required values that are empty, metadata mismatches, empty outputs (`bfs_check_setup`, as `bfs tune analyze`) |
| Preprocessing contrast | Preprocesses a subset (optionally sweeping settings such as `selfcal_black_k` or `selfcal_headroom`) and reports, per step and channel, the share of pixels saturated or at 0, P1/P50/P99.9 and the range used, plus the batch-norm Constant Rescaling recast the denoise statistics imply (`bfs_optimize_preprocessing`) |
| Tuning sweep | Grid over segmentation parameters: the subset is preprocessed once, then each combination is segmented and ranked by object counts (`bfs_tune_grid`) |
| Tracking auto-tune | Estimates tracking parameters from segmentation masks, with confidence and rationale (`bfs_auto_tune_tracking`) |
| Pipeline run | `bfs batch` with the saved parameters. A *trial* (a few files, timepoints or one scene) writes to a new `assistant_trials/<name>/` and leaves the project's outputs alone; it adds the stages the requested ones need, since the subset is cut at preprocessing. A full run writes to the project (`bfs_run_pipeline`) |
| Jobs and outputs | Status and log tail of a job, stopping one, and a summary of what a run produced: images, masks with object counts, tracks and feature tables, with the same red flags as Check setup (`bfs_job_status`, `bfs_stop_job`, `bfs_summarize_outputs`) |
| Recipes | Find, read, apply and save recipes, and record known-bad settings (`bfs_find_recipe`, `bfs_get_recipe`, `bfs_apply_recipe`, `bfs_propose_recipe`, `bfs_mark_known_bad`; see below) |
| Notes | Saves or deletes a short note that every later message carries (`bfs_remember`, `bfs_forget`; see below) |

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
- `assistant_notes.jsonl`: notes that apply to all projects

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

## Notes Claude keeps

Claude saves a short note when you correct it or explain how you work, so you do not
re-explain it in a new session; every message carries the notes, newest first. A note
applies to this project (`.bfs_assistant/notes.jsonl`) or to all projects
(`assistant_notes.jsonl` in the memory store). In the Claude window, open *Notes Claude
keeps* to read them, **Add note** (choose *Applies to*), or pick notes and press
**Delete selected**.

## Report a problem

In the Claude window, open *Report a problem*, describe what went wrong and press
**Create report**. BFS2 writes one zip under `.bfs_assistant/reports/` with your
description, the conversation, every setting Claude changed, its notes, the parameters
file, recent app logs and Claude Code's transcripts, and offers it as **Download report**.
Nothing is sent anywhere.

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
- `.bfs_assistant/notes.jsonl`: this project's notes
- `.bfs_assistant/reports/problem_*.zip`: problem reports
- `.bfs_assistant/cli/`: the working folder Claude Code runs in
- `paths_csv/<name>.csv`: file lists Claude built for multi-file projects
- `assistant_trials/<name>/`: outputs of trial runs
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
recipe list and the notes are added to each message by `build_prompt`. One message may
take up to 60 turns and one hour; a reply that runs longer fails with a timeout message.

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

**Older free-threaded (3.14t) installs.** The assistant's tool server imports `pywin32`.
Installers before this release put a `pywin32` on Windows 3.14t that cannot load there, so
on such an install the panel says "The Claude assistant needs pywin32, which failed to
load" and **Send** stays greyed out. The current installer ships a genuine free-threaded
`pywin32`, so reinstalling BFS2 with it fixes this; Python 3.13 and 3.14 installs were
never affected. If the installer log warns that `pywin32` does not load, reinstall with
Python 3.13 or 3.14.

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
| `The Claude assistant needs pywin32, which failed to load` | An older installer put a `pywin32` on a Windows free-threaded (3.14t) install that cannot load there. Reinstall BFS2 with the current installer, or with Python 3.13 or 3.14 (see [On Windows](#on-windows)). |
| **Send** and **Check sign-in** are greyed out | Same as `'claude' was not found`, or the `pywin32` message above. |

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
   the choice is remembered per project. Each reply names the model that answered, for
   example *Sonnet 5.5 (sonnet)*, and once a model has answered the **Model** picker
   shows which version its alias ran last (*Model (last run: Sonnet 5.5)*). Press
   **Open Claude window**: it opens the
   conversation in a new browser tab or window, which you put beside the BFS2 one. Home
   also keeps a compact chat (the latest exchange and a message box) for a single screen.
2. Claude works through BFS2's tools only. It cannot run shell commands, read other files
   or browse the web. Its steps appear under the reply while it works. **Stop** ends the
   reply; background jobs Claude started keep running.
3. **Claude changes settings as it goes.** It opens the page that owns them, and the tab of
   that page that draws them, before each change, one tab at a time, so the BFS2 tab follows
   it and you see each widget change. A banner at the top of that page lists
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
| Page widgets | Sets the widgets that hold what a page shows rather than a saved setting, as you would: which file-list row Load Data inspects, the preview's scene, timepoint and channels, channel, crop and TIFF layout pickers. It can press a button of that page with them in place, for example to preview each file-list row in turn. A value the widget does not offer is refused and your previous value is restored. Settings a widget change makes the page save are listed on their page with Undo, or wait for your approval on Home when auto-apply is off (`bfs_list_widgets`, `bfs_set_widgets`) |
| Pages and buttons | Opens a page (and the tab the button is on) in your BFS2 tab and presses a button there, so you watch it run: the Load Data previews and crop calculations, **Run Pipeline** and **Stop Pipeline**, each stage's Run and Stop, and the preview, analyze and tune actions (`bfs_focus_page`, `bfs_press_button`). A Run button that starts stages first passes the same start-of-stage checks as a pipeline run: Claude is refused, with the fixes, when a stage would fail at start or no project folder is chosen. A Run that would replace a stage's existing outputs is not pressed until you agree. Publishing buttons stay yours while they would copy to the network or replace published stores. Claude follows a run with the job status and asks you what a preview shows. It presses the rest of each page's buttons too: Scan Project, the Load Data file-table and scene-selection buttons, the TIFF folder buttons, the Constant Rescaling **Apply** buttons, the pipeline presets and **Save** buttons, the auto-tune and refinement **Apply**, and the Visualize export and figure buttons. Settings a button saves itself are listed on their page with Undo, or wait for your approval on Home when auto-apply is off. Deleting a class, **Reset Progress**, **Copy to Network**, the params-CSV **Load** and buttons that open a desktop window (napari, the sheet reviewer) stay yours |
| Check setup | Runs every check the chosen stages make when they start, without running them (required values, channel indices, Z calibration, label-free models, the folders each stage reads), applies the fixes BFS2 can derive with Undo, and lists what is left as a choice, plus metadata mismatches and empty outputs (`bfs_check_setup`). For lattice light-sheet data it also applies the lattice tracking profile once, as the Track page does: only settings still at their defaults change, and Claude says which of yours it kept. Turning on the bead filter stays your call; Claude asks whether the dataset has fiducial beads |
| Preprocessing contrast | Preprocesses a subset (optionally sweeping settings such as `selfcal_black_k` or `selfcal_headroom`) and reports, per step and channel, the share of pixels saturated or at 0, P1/P50/P99.9 and the range used, plus the batch-norm Constant Rescaling recast the denoise statistics imply (`bfs_optimize_preprocessing`) |
| Tuning sweep | Grid over segmentation parameters: the subset is preprocessed once, then each combination is segmented and ranked by object counts. Without a GPU, a sweep runs only its first 2 combinations, at most once per message, and reports the measured time per combination and the estimate for the rest; Claude asks you before running more (`bfs_tune_grid`) |
| Tracking auto-tune | Estimates tracking parameters from segmentation masks, with confidence and rationale (`bfs_auto_tune_tracking`) |
| Pipeline run | `bfs batch` with the saved parameters, into the project folder, in the layout a run from the app writes. A subset (a few files, timepoints or one scene) is written there too; without one the run uses the input as Load Data saved it. A stage the requested ones need is added when the project has no outputs for it yet. Claude is told what the project already holds and what the run will skip or overwrite; a run that would replace existing outputs does not start until Claude passes `force=True`, which it does only once you agree. A subset cuts only preprocessing, so in a project that is already preprocessed, segmentation and later stages still read every preprocessed image. The sidebar shows the stage it is on, and the app marks each stage done as it finishes, as a page run does. Only a side-by-side comparison you ask for goes to a separate `assistant_trials/<name>/`, shown as a finished trial with its folder; it marks nothing in the project. The run first passes the same checks as Check setup. Only in the **Run in the background** mode (`bfs_run_pipeline`) |
| Project folder | When BFS2 was started without a project folder (and its default `project` folder holds no outputs yet), Claude sets one: the folder you name, otherwise a new folder next to your data, named after it (`D:/data/exp1.nd2` -> `D:/data/exp1_BFS`). Your BFS2 tab switches to it, and the settings, the conversation and the notes move with it. If the folder already has a parameters file, Claude asks you first whether to keep that folder's settings or merge in the ones it prepared, listing the ones that differ. A folder holding other files is used only once you agree. Once a project is set, only you change it, in the sidebar (`bfs_set_project`) |
| Jobs and outputs | Status and log tail of a job, stopping one, and a summary of what a run produced: images, masks with object counts, tracks (per tracking run: tracks, frames, tracks present in every frame, daughters and dividing tracks), each plugin's result and summary with its tables' row counts and the split of short text columns such as `predicted_class`, and feature tables, with the same red flags as Check setup (`bfs_job_status`, `bfs_stop_job`, `bfs_summarize_outputs`) |
| Read a table | Reads one CSV, TSV or Parquet table in the project folder, such as a plugin's table or `tracking_statistics.csv`: total rows, columns, the first rows and the value counts of short text columns. A path outside the project folder is refused (`bfs_read_table`) |
| Recipes | Find, read, apply and save recipes, and record known-bad settings (`bfs_find_recipe`, `bfs_get_recipe`, `bfs_apply_recipe`, `bfs_propose_recipe`, `bfs_mark_known_bad`; see below) |
| Notes | Saves or deletes a short note that every later message carries (`bfs_remember`, `bfs_forget`; see below) |

**Runs** (next to Model and Effort) decides how Claude runs things. **Drive the app** (the
default): Claude runs stages and the pipeline by pressing their buttons on the pages, so you
watch each run where you would start it yourself; its own pipeline runs and tracking
auto-tune are refused. **Run in the background**: Claude may also start `bfs batch` runs of its
own. They write into the project folder, like a page run, and the app marks each stage done
as it finishes; only a separate trial you ask for goes to `assistant_trials/`. Sweeps
(Preprocessing contrast, Tuning sweep) work in both modes and write to `tuning/`.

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
  segmentation, features, classification, tracking, and which plugins run with their own
  settings. The input, channel roles,
  calibration, crop box and pipeline toggles are always set from the data in hand.
  Applying a recipe goes through the same banners and Undo as any change Claude makes.
  With auto-apply on it goes one page and tab at a time in pipeline order, so you watch
  each group of settings change; otherwise the changes wait on Home for your approval.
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
to a network share to share recipes between workstations and users, or to a private git
clone for a history of them (see
[Moving memory between your workstations](#moving-memory-between-your-workstations)):

- `config.json`: match tolerances and QC thresholds. The only threshold by default is
  at least one object per mask, as a placeholder: set yours.
- `index.md`: one line per recipe
- `recipes/<id>.json` and `.csv`: fingerprint, environment, status, notes, and the parameters
- `runs/<date>/<run_id>.json` and `.csv`: each run and its parameters, with `.files.csv`,
  the file list it read
- `known_bad.jsonl`
- `assistant_notes.jsonl`: notes that apply to all projects (see [Notes Claude keeps](#notes-claude-keeps))

Files are replaced atomically, notes and known-bad entries are only appended, and run counts are
derived from the run logs, so two workstations logging runs at once cannot overwrite each other's
counts. To move the store instead of sharing it, see
[Moving memory between your workstations](#moving-memory-between-your-workstations).

### Recipes shipped with BFS2

The [training guides](workflows/training/index.md) come with **shipped recipes** in
`bfs2/recipe_library/<id>/`, one per guide, each bound to the guide's example dataset:

- `params.csv`: the processing settings;
- `example_params.csv`: the example dataset's own settings (channels, calibration, crops);
- `file_list.csv`: its inputs, as `s3://` or `https://` URLs;
- `recipe.json`: status, revision, the dataset, the guide, the evidence its author
  recorded (validation counts, the QC of the run it came from, the environment), and its
  **guidance**: what the author learned running the example, reviewed before it shipped.

A shipped recipe is found, applied and counted like your own, and is read-only: you
cannot validate or retire it. A *draft* holds a guide's starter settings and has not been
run to a validated result yet; treat it like a candidate. A draft has no data fingerprint,
so `bfs_find_recipe` never lists it; the recipe list sent with each message names it
instead.

The guidance reaches Claude wherever the recipe does. Once your parameters came from a
shipped recipe (`recipe_id`), every message carries a `Guidance for <recipe>` block after
your notes, capped at about 3,000 characters apart from the notes' own limit;
`bfs_find_recipe` and `bfs_get_recipe` return it too. Claude follows it like your notes and
tells you where your data differs from what it assumes. Guidance comes only from the shipped
library, never from anyone's personal notes: a recipe of your own carries none, even one
edited to hold some. To run a guide's example:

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
`bfs recipes export <your recipe> --as-id <guide> --notes-from <project>`. Export refuses a
recipe whose file list or settings name a path on the author's machine. `--notes-from` adds
that project's notes to the guidance (the notes for all projects never ship) and keeps the
previous revision's entries, so hand edits survive a re-export. An entry over 500
characters or naming a local path stops the export. The author reviews the guidance in the
`recipe.json` diff and removes personal preferences before committing it.

`bfs assistant_mcp --project <folder>` serves the Claude window's tools over stdio, so a
Claude Code session can use them too:
`claude mcp add bfs -- bfs assistant_mcp --project /path/to/project`.

## Notes Claude keeps

Claude Code does not remember earlier conversations by itself. BFS2 keeps short **notes**
instead and puts them in every message, so you do not explain the same thing twice.

**What is remembered.** A note is one or two sentences: a fact about your data ("nuclei are
always channel 1"), a preference ("preview two scenes before cropping") or a lesson from a
mistake. A note applies to **this project** or to **all projects**.

**How notes are saved.** Claude saves a note with `bfs_remember` when you correct it, answer a
question it asked, or tell it how you work. BFS2 does not leave that to chance:

- when your message answers a question Claude's previous reply asked, or opens by correcting it
  ("No, ...", "Actually ...", "I meant ..."), BFS2 adds an instruction to that message telling
  Claude to save the resolved fact before it replies (unless a note already says it);
- every reply has thumbs up and down. After a thumbs-down, your next message tells Claude that
  its reply was unhelpful (quoting it, so this works in a new chat too) and asks it to fix it
  and record the lesson. Say what was wrong in that message.

**What you see.** Each reply lists what it saved or removed, for example *Saved to memory (all
projects): Nuclei are always channel 1.*, with **Forget** to delete that note at once. In the
Claude window, *Notes Claude keeps* lists every note: read them, **Add note** (choose *Applies
to*), or pick notes and press **Delete selected**.

**How notes are used.** Every message carries the notes, up to about 6,000 characters. When
there are more, the notes you wrote come first, then Claude's, newest first; the rest are left
out (the message says how many), so delete notes that no longer apply.

**Where they are kept.**

| Notes for | File | Moves with |
|---|---|---|
| This project | `<project>/.bfs_assistant/notes.jsonl` | the project folder: copy or open the folder on another workstation |
| All projects | `assistant_notes.jsonl` in the memory store (`BFS_MEMORY_DIR`, default `~/.bfs/memory`) | an export, a shared `BFS_MEMORY_DIR`, or a private git clone (below) |

The memory store also holds your recipes, their run logs and known-bad settings, so moving it
moves everything Claude learned that is not tied to one project. Claude Code's own memory and
`CLAUDE.md` files are switched off for the assistant: BFS2's notes are the only memory it
carries between sessions, so nothing is left behind in a per-machine folder.

### Moving memory between your workstations

The memory store is yours: your notes, your recipes and the run logs behind them. It is how
what Claude learned follows *you* to another workstation, and a backup of it. It is not how a
workflow reaches other people: for that, export a validated recipe into BFS2's library (see
[Recipes shipped with BFS2](#recipes-shipped-with-bfs2)). `bfs memory where` prints where the
store is and what it holds. There are three ways to move it:

- **Export and merge.** In the Claude window, open *Notes Claude keeps*, press **Export memory**
  and **Download memory export** (one `.zip`). On the new workstation, choose the file under
  *Merge a memory export* and press **Merge into this workstation's memory**. From a terminal:
  `bfs memory export my_bfs_memory.zip`, then `bfs memory merge my_bfs_memory.zip` (see the
  [CLI guide](cli.md#assistant-memory-moving-it-to-another-workstation)). A merge never
  overwrites: a note with the same text, or one you deleted here, is skipped; a run log or
  `config.json` that differs is kept as it is here and named; a recipe is replaced only by a
  newer state of the same recipe (for example *candidate* to *validated*), and a different
  recipe with the same id is added beside it once as `<id>_2` (merging the same export again
  finds that copy instead of adding another). The message after a merge counts each.
- **Share one memory automatically.** Set `BFS_MEMORY_DIR` to the same synced folder (OneDrive)
  or network share on every workstation. Notes files are only ever appended to (a deletion is
  a marker line, not a rewrite), so two workstations writing at once keep each other's notes,
  and a line cut short by a crash or a sync conflict is skipped without hiding the next one.
  If OneDrive does report a conflict, it keeps a second copy of the file named after the
  workstation: copy that file's lines onto the end of `assistant_notes.jsonl` (a note whose
  text is already there is listed once) and delete the copy.
- **A private git repository**, for history as well as a backup. Clone it on each workstation
  and set `BFS_MEMORY_DIR` to the clone. BFS2 never commits, pulls or pushes: pull before you
  start BFS2, and commit and push when you are done. Add two files to the repository once:

  ```text
  # .gitattributes
  *.jsonl merge=union

  # .gitignore
  index.md
  ```

  The notes and known-bad files are only ever appended to, so a union merge keeps the lines
  both workstations added, and a deletion marker applies wherever the merge puts it.
  `index.md` is regenerated on every recipe change and nothing reads it, so tracking it would
  conflict on every merge. Run logs are named after the workstation that wrote them and never
  collide. A recipe changed on both workstations (validated on one, retired on the other) is a
  real conflict: keep the version you mean. Keep the repository **private**: notes and run
  logs name your datasets, folders and file lists (they never hold image data). Do not put the
  clone in a synced folder too: OneDrive's conflict copies are files git knows nothing about.
- **This project's notes** are in the project folder and need nothing extra. A project's
  conversation does not move: Claude Code keeps it on the workstation that ran it, so the first
  message on another workstation starts a new conversation, with every note.

To set `BFS_MEMORY_DIR`, close BFS2, set the variable, and start BFS2 again from the Start
menu or a **new** terminal. A terminal that was already open keeps the old value, and so do
BFS2 and any `bfs memory` command started from it:

```powershell
setx BFS_MEMORY_DIR "C:\Users\<you>\OneDrive\bfs-memory"   # Windows, for your account
```

```bash
echo 'export BFS_MEMORY_DIR=~/bfs-memory' >> ~/.bashrc   # Linux
```

A new `BFS_MEMORY_DIR` starts empty. To carry over the memory you already have, run
`bfs memory export` before you change it and `bfs memory merge` after, in a new terminal
(`bfs memory where` shows which store it will use).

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
| `BFS_ASSISTANT_TIMEOUT_MINUTES` | How long one request to Claude may take, in minutes (default 360). Claude can wait on a run it started inside a request, and lattice-scale runs take hours; `0` or `off` removes the limit. A run Claude started keeps going when a request ends |
| `BFS_MEMORY_DIR` | Where notes for all projects, recipes and run logs are kept (default `~/.bfs/memory`); point it at a synced folder, a share or a private git clone to move them between workstations ([how](#moving-memory-between-your-workstations)) |
| `ANTHROPIC_API_KEY` | Bill an API key instead of the signed-in account (runs Claude Code with `--bare`) |

## For developers

The assistant runs `claude -p` from `<project>/.bfs_assistant/cli/` with hooks switched off
and only the `mcp__bfs__*` tools allowed. Its environment sets `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1`
and `CLAUDE_CODE_DISABLE_CLAUDE_MDS=1` (`CHILD_ENV_OVERRIDES`), so neither Claude Code's
per-machine auto-memory nor any `CLAUDE.md` (the user's own, or a repository's above the
project) reaches it; without them, a live run's child described a file-based memory under
`~/.claude/projects/` and followed the user's global `CLAUDE.md`. Hooks are off. It runs with
`--disable-slash-commands`, so the user's own Claude Code skills (`~/.claude/skills`, plugins) are
not listed to it either; only the `bfs_*` tools are allowed. Its working procedure is
`SYSTEM_PROMPT` in `bfs2/ui/assistant/router.py`, and the
recipe list, the notes and any learning instruction (`notes.learning_nudge`) are added to each
message by `build_prompt`; the notes a reply saved or removed are recorded on it by comparing the
notes before and after the run. One message may
take up to 60 turns and six hours (`BFS_ASSISTANT_TIMEOUT_MINUTES` changes the limit, and `0` or `off`
removes it); a reply that runs longer fails with a timeout message.

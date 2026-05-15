## Synced from personal-fork PR

- **Source PR:** https://github.com/AllenCell/biofile-segmentation/pull/253
- **Original author:** @derekthirstrup
- **Merged at:** 2026-05-14T20:48:23Z
- **Merge commit:** `feb032d8c5af22a6523e79b93b584b329ae0ce1d`

---

## Original PR description

## Summary

- **PyTorch 2.12.0** with **CUDA 13.2** is now the default GPU install path. Targets Blackwell-optimized Cellpose 4 segmentation perf.
- New `gpu-cu130` extra for users on NVIDIA driver R570+ who can't yet upgrade to R580 (removed `gpu-cuda12` — CUDA 12.x no longer supported).
- `bfs2_installer.py` runs `nvidia-smi --query-gpu=driver_version` at install time and substitutes the cu130 fallback automatically when driver < R580.
- Python **3.14t** (free-threaded) added to the installer's supported list with a warning that `cupy-cuda13x` lacks a `cp314t` wheel ([cupy/cupy#8998](https://github.com/cupy/cupy/issues/8998)) — pip will attempt a source build of cupy on that path.

## Driver / CUDA matrix

| NVIDIA Driver | CUDA wheel | torch install path | Notes |
|---|---|---|---|
| ≥ R580 | cu132 | `--index-url https://download.pytorch.org/whl/cu132` | Default; full Blackwell perf |
| ≥ R570, < R580 | cu130 | `--index-url https://download.pytorch.org/whl/cu130` | Fallback; auto-selected by installer |
| < R570 | — | upgrade driver | CUDA 12.x dropped |

## PyPI wheel verification

| Package | cp312 | cp313 | cp313t | cp314 | cp314t |
|---|---|---|---|---|---|
| torch 2.12.0+cu132 | ✅ | ✅ | ✅ | ✅ | ✅ |
| torchvision 0.27.0+cu132 | ✅ | ✅ | ✅ | ✅ | ✅ |
| cupy-cuda13x 14.0.1 | ✅ | ✅ | ❌ | ✅ | ❌ |

cupy on 3.14t falls back to source build (CUDA Toolkit + C++ compiler required; ~30–60 min first build). A future PR can add a GitHub Action to pre-build wheels and host them as release artifacts.

## Files changed

- `pyproject.toml` — `gpu` (cu132 default), new `gpu-cu130`, removed `gpu-cuda12`
- `install/requirements/requirements.txt` — lockfile updated to cu132 + torch 2.12.0
- `install/requirements/requirements-cp3.txt` — CP3 now matches main env (cu132 default, cu130 fallback at install time)
- `install/requirements/requirements-gpu.txt`, `install/environments/*.yml` — regenerated via `scripts/sync_deps.py`
- `install/bfs2_installer.py` — driver detection + 3.14t support
- `install/install.sh`, `install/install.ps1` — CP3 install path now driver-detects too
- `scripts/sync_deps.py` — `pytorch-cuda=13.2` default
- `README.md`, `docs/installation.md`, `docs/environment-setup.md`, `docs/troubleshooting.md` — driver/CUDA matrix + 3.14t notes

## Test plan

- [ ] `python3 scripts/sync_deps.py --check` clean (verified locally ✓)
- [ ] CI Tests Linux + Tests Windows pass (test.yml path filter matches `pyproject.toml` and `install/requirements/**`)
- [ ] Build Installer workflow succeeds (exercises checkout + setup-python with the new pyproject)
- [ ] After merge, run a clean install on a Blackwell box to confirm cu132 path works end-to-end
- [ ] After merge, run a clean install on an R570 box to confirm cu130 fallback triggers

## Must merge before PR #227

PR #227 cuts the 2.11.0 release. These Blackwell perf changes need to ship with that release per the user's directive.

## Known follow-ups (NOT in this PR)

- `cuml-cu12` in `requirements-gpu.txt` — RAPIDS for CUDA 12; needs cu13 alternative when published. Currently kept for backwards compat.
- GitHub Action to pre-build cupy-cp314t wheels and publish as release artifacts — would let 3.14t users skip the source build.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

<!-- This is an auto-generated comment: release notes by coderabbit.ai -->
## Summary by CodeRabbit

* **New Features**
  * Added Python 3.14 free-threading interpreter option (Windows maps 3.14/3.14t to 3.13); installer now detects NVIDIA driver to choose CUDA 13.2 (cu132) vs CUDA 13.0 (cu130) PyTorch wheels.

* **Chores**
  * Default GPU target set to CUDA 13.2; CUDA 12.x not supported in this release.
  * Pinned torch/torchvision to 2.12.0/0.27.0 and aligned environment/install artifacts.
  * Updated GPU docs and troubleshooting with driver-version guidance and CuPy build notes.

<!-- review_stack_entry_start -->

[![Review Change Stack](https://storage.googleapis.com/coderabbit_public_assets/review-stack-in-coderabbit-ui.svg)](https://app.coderabbit.ai/change-stack/derekthirstrup/BFS/pull/253)

<!-- review_stack_entry_end -->
<!-- end of auto-generated comment: release notes by coderabbit.ai -->

---

## Reviews on personal PR

### COMMENTED — @coderabbitai[bot] (2026-05-14T20:18:37Z)

**Actionable comments posted: 5**

<details>
<summary>🧹 Nitpick comments (1)</summary><blockquote>

<details>
<summary>install/install.ps1 (1)</summary><blockquote>

`914-927`: _💤 Low value_

**Add comment or logging to empty catch block to clarify intent.**

The empty catch block (line 926) is flagged by PSScriptAnalyzer. While the silent fallback is intentional for best-effort driver detection, adding a comment or verbose logging would clarify the intent and suppress the analyzer warning.



<details>
<summary>Proposed fix</summary>

```diff
                         }
                     }
-                } catch { }
+                } catch {
+                    # Best-effort driver detection; continue with default cu132 index
+                }
```
</details>

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@install/install.ps1` around lines 914 - 927, The empty catch block after
attempting to run nvidia-smi should be made explicit: update the catch in the
try { ... } catch { } surrounding the $nvSmi / (& nvidia-smi ...) probe to
either add a clear comment explaining that failures are intentionally ignored
for best-effort driver detection or emit a low-verbosity log (e.g.,
Write-Verbose or Write-Host with a -ForegroundColor hint) containing the
exception message; ensure you reference the existing symbols ($nvSmi,
$driverLine, $driverVer, $driverMajor, $TorchIndex) and keep the behavior
unchanged (still falling back silently to cu130) while satisfying
PSScriptAnalyzer by documenting/recording the intent in the catch block.
```

</details>

</blockquote></details>

</blockquote></details>

<details>
<summary>🤖 Prompt for all review comments with AI agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

Inline comments:
In `@docs/environment-setup.md`:
- Around line 464-474: Fix the contradictory driver-based install guidance:
update the doc text around the nvidia-smi check and the pip install command so
the pip3 install uses the wheel matching the detected driver major version (use
cu132 for R580+ and cu130 for R570–R579, and instruct users with older drivers
to upgrade first); specifically edit the block containing the nvidia-smi command
and the pip3 install line (the pip3 install example currently forcing
--index-url .../whl/cu132) to present conditional instructions or two explicit
pip commands (one for cu132 and one for cu130) and a clear fallback/upgrading
note for older drivers.

In `@docs/troubleshooting.md`:
- Around line 278-284: The docs currently hardcode the PyTorch wheel URL to
cu132 in the pip command string "pip3 install torch==2.12.0 torchvision==0.27.0
--index-url https://download.pytorch.org/whl/cu132"; update that line to present
both matching alternatives (cu132 and cu130) inline so users can choose the
correct wheel for their driver (e.g., add the cu130 index URL option or show two
commands separated/alternatively), keeping the same package versions and making
clear which CUDA tag to use based on the earlier "nvidia-smi
--query-gpu=driver_version --format=csv,noheader" check.

In `@install/requirements/requirements.txt`:
- Around line 8-12: The comment's fallback guidance lists incompatible version
ranges (e.g., "torch>=2.11,<2.12 / torchvision>=0.26,<0.27") that conflict with
the cu130 example in requirements-cp3.txt (which uses "torch==2.12.0" and
"torchvision==0.27.0"); update the comment to consistently recommend the same
torch/torchvision versions for cu130 across both files (either change the
comment to point to torch==2.12.0 and torchvision==0.27.0 or adjust
requirements-cp3.txt to match the ranges), and mention the correct
--extra-index-url hint (cu130) alongside the exact package specifiers so readers
get consistent fallback guidance.

In `@README.md`:
- Line 199: Update the "Driver detection" sentence to narrow the driver range:
change the clause that currently says "cu130 < R580" to explicitly state
"R570–R579 (cu130)" so it matches the previous line's R570–R579 range; edit the
text under the "Driver detection" bullet (the sentence that runs `nvidia-smi
--query-gpu=driver_version` and selects `cu132`/`cu130`) to reflect `cu130`
applies only to R570–R579 rather than all `< R580`.

In `@scripts/sync_deps.py`:
- Around line 219-223: Update the generator templates that still emit the string
"CUDA 12.x or 13.x drivers installed" so they no longer reference CUDA 12.x;
replace that text with the correct guidance mentioning only CUDA 13.x (or the
explicit driver requirement, e.g. "CUDA 13.x driver (R580+)") in both template
occurrences inside scripts/sync_deps.py where that exact string appears, and
then regenerate the outputs so install/requirements/requirements-gpu.txt and
install/environments/environment-bfs2-gpu.yml no longer contain "CUDA 12.x".

---

Nitpick comments:
In `@install/install.ps1`:
- Around line 914-927: The empty catch block after attempting to run nvidia-smi
should be made explicit: update the catch in the try { ... } catch { }
surrounding the $nvSmi / (& nvidia-smi ...) probe to either add a clear comment
explaining that failures are intentionally ignored for best-effort driver
detection or emit a low-verbosity log (e.g., Write-Verbose or Write-Host with a
-ForegroundColor hint) containing the exception message; ensure you reference
the existing symbols ($nvSmi, $driverLine, $driverVer, $driverMajor,
$TorchIndex) and keep the behavior unchanged (still falling back silently to
cu130) while satisfying PSScriptAnalyzer by documenting/recording the intent in
the catch block.
```

</details>

<details>
<summary>🪄 Autofix (Beta)</summary>

Fix all unresolved CodeRabbit comments on this PR:

- [ ] <!-- {"checkboxId": "4b0d0e0a-96d7-4f10-b296-3a18ea78f0b9"} --> Push a commit to this branch (recommended)
- [ ] <!-- {"checkboxId": "ff5b1114-7d8c-49e6-8ac1-43f82af23a33"} --> Create a new PR with the fixes

</details>

---

<details>
<summary>ℹ️ Review info</summary>

<details>
<summary>⚙️ Run configuration</summary>

**Configuration used**: Path: .coderabbit.yaml

**Review profile**: CHILL

**Plan**: Pro

**Run ID**: `b3c4551f-f31e-4aa4-b7c9-8772b7e12875`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between cbd76fd984596facbbcb9c634bd82f93181e0665 and df9d45e1776bb24071cf780eb9653d98a6701225.

</details>

<details>
<summary>📒 Files selected for processing (15)</summary>

* `README.md`
* `docs/environment-setup.md`
* `docs/installation.md`
* `docs/troubleshooting.md`
* `install/bfs2_installer.py`
* `install/environments/environment-bfs2-gpu.yml`
* `install/environments/environment-bfs2.yml`
* `install/environments/environment-cp3.yml`
* `install/install.ps1`
* `install/install.sh`
* `install/requirements/requirements-cp3.txt`
* `install/requirements/requirements-gpu.txt`
* `install/requirements/requirements.txt`
* `pyproject.toml`
* `scripts/sync_deps.py`

</details>

</details>

<!-- This is an auto-generated comment by CodeRabbit for review status -->

### COMMENTED — @coderabbitai[bot] (2026-05-14T20:24:25Z)

**Actionable comments posted: 1**

<details>
<summary>🤖 Prompt for all review comments with AI agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

Inline comments:
In `@install/install.ps1`:
- Around line 921-924: The current branch that sets $TorchIndex to
"https://download.pytorch.org/whl/cu130" when $driverMajor -lt 580 should first
enforce a lower bound: add an explicit branch for $driverMajor -lt 570 that
writes a message (via Write-Host) advising the user to upgrade their GPU driver
rather than selecting cu130, then only set $TorchIndex to cu130 for 570 <=
$driverMajor -lt 580; also replace the silent catch around driver detection with
logging (e.g., Write-Host or Write-Error) that includes the caught exception
information so detection failures are surfaced instead of being ignored (update
the code near the $driverMajor detection and the block that sets $TorchIndex).
```

</details>

<details>
<summary>🪄 Autofix (Beta)</summary>

Fix all unresolved CodeRabbit comments on this PR:

- [ ] <!-- {"checkboxId": "4b0d0e0a-96d7-4f10-b296-3a18ea78f0b9"} --> Push a commit to this branch (recommended)
- [ ] <!-- {"checkboxId": "ff5b1114-7d8c-49e6-8ac1-43f82af23a33"} --> Create a new PR with the fixes

</details>

---

<details>
<summary>ℹ️ Review info</summary>

<details>
<summary>⚙️ Run configuration</summary>

**Configuration used**: Path: .coderabbit.yaml

**Review profile**: CHILL

**Plan**: Pro

**Run ID**: `7694003b-1b0b-4808-aad5-748b85f21a22`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between df9d45e1776bb24071cf780eb9653d98a6701225 and bf841d3a8066d6a0fcfe0819723540f4fee75405.

</details>

<details>
<summary>📒 Files selected for processing (7)</summary>

* `README.md`
* `docs/environment-setup.md`
* `docs/troubleshooting.md`
* `install/install.ps1`
* `install/requirements/requirements-gpu.txt`
* `install/requirements/requirements.txt`
* `scripts/sync_deps.py`

</details>

<details>
<summary>✅ Files skipped from review due to trivial changes (2)</summary>

* README.md
* docs/environment-setup.md

</details>

<details>
<summary>🚧 Files skipped from review as they are similar to previous changes (2)</summary>

* docs/troubleshooting.md
* scripts/sync_deps.py

</details>

</details>

<!-- This is an auto-generated comment by CodeRabbit for review status -->

---

## Inline review comments

**`docs/environment-setup.md` L475** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **Driver-based instructions contradict the command shown**
> 
> Line 469 says to choose by driver version, but Line 473 always installs `cu132`. This can break installs for R570–R579 users.
> 
> <details>
> <summary>Suggested doc fix</summary>
> 
> ```diff
>  # Pick the wheel index based on driver major version:
>  # - R580+ → cu132 (default; full Blackwell perf for Cellpose 4)
>  # - R570+ → cu130 (fallback)
>  # - Older → upgrade the driver first; CUDA 12.x is no longer supported.
> -pip3 install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu132
> +# R580+:
> +pip3 install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu132
> +# R570-R579:
> +# pip3 install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu130
> ```
> </details>
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@docs/environment-setup.md` around lines 464 - 474, Fix the contradictory
> driver-based install guidance: update the doc text around the nvidia-smi check
> and the pip install command so the pip3 install uses the wheel matching the
> detected driver major version (use cu132 for R580+ and cu130 for R570–R579, and
> instruct users with older drivers to upgrade first); specifically edit the block
> containing the nvidia-smi command and the pip3 install line (the pip3 install
> example currently forcing --index-url .../whl/cu132) to present conditional
> instructions or two explicit pip commands (one for cu132 and one for cu130) and
> a clear fallback/upgrading note for older drivers.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:triton:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->

**`docs/troubleshooting.md` L287** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **“Install matching PyTorch” only shows `cu132`**
> 
> After Line 278 asks users to match by driver, Line 283 still hardcodes `cu132`. Add the `cu130` alternative inline so R570–R579 users don’t follow the wrong command.
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@docs/troubleshooting.md` around lines 278 - 284, The docs currently hardcode
> the PyTorch wheel URL to cu132 in the pip command string "pip3 install
> torch==2.12.0 torchvision==0.27.0 --index-url
> https://download.pytorch.org/whl/cu132"; update that line to present both
> matching alternatives (cu132 and cu130) inline so users can choose the correct
> wheel for their driver (e.g., add the cu130 index URL option or show two
> commands separated/alternatively), keeping the same package versions and making
> clear which CUDA tag to use based on the earlier "nvidia-smi
> --query-gpu=driver_version --format=csv,noheader" check.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:triton:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commit bf841d3

**`install/requirements/requirements.txt` L12** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟡 Minor_ | _⚡ Quick win_
> 
> <details>
> <summary>🧩 Analysis chain</summary>
> 
> 🏁 Script executed:
> 
> ```shell
> #!/bin/bash
> # Verify cu130 guidance/version consistency across dependency manifests.
> rg -n "torch>=2\.11,<2\.12|torchvision>=0\.26,<0\.27|cu130|torch==2\.12\.0|torchvision==0\.27\.0" \
>   install/requirements/requirements.txt \
>   install/requirements/requirements-cp3.txt \
>   pyproject.toml
> ```
> 
> Repository: derekthirstrup/BFS
> 
> Length of output: 1090
> 
> ---
> 
> 
> 
> </details>
> 
> **Fallback guidance points to outdated versions that don't match the cu130 configuration.**
> 
> Line 11 suggests `torch>=2.11,<2.12 / torchvision>=0.26,<0.27`, but the cu130 fallback in requirements-cp3.txt (referenced in the comment itself) uses `torch==2.12.0` and `torchvision==0.27.0`, creating inconsistent guidance.
> 
> <details>
> <summary>Suggested fix</summary>
> 
> ```diff
> -#   plus torch>=2.11,<2.12 / torchvision>=0.26,<0.27.
> +#   plus torch==2.12.0 / torchvision==0.27.0.
> ```
> </details>
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@install/requirements/requirements.txt` around lines 8 - 12, The comment's
> fallback guidance lists incompatible version ranges (e.g., "torch>=2.11,<2.12 /
> torchvision>=0.26,<0.27") that conflict with the cu130 example in
> requirements-cp3.txt (which uses "torch==2.12.0" and "torchvision==0.27.0");
> update the comment to consistently recommend the same torch/torchvision versions
> for cu130 across both files (either change the comment to point to torch==2.12.0
> and torchvision==0.27.0 or adjust requirements-cp3.txt to match the ranges), and
> mention the correct --extra-index-url hint (cu130) alongside the exact package
> specifiers so readers get consistent fallback guidance.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commit bf841d3

**`README.md` L199** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **Driver threshold condition is overly broad**
> 
> Line 199 says `cu130` for `< R580`, which includes unsupported `< R570` drivers. Please narrow it to `R570–R579` to stay consistent with Line 198.
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@README.md` at line 199, Update the "Driver detection" sentence to narrow the
> driver range: change the clause that currently says "cu130 < R580" to explicitly
> state "R570–R579 (cu130)" so it matches the previous line's R570–R579 range;
> edit the text under the "Driver detection" bullet (the sentence that runs
> `nvidia-smi --query-gpu=driver_version` and selects `cu132`/`cu130`) to reflect
> `cu130` applies only to R570–R579 rather than all `< R580`.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:triton:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commit bf841d3

**`scripts/sync_deps.py` L223** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟡 Minor_ | _⚡ Quick win_
> 
> <details>
> <summary>🧩 Analysis chain</summary>
> 
> 🏁 Script executed:
> 
> ```shell
> #!/bin/bash
> # Verify stale CUDA 12.x guidance is removed from generator and generated files.
> rg -n "CUDA 12\.x or 13\.x drivers installed|R580\+|R570-R579" \
>   scripts/sync_deps.py \
>   install/environments/environment-bfs2-gpu.yml \
>   install/requirements/requirements-gpu.txt
> ```
> 
> Repository: derekthirstrup/BFS
> 
> Length of output: 598
> 
> ---
> 
> 
> 
> </details>
> 
> **Update generator templates to remove stale CUDA 12.x driver guidance.**
> 
> The generator templates at lines 305 and 496 still output "CUDA 12.x or 13.x drivers installed," which contradicts the CUDA 12.x removal and misleads users. This propagates to generated files (install/requirements/requirements-gpu.txt:26 and install/environments/environment-bfs2-gpu.yml:113).
> 
> <details>
> <summary>Suggested fix</summary>
> 
> ```diff
> -    # - CUDA 12.x or 13.x drivers installed
> +    # - NVIDIA driver R580+ for cu132 default installs
> +    # - NVIDIA driver R570-R579 requires cu130 fallback wheels
> ```
> </details>
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@scripts/sync_deps.py` around lines 219 - 223, Update the generator templates
> that still emit the string "CUDA 12.x or 13.x drivers installed" so they no
> longer reference CUDA 12.x; replace that text with the correct guidance
> mentioning only CUDA 13.x (or the explicit driver requirement, e.g. "CUDA 13.x
> driver (R580+)") in both template occurrences inside scripts/sync_deps.py where
> that exact string appears, and then regenerate the outputs so
> install/requirements/requirements-gpu.txt and
> install/environments/environment-bfs2-gpu.yml no longer contain "CUDA 12.x".
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commit bf841d3

**`install/install.ps1` L924** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> <details>
> <summary>❓ Verification inconclusive</summary>
> 
> Script executed:
> 
> ```shell
> #!/bin/bash
> # Verify driver-range handling consistency across installer entry points.
> rg -n -C3 'driver.*570|driver.*580|cu130|cu132|nvidia-smi|driverMajor' install/install.ps1 install/install.sh install/bfs2_installer.py
> ```
> 
> Repository: derekthirstrup/BFS
> 
> ---
> 
> Repository: derekthirstrup/BFS
> Exit code: 0
> 
> 
> stdout:
> ```
> install/bfs2_installer.py-45-ALL_PYTHON_VERSIONS = ["3.13", "3.14", "3.14t"]
> install/bfs2_installer.py-46-DEFAULT_PYTHON = "3.13"
> install/bfs2_installer.py-47-CP3_PYTHON = "3.13"
> install/bfs2_installer.py:48:# Default torch wheel index (CUDA 13.2 — needs NVIDIA driver R580+).
> install/bfs2_installer.py:49:# Installer detects driver at install time and substitutes cu130 if R570.
> install/bfs2_installer.py:50:PYTORCH_CU132_INDEX = "https://download.pytorch.org/whl/cu132"
> install/bfs2_installer.py:51:PYTORCH_CU130_INDEX = "https://download.pytorch.org/whl/cu130"
> install/bfs2_installer.py-52-PYTORCH_CUDA13_EXTRA_INDEX = PYTORCH_CU132_INDEX  # kept as fallback constant
> install/bfs2_installer.py-53-CU132_MIN_DRIVER_MAJOR = 580
> install/bfs2_installer.py-54-PYTORCH_PACKAGES = ("torch", "torchvision")
> --
> install/bfs2_installer.py-168-    def _select_torch_index(self) -> str:
> install/bfs2_installer.py-169-        """Pick the PyTorch wheel index based on the installed NVIDIA driver.
> install/bfs2_installer.py-170-
> install/bfs2_installer.py:171:        Default is cu132 (needs driver R580+ for Blackwell). If nvidia-smi
> install/bfs2_installer.py:172:        reports a driver major < 580, falls back to cu130 (R570 baseline).
> install/bfs2_installer.py:173:        If nvidia-smi is unavailable (no GPU, or CLI missing), defaults to cu132
> install/bfs2_installer.py-174-        on the assumption that the user requested GPU install for a reason.
> install/bfs2_installer.py-175-        Result is cached for the lifetime of the installer.
> install/bfs2_installer.py-176-        """
> --
> install/bfs2_installer.py-181-            return self._torch_index_url
> install/bfs2_installer.py-182-        try:
> install/bfs2_installer.py-183-            result = _run(
> install/bfs2_installer.py:184:                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
> install/bfs2_installer.py-185-                log_fn=lambda _msg: None,
> install/bfs2_installer.py-186-            )
> install/bfs2_installer.py-187-            if result.returncode == 0 and result.stdout:
> --
> install/bfs2_installer.py-197-                    self.log(
> install/bfs2_installer.py-198-                        f"  Detected NVIDIA driver {first_line} (< R{CU132_MIN_DRIVER_MAJOR}). "
> install/bfs2_installer.py-199-                        "Falling back to PyTorch CUDA 13.0 wheels — Blackwell perf "
> install/bfs2_installer.py:200:                        "improvements present only in cu132 will be unavailable. "
> install/bfs2_installer.py:201:                        f"Update your driver to R{CU132_MIN_DRIVER_MAJOR}+ for cu132."
> install/bfs2_installer.py-202-                    )
> install/bfs2_installer.py-203-                    self._torch_index_url = PYTORCH_CU130_INDEX
> install/bfs2_installer.py-204-                return self._torch_index_url
> install/bfs2_installer.py-205-        except (FileNotFoundError, ValueError, IndexError, OSError):
> install/bfs2_installer.py-206-            pass
> install/bfs2_installer.py-207-        self.log(
> install/bfs2_installer.py:208:            "  Could not detect NVIDIA driver via nvidia-smi. "
> install/bfs2_installer.py-209-            f"Defaulting to PyTorch CUDA 13.2. If your driver is < R{CU132_MIN_DRIVER_MAJOR}, "
> install/bfs2_installer.py:210:            "torch install will fail — re-run with cu130 by editing PYTORCH_CU132_INDEX."
> install/bfs2_installer.py-211-        )
> install/bfs2_installer.py-212-        self._torch_index_url = PYTORCH_CU132_INDEX
> install/bfs2_installer.py-213-        return self._torch_index_url
> --
> install/bfs2_installer.py-959-            self.log("  Removing any preinstalled CPU PyTorch packages from CP3...")
> install/bfs2_installer.py-960-            self._remove_pytorch_packages(cp3_dir, bfs_dir)
> install/bfs2_installer.py-961-            self.log("  Installing PyTorch with CUDA for CP3...")
> install/bfs2_installer.py:962:            # CP3 uses the same index as the main env (cu132 default with cu130 fallback).
> install/bfs2_installer.py-963-            torch_cmd.extend(["--index-url", self._select_torch_index()])
> install/bfs2_installer.py-964-        else:
> install/bfs2_installer.py-965-            self.log("  Installing PyTorch CPU-only for CP3...")
> --
> install/install.sh-628-    uv pip install --python .venv-cp3 "cellpose>=3.0,<4.0" bioio tifffile numpy psutil
> install/install.sh-629-
> install/install.sh-630-    # Install PyTorch for GPU support if requested.
> install/install.sh:631:    # Default to cu132 (CUDA 13.2 — needs NVIDIA driver R580+). If nvidia-smi
> install/install.sh:632:    # reports an older driver, fall back to cu130 (R570+).
> install/install.sh-633-    if [ "$INSTALL_GPU" = true ]; then
> install/install.sh-634-        echo -e "${BLUE}  Installing PyTorch with CUDA for CP3...${NC}"
> install/install.sh:635:        TORCH_INDEX="https://download.pytorch.org/whl/cu132"
> install/install.sh:636:        if command -v nvidia-smi >/dev/null 2>&1; then
> install/install.sh:637:            DRIVER_VER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1)
> install/install.sh-638-            DRIVER_MAJOR=${DRIVER_VER%%.*}
> install/install.sh-639-            if [ -n "$DRIVER_MAJOR" ] && [ "$DRIVER_MAJOR" -lt 580 ] 2>/dev/null; then
> install/install.sh:640:                echo -e "${BLUE}    Driver ${DRIVER_VER} < R580 — using cu130 fallback for CP3${NC}"
> install/install.sh:641:                TORCH_INDEX="https://download.pytorch.org/whl/cu130"
> install/install.sh-642-            fi
> install/install.sh-643-        fi
> install/install.sh-644-        uv pip install --python .venv-cp3 torch==2.12.0 torchvision==0.27.0 --index-url "$TORCH_INDEX"
> --
> install/install.ps1-906-        & uv pip install --python .venv-cp3 "cellpose>=3.0,<4.0" bioio tifffile numpy psutil 2>&1 | Write-Host
> install/install.ps1-907-
> install/install.ps1-908-        # Install PyTorch for GPU support if requested.
> install/install.ps1:909:        # Default to cu132 (CUDA 13.2 - needs NVIDIA driver R580+). If
> install/install.ps1:910:        # nvidia-smi reports an older driver, fall back to cu130 (R570+).
> install/install.ps1-911-        if ($InstallGpu) {
> install/install.ps1-912-            Write-Host "  Installing PyTorch with CUDA for CP3..." -ForegroundColor Cyan
> install/install.ps1:913:            $TorchIndex = "https://download.pytorch.org/whl/cu132"
> install/install.ps1:914:            $nvSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
> install/install.ps1-915-            if ($nvSmi) {
> install/install.ps1-916-                try {
> install/install.ps1:917:                    $driverLine = (& nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>$null | Select-Object -First 1)
> install/install.ps1-918-                    if ($driverLine) {
> install/install.ps1-919-                        $driverVer = $driverLine.Trim()
> install/install.ps1:920:                        $driverMajor = [int]($driverVer -split '\.')[0]
> install/install.ps1:921:                        if ($driverMajor -lt 580) {
> install/install.ps1:922:                            Write-Host "    Driver $driverVer < R580 - using cu130 fallback for CP3" -ForegroundColor Cyan
> install/install.ps1:923:                            $TorchIndex = "https://download.pytorch.org/whl/cu130"
> install/install.ps1-924-                        }
> install/install.ps1-925-                    }
> install/install.ps1-926-                } catch {
> install/install.ps1:927:                    # Best-effort driver detection; fall back silently to cu132.
> install/install.ps1:928:                    # If the user's driver is actually < R580 the torch install
> install/install.ps1-929-                    # will surface a clearer error than we could produce here.
> install/install.ps1-930-                }
> install/install.ps1-931-            }
> 
> ```
> 
> ---
> 
> 
> 
> </details>
> 
> **Enforce the R570 lower bound before selecting `cu130` and replace the silent catch block.**
> 
> Lines 921-930 currently allow all `< 580` drivers to fall back to cu130 (including unsupported `< 570`) and suppress detection errors silently. Add an explicit `< 570` branch that prompts for upgrade, then log detection failures instead of failing silently.
> 
> <details>
> <summary>Suggested fix</summary>
> 
> ```diff
> -                        if ($driverMajor -lt 580) {
> +                        if ($driverMajor -lt 570) {
> +                            Write-Host "    Driver $driverVer < R570 - CUDA 13.x is unsupported. Please upgrade NVIDIA driver." -ForegroundColor Red
> +                            throw "Unsupported NVIDIA driver for GPU install (requires R570+)."
> +                        } elseif ($driverMajor -lt 580) {
>                              Write-Host "    Driver $driverVer < R580 - using cu130 fallback for CP3" -ForegroundColor Cyan
>                              $TorchIndex = "https://download.pytorch.org/whl/cu130"
>                          }
>                      }
>                  } catch {
> -                    # Best-effort driver detection; fall back silently to cu132.
> -                    # If the user's driver is actually < R580 the torch install
> -                    # will surface a clearer error than we could produce here.
> +                    Write-Host "    WARNING: Could not parse NVIDIA driver version; defaulting to cu132." -ForegroundColor Yellow
>                  }
>              }
> ```
> </details>
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@install/install.ps1` around lines 921 - 924, The current branch that sets
> $TorchIndex to "https://download.pytorch.org/whl/cu130" when $driverMajor -lt
> 580 should first enforce a lower bound: add an explicit branch for $driverMajor
> -lt 570 that writes a message (via Write-Host) advising the user to upgrade
> their GPU driver rather than selecting cu130, then only set $TorchIndex to cu130
> for 570 <= $driverMajor -lt 580; also replace the silent catch around driver
> detection with logging (e.g., Write-Host or Write-Error) that includes the
> caught exception information so detection failures are surfaced instead of being
> ignored (update the code near the $driverMajor detection and the block that sets
> $TorchIndex).
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commit 960e986

---

## Conversation

**@coderabbitai[bot]** (2026-05-14T20:14:11Z):

<!-- This is an auto-generated comment: summarize by coderabbit.ai -->
No actionable comments were generated in the recent review. 🎉

<details>
<summary>ℹ️ Recent review info</summary>

<details>
<summary>⚙️ Run configuration</summary>

**Configuration used**: Path: .coderabbit.yaml

**Review profile**: CHILL

**Plan**: Pro

**Run ID**: `14e6b81b-b51d-418f-9359-f5d1cc9b74fd`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between bf841d3a8066d6a0fcfe0819723540f4fee75405 and 960e986c7327e31f6394e9af3effe02b691e85de.

</details>

<details>
<summary>📒 Files selected for processing (2)</summary>

* `install/environments/environment-bfs2-gpu.yml`
* `install/install.ps1`

</details>

<details>
<summary>🚧 Files skipped from review as they are similar to previous changes (2)</summary>

* install/environments/environment-bfs2-gpu.yml
* install/install.ps1

</details>

</details>

---
<!-- walkthrough_start -->

## Walkthrough

Defaults PyTorch CUDA wheels to CUDA 13.2 (cu132) with an install-time NVIDIA-driver-based fallback to CUDA 13.0 (cu130); adds free-threaded Python support (3.14t) and related installer, environment, script, and documentation updates.

## Changes

**Installer, environments, requirements, scripts, and docs (single cohesive cohort)**

|Layer / File(s)|Summary|
|---|---|
|**Installer constants + wheel-index strategy** <br> `install/bfs2_installer.py`|Adds `PYTORCH_CU132_INDEX`, `PYTORCH_CU130_INDEX`, `CU132_MIN_DRIVER_MAJOR`; repoints prior extra-index to cu132.|
|**Installer: runtime wheel selection** <br> `install/bfs2_installer.py`|Adds cached `BFS2Installer._select_torch_index()` that runs `nvidia-smi`, selects cu132 for driver ≥ threshold, otherwise cu130, and falls back to cu132 on detection failure or when GPU is disabled.|
|**Installer: Python 3.14t free-threaded support** <br> `install/bfs2_installer.py`|Extends `_normalize_requested_python_version()` to handle `3.14t` (Windows redirect to default Python; non-Windows note about CuPy source build/tooling). `_find_system_python()` prefers free-threaded `python{base}t` when requested.|
|**Installer: integrate dynamic index and pinning** <br> `install/bfs2_installer.py`|Main and CP3 environment PyTorch install steps use `self._select_torch_index()`; CP3 PyTorch deps pinned to `torch==2.12.0` / `torchvision==0.27.0`.|
|**Conda environment specs** <br> `install/environments/environment-bfs2-gpu.yml`, `install/environments/environment-bfs2.yml`, `install/environments/environment-cp3.yml`|Pin `pytorch==2.12.0`, `torchvision==0.27.0`; update `pytorch-cuda` to `13.2` (gpu env) and align CP3 to `13.2`; numpy/CuPy comment updates in gpu env.|
|**Requirements and generated requirements** <br> `install/requirements/requirements.txt`, `install/requirements/requirements-cp3.txt`, `install/requirements/requirements-gpu.txt`|Switch PyTorch wheel indices from cu130 → cu132, pin `torch==2.12.0` / `torchvision==0.27.0`, bump `cuda-pathfinder` and add driver-fallback comments.|
|**Install scripts: shell & PowerShell** <br> `install/install.sh`, `install/install.ps1`|CP3 install logic now queries `nvidia-smi` to choose cu132 (default) or cu130 (fallback if driver <580), errors for too-old drivers, and pins `torch`/`torchvision` versions for GPU and CPU installs.|
|**PyPI/packaging extras** <br> `pyproject.toml`|Default `gpu` extra now targets CUDA 13.2 and pins `torch`/`torchvision`; removes `gpu-cuda12` and adds `gpu-cu130` alternate extra for CUDA 13.0 fallback.|
|**Dependency generator** <br> `scripts/sync_deps.py`|Updates generated YAMLs and GPU requirements text to target CUDA 13.2 and reflect the driver-based cu132/cu130 guidance.|
|**Documentation: installation & troubleshooting** <br> `docs/environment-setup.md`, `docs/installation.md`, `docs/troubleshooting.md`, `README.md`|Replace CUDA-toolkit-based guidance with NVIDIA-driver-based mapping (cu132 default for R580+, cu130 fallback for R570–R579), document installer runtime detection, add Python 3.14t notes and Windows fallback to 3.13 for a failing bioio-czi build.|

## Sequence Diagram

```mermaid
sequenceDiagram
    participant User
    participant Installer
    participant NvidiaSMI
    participant PyPI as "PyTorch Index"
    participant Env as "Conda/venv"

    User->>Installer: run installer (with GPU)
    Installer->>NvidiaSMI: run `nvidia-smi` (query driver_version)
    NvidiaSMI-->>Installer: driver major (e.g., 580 / 575 / error)
    alt driver >= CU132_MIN_DRIVER_MAJOR
        Installer->>PyPI: select cu132 index
    else driver >= 570 and < CU132_MIN_DRIVER_MAJOR
        Installer->>PyPI: select cu130 index (fallback)
    else detection failed or GPU disabled
        Installer->>PyPI: default to cu132 index (fallback)
    end
    Installer->>Env: pip/conda install pinned torch & torchvision from chosen index
    Env-->>Installer: install success/failure
    Installer-->>User: finish (notes about CuPy build for 3.14t if applicable)
```

## Estimated code review effort

🎯 4 (Complex) | ⏱️ ~45 minutes

## Possibly related PRs

- [derekthirstrup/BFS#102](https://github.com/AllenCell/biofile-segmentation/pull/102): Introduced the dependency-generation pipeline (`scripts/sync_deps.py`) and generated env/requirements files modified by this PR.
- [derekthirstrup/BFS#145](https://github.com/AllenCell/biofile-segmentation/pull/145): Related updates to CUDA-13/CuPy and dependency pinning that overlap with this PR's CUDA/CuPy compatibility adjustments.

<!-- walkthrough_end -->
<!-- pre_merge_checks_walkthrough_start -->

<details>
<summary>🚥 Pre-merge checks | ✅ 4 | ❌ 1</summary>

### ❌ Failed checks (1 warning)

|     Check name     | Status     | Explanation                                                                           | Resolution                                                                         |
| :----------------: | :--------- | :------------------------------------------------------------------------------------ | :--------------------------------------------------------------------------------- |
| Docstring Coverage | ⚠️ Warning | Docstring coverage is 63.64% which is insufficient. The required threshold is 80.00%. | Write docstrings for the functions missing them to satisfy the coverage threshold. |

<details>
<summary>✅ Passed checks (4 passed)</summary>

|         Check name         | Status   | Explanation                                                                                                                                                                                                                                                                                                                                             |
| :------------------------: | :------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
|         Title check        | ✅ Passed | The PR title accurately describes the main change: upgrading to PyTorch 2.12.0 with CUDA 13.2 as default and adding Python 3.14t support, which aligns with the core objectives of targeting Blackwell performance and updating the dependency stack.                                                                                                   |
|      Description check     | ✅ Passed | The PR description comprehensively covers the changes: it includes a clear summary, driver/CUDA compatibility matrix, affected files, detailed test plan, and necessary context about the Blackwell optimization and follow-ups. While not strictly following the template structure, it provides all critical information needed for review and merge. |
|     Linked Issues check    | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                                                                                                                                                                                                                                |
| Out of Scope Changes check | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                                                                                                                                                                                                                                |

</details>

<sub>✏️ Tip: You can configure your own custom pre-merge checks in the settings.</sub>

</details>

<!-- pre_merge_checks_walkthrough_end -->
<!-- tips_start -->

---




<sub>Comment `@coderabbitai help` to get the list of available commands and usage tips.</sub>

<!-- tips_end -->
<!-- internal state start -->



---

_AllenCell PR body truncated at ~65 KiB (personal PR had 68907 chars of metadata + comments). See the Source PR link above for the full conversation._
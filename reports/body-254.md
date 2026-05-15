## Synced from personal-fork PR

- **Source PR:** https://github.com/AllenCell/biofile-segmentation/pull/254
- **Original author:** @derekthirstrup
- **Merged at:** 2026-05-14T20:56:19Z
- **Merge commit:** `1742c5375d9b1e2b222e25423fb7ca61580f9cc2`

---

## Original PR description

## Summary
- Removes the `pull_request:` trigger from `.github/workflows/docker.yml`
- Docker image build is now driven only by:
  - `workflow_call` from `release-please.yml` (versioned image on each tag)
  - `workflow_dispatch` (manual, for pre-validating Dockerfile changes)
- Eliminates ~7 min of paid Actions runtime per PR that touched `bfs2/**`, `install/**`, `Dockerfile`, `pyproject.toml`, `.dockerignore`, or `docker.yml`

## Motivation
The `build-and-push` job is non-blocking (the `All Checks Passed` rollup does not require it), so PR-time docker builds were burning credits without gating merges. Per CLAUDE.md ("GitHub Actions credits are metered; never rerun a docker job"), the existing policy was already to never rerun docker on failure — this PR completes the picture by not triggering it on PR in the first place. Dockerfile regressions get caught at release-please tag time, with one-line revert if anything breaks.

## Test plan
- [x] `pull_request:` block removed; `workflow_call` and `workflow_dispatch` retained
- [ ] After merge: open a no-op PR touching `bfs2/**` and confirm no docker job appears in `gh pr checks`
- [ ] Next release-please tag triggers docker.yml via `workflow_call` and publishes `ghcr.io/<owner>/bfs2-gpu:<version>`

🤖 Generated with [Claude Code](https://claude.com/claude-code)

<!-- This is an auto-generated comment: release notes by coderabbit.ai -->
## Summary by CodeRabbit

* **Chores**
  * Adjusted CI workflow to stop running Docker validation on pull requests, reducing automated Actions usage.
  * Retained manual and release-triggered workflow paths for builds and image publishing; image pushes now occur only during designated release/dispatch runs.
  * Updated workflow gating so credential and publish steps run only in non-PR (release/dispatch) executions.

<!-- review_stack_entry_start -->

[![Review Change Stack](https://storage.googleapis.com/coderabbit_public_assets/review-stack-in-coderabbit-ui.svg)](https://app.coderabbit.ai/change-stack/derekthirstrup/BFS/pull/254)

<!-- review_stack_entry_end -->
<!-- end of auto-generated comment: release notes by coderabbit.ai -->

---

## Reviews on personal PR

### COMMENTED — @coderabbitai[bot] (2026-05-14T20:48:23Z)

**Actionable comments posted: 1**

<details>
<summary>🤖 Prompt for all review comments with AI agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

Inline comments:
In @.github/workflows/docker.yml:
- Around line 12-14: The workflow's manual trigger (workflow_dispatch) currently
runs the GHCR authentication and image-push steps, allowing ad-hoc publishes;
restrict the GHCR login and docker/build-push-action push steps so they only run
for release-tag pushes (e.g., require startsWith(github.ref, 'refs/tags/') or
github.event_name == 'release') instead of on workflow_dispatch; update the GHCR
auth step and the docker image push step(s) (the steps that authenticate to GHCR
and call docker/build-push-action with push: true) to include an if-condition
that prevents push/auth on manual pre-validation runs and only permits them for
tag-based releases.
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

**Run ID**: `cc5d932b-1c04-4733-840f-b0c71509a417`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between cbd76fd984596facbbcb9c634bd82f93181e0665 and 0fce551bbc6613f647ba38d3176ec9cfd07d8a29.

</details>

<details>
<summary>📒 Files selected for processing (1)</summary>

* `.github/workflows/docker.yml`

</details>

</details>

<!-- This is an auto-generated comment by CodeRabbit for review status -->

---

## Inline review comments

**`.github/workflows/docker.yml` L14** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **Manual “pre-validation” runs still publish images.**
> 
> Line 12 describes `workflow_dispatch` as pre-validation, but Lines 56-57 and 80 make manual runs authenticate and push to GHCR. This allows out-of-release publishes (including accidental `latest` updates from main), which conflicts with the release-tag-only publishing intent.
> 
>  
> 
> <details>
> <summary>Suggested fix</summary>
> 
> ```diff
>        - name: Log in to GHCR
> -        if: github.event_name != 'pull_request'
> +        if: github.event_name == 'workflow_call'
>          uses: docker/login-action@v4
>          with:
>            registry: ${{ env.REGISTRY }}
>            username: ${{ github.actor }}
>            password: ${{ secrets.GITHUB_TOKEN }}
> 
>        - name: Build and push
>          uses: docker/build-push-action@v7
>          with:
>            context: .
> -          push: ${{ github.event_name != 'pull_request' }}
> +          push: ${{ github.event_name == 'workflow_call' }}
>            tags: ${{ steps.meta.outputs.tags }}
>            labels: ${{ steps.meta.outputs.labels }}
> ```
> </details>
> 
> 
> Also applies to: 56-57, 80-80
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In @.github/workflows/docker.yml around lines 12 - 14, The workflow's manual
> trigger (workflow_dispatch) currently runs the GHCR authentication and
> image-push steps, allowing ad-hoc publishes; restrict the GHCR login and
> docker/build-push-action push steps so they only run for release-tag pushes
> (e.g., require startsWith(github.ref, 'refs/tags/') or github.event_name ==
> 'release') instead of on workflow_dispatch; update the GHCR auth step and the
> docker image push step(s) (the steps that authenticate to GHCR and call
> docker/build-push-action with push: true) to include an if-condition that
> prevents push/auth on manual pre-validation runs and only permits them for
> tag-based releases.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commit 672532c

---

## Conversation

**@coderabbitai[bot]** (2026-05-14T20:46:34Z):

<!-- This is an auto-generated comment: summarize by coderabbit.ai -->
No actionable comments were generated in the recent review. 🎉

<details>
<summary>ℹ️ Recent review info</summary>

<details>
<summary>⚙️ Run configuration</summary>

**Configuration used**: Path: .coderabbit.yaml

**Review profile**: CHILL

**Plan**: Pro

**Run ID**: `25597a3a-e92d-4809-a997-48acf09b0ddf`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between 0fce551bbc6613f647ba38d3176ec9cfd07d8a29 and 672532c7ee3f01df2f61bdb5d2f2a774a17b655e.

</details>

<details>
<summary>📒 Files selected for processing (1)</summary>

* `.github/workflows/docker.yml`

</details>

<details>
<summary>🚧 Files skipped from review as they are similar to previous changes (1)</summary>

* .github/workflows/docker.yml

</details>

</details>

---
<!-- walkthrough_start -->

## Walkthrough

The GitHub Actions `docker.yml` workflow removes PR-triggered Docker builds (replacing that block with explanatory comments) and changes runtime gating: GHCR login and Docker push now run only for `workflow_call` (and not on PRs), while `workflow_dispatch`/manual builds remain available.

## Changes

**Docker workflow configuration**

|Layer / File(s)|Summary|
|---|---|
|**Workflow trigger and documentation** <br> `.github/workflows/docker.yml`|Removed the `pull_request` trigger; replaced with inline comments documenting that PR-time validation is intentionally disabled to avoid Actions credit usage and that manual `workflow_dispatch` builds are supported.|
|**GHCR login gating** <br> `.github/workflows/docker.yml`|Changed the `if:` condition for the GHCR login step from `github.event_name != 'pull_request'` to `github.event_name == 'workflow_call'`, enabling login only when invoked via `workflow_call`.|
|**Docker build-and-push gating** <br> `.github/workflows/docker.yml`|Updated the `push:`/publishing condition for the build-and-push step from excluding PRs (`event_name != 'pull_request'`) to only pushing when `event_name == 'workflow_call'`.|

## Estimated code review effort

🎯 3 (Moderate) | ⏱️ ~20 minutes

<!-- walkthrough_end -->
<!-- pre_merge_checks_walkthrough_start -->

<details>
<summary>🚥 Pre-merge checks | ✅ 4 | ❌ 1</summary>

### ❌ Failed checks (1 inconclusive)

|     Check name    | Status         | Explanation                                                                                                                                                                                                                                                                       | Resolution                                                                                                                                                                                                                                          |
| :---------------: | :------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Description check | ❓ Inconclusive | The description covers the key sections: Summary, Motivation, and Test plan with clear rationale; however, it deviates significantly from the template format and omits most structured sections like Type of Change, Changes Made details, Testing Coverage, and other sections. | While the description effectively communicates the intent, consider aligning with the template structure by adding sections like Type of Change (CI/CD improvement), detailed Changes Made list, and explicit confirmation of test steps completed. |

<details>
<summary>✅ Passed checks (4 passed)</summary>

|         Check name         | Status   | Explanation                                                                                                                                         |
| :------------------------: | :------- | :-------------------------------------------------------------------------------------------------------------------------------------------------- |
|         Title check        | ✅ Passed | The title clearly and concisely summarizes the main change: removing the PR trigger and limiting Docker builds to release tags and manual dispatch. |
|     Docstring Coverage     | ✅ Passed | No functions found in the changed files to evaluate docstring coverage. Skipping docstring coverage check.                                          |
|     Linked Issues check    | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                            |
| Out of Scope Changes check | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                            |

</details>

<sub>✏️ Tip: You can configure your own custom pre-merge checks in the settings.</sub>

</details>

<!-- pre_merge_checks_walkthrough_end -->
<!-- tips_start -->

---




<sub>Comment `@coderabbitai help` to get the list of available commands and usage tips.</sub>

<!-- tips_end -->
<!-- internal state start -->


<!-- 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 -->

<!-- internal state end -->

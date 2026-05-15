## Synced from personal-fork PR

- **Source PR:** https://github.com/AllenCell/biofile-segmentation/pull/255
- **Original author:** @derekthirstrup
- **Merged at:** 2026-05-14T21:19:16Z
- **Merge commit:** `2e60c80406cd4ea0d6fb5dc5ac7207a2834d7157`

---

## Original PR description

## Summary
Hotfix for a regression introduced by #254. The condition `github.event_name == 'workflow_call'` doesn't work inside reusable workflows — inside `docker.yml` when called from `release-please.yml`, `github.event_name` is the **caller's** event (`push` from the release-please merge), **not** `'workflow_call'`. Result on the v2.11.0 build (release-please run [25885471856](https://github.com/AllenCell/biofile-segmentation/actions/runs/25885471856)):

- **Log in to GHCR** step: skipped
- **Build and push** ran with `push: false`
- ~10 min build, no image published to ghcr.io/allencell/bfs2-gpu:v2.11.0

## Fix
- Gate both **Log in to GHCR** and the `push:` arg on `inputs.tag_name != ''` instead. `tag_name` is `required: true` on `workflow_call` (always set by release-please) and now an optional input on `workflow_dispatch` (default `''`).
- Adds an optional `tag_name` input to `workflow_dispatch` so v2.11.0 can be manually republished after this merges:
  ```bash
  gh workflow run docker.yml --ref main -f tag_name=v2.11.0
  ```
  Leaving it blank still gives build-only validation (the intent from #254).

## Why this is correct
Per GitHub's reusable-workflow docs, the `github` context inside a called workflow reflects the caller's trigger event. The official pattern is to gate on inputs that are only present on `workflow_call`. Since `tag_name` is the input release-please provides, gating on it cleanly distinguishes "publishing a release" from "ad-hoc pre-validation."

## Test plan
- [ ] CI green on this PR (CodeRabbit only — `test.yml` path filter excludes `.github/workflows/docker.yml`)
- [ ] Merge → manually republish v2.11.0:
  ```bash
  gh workflow run docker.yml --ref main -f tag_name=v2.11.0
  ```
- [ ] Verify `ghcr.io/allencell/bfs2-gpu:v2.11.0` exists in GHCR Packages UI

🤖 Generated with [Claude Code](https://claude.com/claude-code)

<!-- This is an auto-generated comment: release notes by coderabbit.ai -->

## Summary by CodeRabbit

* **Chores**
  * Enhanced Docker image build workflow to support flexible deployment options. Builds can now be validated without automatic publication; publishing to the container registry occurs only when an explicit tag is provided during workflow invocation.

<!-- review_stack_entry_start -->

[![Review Change Stack](https://storage.googleapis.com/coderabbit_public_assets/review-stack-in-coderabbit-ui.svg)](https://app.coderabbit.ai/change-stack/derekthirstrup/BFS/pull/255)

<!-- review_stack_entry_end -->

<!-- end of auto-generated comment: release notes by coderabbit.ai -->

---

## Conversation

**@coderabbitai[bot]** (2026-05-14T21:13:23Z):

<!-- This is an auto-generated comment: summarize by coderabbit.ai -->
No actionable comments were generated in the recent review. 🎉

<details>
<summary>ℹ️ Recent review info</summary>

<details>
<summary>⚙️ Run configuration</summary>

**Configuration used**: Path: .coderabbit.yaml

**Review profile**: CHILL

**Plan**: Pro

**Run ID**: `b6f14678-10bb-4598-8fb4-35dfae514838`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between 2ab46c06f85a52480ea138f6887d45a7e9eb5e23 and 8177d3c9c9887efde1c0c877f21b98d0eba177f5.

</details>

<details>
<summary>📒 Files selected for processing (1)</summary>

* `.github/workflows/docker.yml`

</details>

</details>

---
<!-- walkthrough_start -->

## Walkthrough

The Docker workflow's `workflow_dispatch` manual trigger now accepts an optional `tag_name` input that gates GHCR authentication and image publishing, enabling build-only validation when unset and tag-driven release when provided.

## Changes

**Tag-driven Docker build and publish**

|Layer / File(s)|Summary|
|---|---|
|**Add tag_name input and conditional publish logic** <br> `.github/workflows/docker.yml`|The workflow_dispatch trigger gains an optional `tag_name` input; GHCR login and build-and-push steps now run only when tag_name is non-empty, supporting both build-only validation and tag-driven release modes.|

## Estimated code review effort

🎯 2 (Simple) | ⏱️ ~8 minutes

## Possibly related PRs

- [derekthirstrup/BFS#254](https://github.com/AllenCell/biofile-segmentation/pull/254): Both PRs modify the conditional gating of GHCR login and build-and-push steps in the Docker workflow, with overlapping changes to the same step conditionals.

<!-- walkthrough_end -->
<!-- pre_merge_checks_walkthrough_start -->

<details>
<summary>🚥 Pre-merge checks | ✅ 5</summary>

<details>
<summary>✅ Passed checks (5 passed)</summary>

|         Check name         | Status   | Explanation                                                                                                                                                                                       |
| :------------------------: | :------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
|         Title check        | ✅ Passed | The PR title clearly summarizes the main change: gating docker push on inputs.tag_name, with context about republishing v2.11.0.                                                                  |
|      Description check     | ✅ Passed | The PR description covers the essential context (regression fix, observed failure, proposed solution, rationale, and test plan) but does not follow the repository's detailed template structure. |
|     Docstring Coverage     | ✅ Passed | No functions found in the changed files to evaluate docstring coverage. Skipping docstring coverage check.                                                                                        |
|     Linked Issues check    | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                                                                          |
| Out of Scope Changes check | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                                                                          |

</details>

<sub>✏️ Tip: You can configure your own custom pre-merge checks in the settings.</sub>

</details>

<!-- pre_merge_checks_walkthrough_end -->
<!-- tips_start -->

---




<sub>Comment `@coderabbitai help` to get the list of available commands and usage tips.</sub>

<!-- tips_end -->
<!-- internal state start -->


<!-- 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= -->

<!-- internal state end -->

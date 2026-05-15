## Synced from personal-fork PR

- **Source PR:** https://github.com/AllenCell/biofile-segmentation/pull/245
- **Original author:** @derekthirstrup
- **Merged at:** 2026-05-14T16:41:53Z
- **Merge commit:** `cd7a1ecc70eb3429a0cf508472d83a050d984a1a`

---

## Original PR description

## Summary
- `actions/checkout` v4 → v6 (13 call sites across 9 workflows)
- `actions/setup-python` v5 → v6 (10 call sites across 7 workflows)
- `actions/cache` v4 → v5 (3 call sites across 2 workflows)
- `.github/dependabot.yml`: github-actions `open-pull-requests-limit` 3 → 10 (the prior cap was filled by #236/#237/#238 and blocked these from auto-surfacing)

Clears the remaining Node 20 deprecation warnings (cf. #236/#237/#238 which moved upload-artifact, download-artifact, and codecov-action). Deadlines per the runner annotation: **2026-06-02** Node 24 forced default; **2026-09-16** Node 20 removed.

All three target versions ship Node 24 and only require GitHub Actions Runner ≥ 2.327.1 (checkout@v6: ≥ 2.329.0). GitHub-hosted runners (`ubuntu-latest`, `windows-latest`) are well past these thresholds; no self-hosted runners in this repo.

## Test plan
- [ ] PR `test.yml` run green (auto-triggered because path filter includes `.github/workflows/test.yml`)
- [ ] `gh workflow run build-installer.yml --ref ci/bump-actions-node24` succeeds — exercises checkout@v6 + setup-python@v6 on Windows + Linux PyInstaller builds
- [ ] `gh workflow run docs.yml --ref ci/bump-actions-node24` succeeds — exercises checkout@v6 + setup-python@v6 + cache@v5
- [ ] After merge: pull next `test.yml` run annotations and confirm no `actions/checkout@v4`, `actions/setup-python@v5`, or `actions/cache@v4` deprecation lines. (`actions/github-script@<sha>` warnings will remain — those are transitive via `anthropics/claude-code-action@v1` / `googleapis/release-please-action@v4` and need an upstream fix.)
- [ ] First post-merge test run may take ~2–3 min extra to rebuild the pip cache once (setup-python v5→v6 architecture-key change). Subsequent runs normal.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

<!-- This is an auto-generated comment: release notes by coderabbit.ai -->

## Summary by CodeRabbit

## Chores
* Updated GitHub Actions to the latest stable versions across all continuous integration pipelines
* Increased maximum concurrent dependency update requests for enhanced development workflow

<!-- review_stack_entry_start -->

[![Review Change Stack](https://storage.googleapis.com/coderabbit_public_assets/review-stack-in-coderabbit-ui.svg)](https://app.coderabbit.ai/change-stack/derekthirstrup/BFS/pull/245)

<!-- review_stack_entry_end -->

<!-- end of auto-generated comment: release notes by coderabbit.ai -->

---

## Conversation

**@coderabbitai[bot]** (2026-05-14T16:14:23Z):

<!-- This is an auto-generated comment: summarize by coderabbit.ai -->
No actionable comments were generated in the recent review. 🎉

<details>
<summary>ℹ️ Recent review info</summary>

<details>
<summary>⚙️ Run configuration</summary>

**Configuration used**: Path: .coderabbit.yaml

**Review profile**: CHILL

**Plan**: Pro

**Run ID**: `aaf9270c-ac3f-4d01-8a77-51d1b66f7bd3`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between c6a6c5a7b98fcd5285737085a4da74c3a3f19876 and 6cdb2859cc640b83d0e5c4bb2ac9f4088bdaa55a.

</details>

<details>
<summary>📒 Files selected for processing (10)</summary>

* `.github/dependabot.yml`
* `.github/workflows/build-installer.yml`
* `.github/workflows/build-workflow-html.yml`
* `.github/workflows/claude.yml`
* `.github/workflows/docker-full.yml`
* `.github/workflows/docker.yml`
* `.github/workflows/docs.yml`
* `.github/workflows/release-please.yml`
* `.github/workflows/sync-deps.yml`
* `.github/workflows/test.yml`

</details>

</details>

---
<!-- walkthrough_start -->

## Walkthrough

This PR updates GitHub Actions versions across all CI/CD workflows, upgrading `actions/checkout` from v4 to v6, `actions/setup-python` from v5 to v6, and `actions/cache` from v4 to v5 in applicable workflows. Additionally, the Dependabot configuration increases the maximum concurrent open pull requests from 3 to 10.

## Changes

**GitHub Actions and Dependabot Configuration Updates**

|Layer / File(s)|Summary|
|---|---|
|**Dependabot open PR limit** <br> `.github/dependabot.yml`|Dependabot configuration updated to allow up to 10 simultaneous open pull requests instead of 3.|
|**Test and CI job workflows** <br> `.github/workflows/test.yml`|All test and CI jobs (lint, test-linux, test-windows, docs) upgraded to use `actions/checkout@v6` and `actions/setup-python@v6`.|
|**Build and documentation workflows** <br> `.github/workflows/build-installer.yml`, `build-workflow-html.yml`, `docs.yml`, `release-please.yml`, `sync-deps.yml`|Build and documentation workflows upgraded to use `actions/checkout@v6`, `actions/setup-python@v6`, and `actions/cache@v5` (where applicable), preserving all existing configuration such as cache keys and authenticated checkouts.|
|**Docker and utility workflows** <br> `.github/workflows/claude.yml`, `docker.yml`, `docker-full.yml`|Docker and auxiliary workflows upgraded to use `actions/checkout@v6` for repository checkout.|

## Estimated code review effort

🎯 1 (Trivial) | ⏱️ ~3 minutes

## Possibly related PRs

- [derekthirstrup/BFS#48](https://github.com/AllenCell/biofile-segmentation/pull/48): Both PRs modify `.github/workflows/claude.yml`'s checkout behavior—one adds an explicit `actions/checkout@v4` step, while this PR updates that workflow's `actions/checkout` from `v4` to `v6`.
- [derekthirstrup/BFS#110](https://github.com/AllenCell/biofile-segmentation/pull/110): This PR's updates to `.github/workflows/release-please.yml` (bumping action versions) relates to the retrieved PR's introduction of Release Please automation in the same workflow file.

<!-- walkthrough_end -->
<!-- pre_merge_checks_walkthrough_start -->

<details>
<summary>🚥 Pre-merge checks | ✅ 4 | ❌ 1</summary>

### ❌ Failed checks (1 inconclusive)

|     Check name    | Status         | Explanation                                                                                                                                                                                                                                                                             | Resolution                                                                                                                                                                                                                                                                        |
| :---------------: | :------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Description check | ❓ Inconclusive | The PR description provides a comprehensive summary of changes (specific action version bumps, workflow counts, and dependabot limit increase) and includes a detailed test plan with verification steps, but deviates significantly from the repository's required template structure. | Consider formatting the description to follow the repository template: add explicit 'Type of Change' checkboxes (CI/CD improvement), use a 'Changes Made' section, and move detailed testing steps to match template sections for improved consistency with repository standards. |

<details>
<summary>✅ Passed checks (4 passed)</summary>

|         Check name         | Status   | Explanation                                                                                                                                                      |
| :------------------------: | :------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|         Title check        | ✅ Passed | The title accurately reflects the main changes: bumping GitHub Actions (checkout, setup-python, cache) to Node 24-compatible versions across multiple workflows. |
|     Docstring Coverage     | ✅ Passed | No functions found in the changed files to evaluate docstring coverage. Skipping docstring coverage check.                                                       |
|     Linked Issues check    | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                                         |
| Out of Scope Changes check | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                                         |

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

**@codecov[bot]** (2026-05-14T16:19:45Z):

## [Codecov](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/245?dropdown=coverage&src=pr&el=h1&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) Report
:white_check_mark: All modified and coverable lines are covered by tests.

[![Impacted file tree graph](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/245/graphs/tree.svg?width=650&height=150&src=pr&token=SLXZGWKD1P&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup)](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/245?src=pr&el=tree&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup)

```diff
@@            Coverage Diff             @@
##             main     #245      +/-   ##
==========================================
+ Coverage   41.38%   47.11%   +5.72%     
==========================================
  Files         103      115      +12     
  Lines       33596    37668    +4072     
==========================================
+ Hits        13904    17747    +3843     
- Misses      19692    19921     +229     
```

| [Flag](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/245/flags?src=pr&el=flags&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) | Coverage Δ | |
|---|---|---|
| [unittests](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/245/flags?src=pr&el=flag&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) | `47.11% <ø> (+5.72%)` | :arrow_up: |

Flags with carried forward coverage won't be shown. [Click here](https://docs.codecov.io/docs/carryforward-flags?utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup#carryforward-flags-in-the-pull-request-comment) to find out more.
[see 19 files with indirect coverage changes](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/245/indirect-changes?src=pr&el=tree-more&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup)
<details><summary> :rocket: New features to boost your workflow: </summary>

- :snowflake: [Test Analytics](https://docs.codecov.com/docs/test-analytics): Detect flaky tests, report on failures, and find test suite problems.
</details>

## Synced from personal-fork PR

- **Source PR:** https://github.com/AllenCell/biofile-segmentation/pull/259
- **Original author:** @derekthirstrup
- **Merged at:** 2026-05-15T01:56:55Z
- **Merge commit:** `a2cca56409132e1f9d0c74336c479b0b3466cb6b`

---

## Original PR description

## Summary

Two papercuts surfaced by an embarrassment-audit pass before the AllenCell bootstrap. Neither is security-sensitive — both would just be visible-but-confusing to anyone landing on the repo (especially under the AllenCell namespace once mirrored).

## Findings + fixes

### 1. Personal Windows path in test docs

`docs/testing/running-tests.md:24` had a literal
```
rootdir: C:\Users\derek\bfs2_refactor
```
in the example pytest output — captured from a personal dev machine, plus the old repo name `bfs2_refactor`. Replaced with a generic `/path/to/bfs`.

### 2. Issue template never customized

`.github/ISSUE_TEMPLATE/config.yml` was still the GitHub Issue Forms template default, with four problems:

- Three URLs referenced `YOUR_USERNAME/bfs2_refactor` — both the placeholder and the old repo name. Updated to `derekthirstrup/BFS` (the URL rewriter handles the AllenCell translation at sync time, so derekthirstrup-flavored URLs are correct in source).
- "Question or Discussion" link pointed at `github.com/.../discussions`, but GitHub Discussions is **not** enabled on the repo (`gh api repos/derekthirstrup/BFS --jq .has_discussions` → `false`). Dropped the entry entirely.
- Documentation link pointed at `https://bfs2.readthedocs.io/` — we don't publish to ReadTheDocs; docs live on GitHub Pages at `allencell.github.io/biofile-segmentation/`. Repointed.
- Testing guide pointed at `/main/TESTING.md` (repo root), but the file is at `docs/TESTING.md`. Repointed.

## Audit context

Full scan of 255 PRs + 555 main commits + 482 mirror-bound files found 0 leaked secrets, 0 profanity, 0 personal emails, 0 frustration/rant language, 0 external (non-bot, non-Derek) contributors. These were the only two real findings worth surfacing pre-mirror.

## Test plan

- [x] `docs/testing/running-tests.md` — verified the replacement is generic and the surrounding example still reads sensibly.
- [x] `.github/ISSUE_TEMPLATE/config.yml` — verified all referenced files exist (`docs/BFS2_Parameter_Guide.md`, `docs/TESTING.md`) and the Pages URL is the correct one (gets rewritten to `allencell.github.io/biofile-segmentation/` by the sync rewriter).
- [ ] CI: CodeRabbit only (paths excluded from `test.yml`).
- [ ] After merge: visit `https://github.com/AllenCell/biofile-segmentation/issues/new/choose` and confirm the three contact links resolve.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

<!-- This is an auto-generated comment: release notes by coderabbit.ai -->

## Summary by CodeRabbit

* **Documentation**
  * Updated sample code examples in testing documentation.

* **Chores**
  * Refreshed GitHub issue template configuration with updated resource links.

<!-- review_stack_entry_start -->

[![Review Change Stack](https://storage.googleapis.com/coderabbit_public_assets/review-stack-in-coderabbit-ui.svg)](https://app.coderabbit.ai/change-stack/derekthirstrup/BFS/pull/259)

<!-- review_stack_entry_end -->

<!-- end of auto-generated comment: release notes by coderabbit.ai -->

---

## Conversation

**@coderabbitai[bot]** (2026-05-15T01:55:57Z):

<!-- This is an auto-generated comment: summarize by coderabbit.ai -->
No actionable comments were generated in the recent review. 🎉

<details>
<summary>ℹ️ Recent review info</summary>

<details>
<summary>⚙️ Run configuration</summary>

**Configuration used**: Path: .coderabbit.yaml

**Review profile**: CHILL

**Plan**: Pro

**Run ID**: `70319157-dd7e-4b05-8fcd-40e798a8adb3`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between 43c0301f9ebc403d6f2e79f1c04ee693eb6aa477 and 2db6dc6b09d9c15bb83d93d6376ac9a1d5ef0ce2.

</details>

<details>
<summary>📒 Files selected for processing (2)</summary>

* `.github/ISSUE_TEMPLATE/config.yml`
* `docs/testing/running-tests.md`

</details>

</details>

---
<!-- walkthrough_start -->

## Walkthrough

This PR updates GitHub issue template contact links with corrected URLs and normalizes a pytest example path in test documentation from a machine-specific Windows path to a generic placeholder.

## Changes

**Documentation and Configuration Updates**

|Layer / File(s)|Summary|
|---|---|
|**Issue template contact links** <br> `.github/ISSUE_TEMPLATE/config.yml`|`contact_links` entries are updated with new URLs for Documentation, BFS2 Parameter Guide, and Testing Guide; placeholder links are removed.|
|**Test documentation example path** <br> `docs/testing/running-tests.md`|Pytest example output updates `rootdir` from a Windows-specific path to a generic placeholder path for broader applicability.|

## Estimated code review effort

🎯 1 (Trivial) | ⏱️ ~3 minutes

<!-- walkthrough_end -->
<!-- pre_merge_checks_walkthrough_start -->

<details>
<summary>🚥 Pre-merge checks | ✅ 5</summary>

<details>
<summary>✅ Passed checks (5 passed)</summary>

|         Check name         | Status   | Explanation                                                                                                                                            |
| :------------------------: | :------- | :----------------------------------------------------------------------------------------------------------------------------------------------------- |
|         Title check        | ✅ Passed | The title accurately describes the main changes: removing a personal dev-machine path from docs and fixing the issue template config before mirroring. |
|      Description check     | ✅ Passed | The description provides clear context, detailed findings, fixes, audit scope, and a test plan—exceeding template requirements for a chore PR.         |
|     Docstring Coverage     | ✅ Passed | No functions found in the changed files to evaluate docstring coverage. Skipping docstring coverage check.                                             |
|     Linked Issues check    | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                               |
| Out of Scope Changes check | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                               |

</details>

<sub>✏️ Tip: You can configure your own custom pre-merge checks in the settings.</sub>

</details>

<!-- pre_merge_checks_walkthrough_end -->
<!-- tips_start -->

---




<sub>Comment `@coderabbitai help` to get the list of available commands and usage tips.</sub>

<!-- tips_end -->
<!-- internal state start -->


<!-- DwQgtGAEAqAWCWBnSTIEMB26CuAXA9mAOYCmGJATmriQCaQDG+Ats2bgFyQAOFk+AIwBWJBrngA3EsgEBPRvlqU0AgfFwA6NPEgQAfACgjoCEYDEZyAAUASpETZWaCrKPR1AGxJcGsfBW97BgpsAUglCTBmNF94ch5qWEgAakgBCnwAazIURAcSSBpmbg9qAoESADN/AuZ4Cgy+SAMAOUcKii4AJgBWAE5IZoBVGwAZLlhcXG5EDgB6OaJ1WFCNJmY5pQDM3AQKRFwQ7jmAIQAxAGU57mwPDznegeHESi4tkh29g6PBgwv8bAUBjlKgYXw+PwBOYMLyYbDcMAVaoBMBoO5kYF3KL1RqQQBJhDBnKRcGlQeDINE4r8LrhqNhZvxuDlmgBhAJlejUboABi6ADYwNyemAAIw9aDckUcHo9DgAFj5AC0jBdHNEXPxKoxYJhSMhMPQqOJ8Bg0d4DFBoAB3fCQDAmsAvBiA9TyQA4BNw0EygXhALgEkEq8AAHtJwkgmFIAvRaC6MER0Fg0NhaOo0lUagnIABBdEYFkkO4UnH+ADcKAwNAwSnoBEgAWY+CkCgwlXpcSIABoeJRECa0V3/PZaV461VKBjQxIkPABCPawFuLap4h1P5EBoLZAzsHIFLwvgGIg5jQDu25iEMBh22AT7h18x6IAUAlHJRidHQkA86mUHm7+z7v4AOpxLQ+BWsgnq7Am9D4B4hokIudpoGwkAABQAAYZPguApp0kAshwAA6QwvPshHvJkhECJUiBdAA+gElQxAQFDoQAlOWkAkEGyElAU3CyLe/B4DcJJWssH6kOQFDwAwkDodciTHvgczUYg6EblA25BpAXRcBoSy7KEcwAJIXBcQwAKJ0dAlkALJWKMWa2dCJqBkQGiyMwv7Ps6BwsPAABe767AUShMbcJImXk2AFGc/jMMgTAtvARAcAYgxQEM3C0ByhSwAEBQjKMyC7NQo6VOOYLvuhACaADyIx0UMFyWTYLRZnZlmqTR9GMcx/joYUtroRRuz1N88KnJcQ2ofa4hxvlBSILIYI3vAKHFaOVoyTQfDiYW0TcMN2a5vmdxsRumWQDYJANlINawAUABEACKsWnia/B8AAIuG9Iriaz2fnEmRpgwSYvJAADi6gABKhJAf2IH5gMYMgqDzVxpqzu+yL5agC74Fdug3Qh+BxDQ0YHo47DUPAX1fhgYOVBkzBk2gtBwCQP0HsgGFqV0GjsrQoWgYeGgM+xJ2hTD8OI1YaB6vY35oaN46fBNhzwgZyyrAz01XOxJNQLdi6UyFT2FNIC3xkQ2DwEoIPMwGbPyXMlIYHMtkXNAJktNDGgPkNtajXz3uWb7/uB8HG4GFmyapslNBBpwm4XBDWD4FqvQ9NYNiIF2Mp557CisOohfQZAcoABxdEWDT+IiAJVgG8BeMg1TYK33KfiQaDZPQToBHeXa97w2eYK6Y9/r2pq/nd2geJXves/Shz0ya56YCSpRxtgSskF2BqQL33F7fPdoOgI2FzPaGBgD9GvNocM54GuGgwE9UO4DaKBFMgK044lr8AwB4eQgYqztmQA4CgTFgT0F4CQbEjcKBx2gDbHge90pQAAGqUHgIGd84sjy3jPBeK8cYbw23vPQbivERwixgWQFcs55DiSgrLKSBC5KQVgJpSA+CZJEPgpVAI1V6CBg7lxIMSASSoRIYbeiisqBsD2nRaGDslBB1oF2RRPs/YBx0RxE+itlZbVQEwBoogST4wCDtdQ7YBEshMlwbiMJkx4zdiyRQJAbAqDUCSW8iAyyLgOFESgpAKRwjRNqUQYNs4gKQPkI85ArTQj8PgKGnoomvkvHQOO+hjDgCgGQGCWokwEGIGQZQVMy5sArFwXg/BhA2MkKGOQCgtgBPUFoHQRSTCWgQBjfUiZ37VOknldYDTOB1jQFaewapnDyE6UwbpqhenaF0GAQwxTTAGF1kZAQplzJWRsvZRyzlurJXcp5by6VnqPIMBYbMJkJm1PfA4JwGpEm+F1NINwVtYa4ARmEZJsVrbFFKDQZs7kr4LPhLlE8ID0LJ2YnRJmmR1LY1ftILgqZ6yNlDLLJBU4AQQVKMCPwcFKCQDdO9G2DMs6/X+nkJl/oT5unWEgp66N2n7mdDMzeGB/SYsrifBclLiVWzdLzQVdNjQiq7G6c4Fx64qOQiQPaMMtEkF9MfVuboMGnkWpox2ernZYsgBwpIiK8qmjYKM+gxUIIUwrO2GWVtVX1xXDCiV5MBUQUSOuIw5hLA5j2sK0qtpZZKBhM4KNmoZGLgoHUwcNxZyyRxY4gFm4WgmgKHNW03EU1U2uKEL8ck1kFHYDmjGWBxrIFqp1UYbcvCXSMKMOIoY/lxjoFwZIco5hgAAOxGEsqeaIdTq2jinCQBZVRkSzLsnQeAjgDCPOekYCAYAjCKLIXGc83dKFEGoQcWhDynkvKzG87hRpPlLJ+VqXteojDZSRZbZaDD+KCUwW6EtNj3wAmmH6ewV5uBMhJFSMOh5jyMsPRQ68wSdFDVWTqOMHrZaID8FaLAmF8DYVwkNPhrsWDyQIsRUiiByIayor1BiVQBqsROgpPhykerqTjmG06kbFXRpAXG0oRomXIESSW/waa+AZsrdm8Qub83kDjl28gSV0OkFoAOkUw6RTjsnVM3xs74Dzq4pUJdXBRhgQ3U8i0Oy9mlNbokyphA736dYOwLgVAFlfPVCs+Q1aqAbM0FsgZJSv6oFQJgHAVSXPTpYDMt4Wql7vhnbOA8YNvPLLmX2mQfnfEBcCX07ZuyADaABvZ6oJSAmVoM9DgFX/l0TlJKSoDAADMJARQjr5LQGrHZnp8Nq89Q5KxjlmQstZWyDknIuRualO5Hhnp9YOM4XAymSC1da31spa3asim5Etx9shBuopNLSMQGLQbYvYDJUM+NZU0yFYq/VdLvXWATWo2lZqlDPc5ca22OrzUcoCJAO1dSbV2mM5iyALq0In1lrBRBUrqVbEtfqYHhKHpdjiB4lMi0SUyUHPSj6irvpI1ZWjf013ZCXUW89atJwPBpZ8VC7irpBuM6tM9AAvh2crlWSDVcG/zuitBKgjpFH0GuvISA9Fa3KWnA26v7vg0QI9l4kM0J0bT5bqadscC6HKLbVY9cG4O98o7dXuYCtphWYVgBMAmQPQlnPBf0HGEiBkk9oFlE1TfqMMpmqoknw4R+oQ0JBoghRhRSux2NqSGnEA4/dykgNJQzekkBgJVjAkG3YNO+v08ZwwTIzO+KyNwBb56HPucAF07PY2T0595976DTPc+ERL7dksGdS0XxZ5usvK1WXlnpQX+m2cGfU9QdFHaIAY3OoBtA6I65JEUgwE+ui0AEN1hgfIBDcj6LQPoDAxSqBrq1w/5++Sta6zEPoaARS0B6FUbkwJ66r4n9MqfM+59GYX3RMpRWa+oWSCdEbAFApAdEvg8Ss+y+gBBgpWGUkAz0SAtgDOaWdAzOMyVgWSVMtWAYaILwHYiByBiA9UkYMkPWZAeBTEy8R8xBJCr8cYPikYh8JkFYlA88NIZQeBpWPOxB1a/igWgEGQNAVgFA7guAXg1BBBdBgwz02GAIcEaBRetg0htBRBchKYtANg3ccqNIMkcYiALIT0ReeB2sshSBWhOhGAEhXgxh8SZhIQFhz0Vhuh0gwQ8A3Aiq9hphXA5hGhSBmKdA0UKS+heBjyARleaABwPhmQt0DgHgd4eBxWiBgwCBgwGRSBUBReLQmq4RthBQ2RmQi2qRGR8htIuA9IjhsUARmRz0Jae8wq+RVs4gkhBQMQzo964C7eKMMkFQpUVspcL6eKo490HqaAs8AE7ekQ0QsQ8QJGrMZGJCVcgYsieOVs4KBQRQr4MKs28YSIGYdQqCTiJRmRchDYSg4RVozgJ6pxZxFWogbkqUgI62XANBhBpRch/gqUcQaIsRuRbA4RrRUhpRfBmR6R9xRRAJrxSBT8vRnhJORRdxdRy2lRiA1RFhdRDRmATRXAz0VuSg8JXhTKPAGQU4hJjAsIfAyc58eiHeXgkiIE0CXYqx0gx8icJIKM+ATIBqnI1sbueSj47iJAq6eOd0OxBQAQAAjg7PWOwJ3IOBMb4BmLYBoMiWURcTCc9NcRQLcbUWUQEHsS8WoR8WcUgd8UsPPP8XkXiYSR4cSUDKCfqRCXUVCTabCXzIwfGMwcoKQOqXIaiVUX4U4fqXIdiaaIquEfmgGN3GICJgGC3PQFSLLMMYydIrWCQOHh4AfDCgwQYfGBGL6SQJ/BcJkJ4dwB6nmR6oWVQFEkUWqaGUgQEL2NmZGXicIarFWYYQmXwLLK2GCHxkWGyusXdCdIgPTIgJUPICmUSrWVsQVNIMjg2Z8UgZqVcTce2P6eaTJJaX8SYZkNCeEV2UQOiU6aUS6WUW6YCXicpoPJACER9HEqYY2eUXSOicGTUSufUUGHkriUgbEfYGWRBu+BUBDPSAUPaJau+JsYAsAl3K3PjI2jwLcL+NKcTsuWac9GuXiTqXqV+Rab8R4NadeYEaDMETFNIFmHkNIIgDMlupkWCRkReXIVeVqfVHgEmhnNyQUMYf8qpg4S+YGe+YUCGV+eGX+c9ABYgEBUyPQKBZDBBbaEEUmRRbBcDvBZIoOEhTcIWGhTbBhfcdhUgbhZuS+QRVafuYeXicBvVJUFxUyLxdllRS8HkHRaCYgdXpEaUAcLYHCfaW2UgXyLvnyCKGfgfq1n0JUDXHKJzD0AwCOpUI/nyBDLLnyCOmgCQPvmgO1gILLnQFFV0CKF0NyNyHyNyLQNfl0Pfq1jXCQK1mgF0COn0HcVET5TYAUeETVX0AIE1nyD0HtvfgIGgJUJFXyPfj0GgD0KZjvnyJUJ1k1k1o1ZUGlTXIlV0D1TXCOq1mLmlZUKVVfhVSQH0LyFulznXiAWARAUUbPgASFhAFFvgHRJ6OBUvhUSQK9StnAeVt5bgIrOBbQFmLgLdPPhgXFuoD4t3LgLVtyGdUAfdU5k9QpR9TQP/q3HdVAMwAwNwJAadufB9aml9fwV6CoO3HWqqObuERYJYD4uwanCOgxi2VIGAF+OkMsmAI7IRBgHZF6H7isNEA/CLCoCOJ6EXofNcBkDGGIEhChKhNyYqmiN0eDhMYgEyAwIQlmpGGjBxLWDOdYlLTTSnLgCOiDKzRqOau6kQhQKhIgBxL2CAjuZMNbo9iSSfE7nxElJFhUKOLig9BoJzZzVTfhLjXTXRDKZQLIGACQpzWcFqlAU6vYP3ECN/EHbTUbQ7iDgiFUh+k7Qqi7a3DOm7dIvjMrarere+CzVQC4HMJrUygaogEAvmSgCzs7V9GHZ9OjFXAoeJItAEF4OHhWGBuWVqoiNEe+PbI7JgMCAZfIZQJGIDa/AIHgEyskbXrDRPpjdjTSanKjfQPoEAA== -->

<!-- internal state end -->

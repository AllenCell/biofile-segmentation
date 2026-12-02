# PR process: before submitting, PR body, before merging

Loaded by Claude Code when working on files under this directory. Moved verbatim from the
root `CLAUDE.md` (which keeps a one-line index of every section here). Same rules apply:
add a lesson here when Claude gets something wrong in this area.

## Before Submitting
```bash
# Use slash commands (recommended)
/verify        # Tests, linting, type checking
/verify-app    # Actually use the Streamlit app (if UI changes)

# Or manually
pytest -m "not slow and not gpu"  # Must pass
ruff check --fix bfs2/ tests/     # Must pass
mypy bfs2/                        # Must pass
git status                        # Check for unintended changes

# CodeRabbit CLI — REQUIRED first-pass review of local changes BEFORE pushing
coderabbit review --committed --base origin/main   # plain text is the default
coderabbit review --agent                          # structured output (best for Claude)
```

**Flags (CLI v0.8.x):** there is no `--plain` — plain text is the default and passing
it errors out. Review scope is explicit: `--committed` (committed changes only),
`--uncommitted` (staged + tracked edits), `--include-untracked`. Always pass
`--base origin/main`, not `main` — a stale local `main` silently changes what gets
reviewed (the CLI warns "local main differs, using origin/main"). `--agent` must
follow the `review` subcommand. `coderabbit update` self-updates; check the current
release with `curl -s https://cli.coderabbit.ai/releases/latest/VERSION`.
- **`coderabbit usage` reports the quota WITHOUT spending a review** — the local
  equivalent of `@coderabbitai rate limit`, and the right way to check before a batch
  of pushes. It prints remaining included reviews, the window, and the billing period.
- New in 0.8.x: `--deep` (full PR review policy), `--base-commit <sha>`, `--dir <path>`
  (scope to a subtree), `--remote <owner/repo>` + `--source-branch` (review on the
  server with no local checkout), `--use-credits` (spend usage credits past the
  included limit), and a `findings` subcommand that re-prints the previous review
  without re-running it.
- **A `WebSocket closed` / "Connection failed" error was transient in the one session
  it was observed — retry once, and give the retry minutes, but do not assume every
  such error clears.** Hit three times in that session (twice on 0.7.6, once on 0.8.1
  with `--agent`) with the full allowance available and the seat assigned; the next
  plain `review --committed --base origin/main` returned `Review completed / No
  findings`. It is neither a review result nor a quota refusal. Two traps: the
  successful run took **over two minutes just to connect**, so a 120 s timeout reads as
  a hang and kills a review that would have passed — run it in the background instead;
  and **`coderabbit usage` / `auth status` succeed even while review fails** (plain
  HTTPS versus the review WebSocket), so a healthy `usage` does not prove a review will
  run. If retries keep failing it may be a real outage or a local network problem, not
  this pattern — stop retrying and say in the PR that the local pass did not run rather
  than implying it came back clean. (One session, 2026-09-25; n=4 attempts.)

**Run the CodeRabbit CLI as the first review pass, before you push.** The GitHub
CodeRabbit bot now **rate-limits code PRs** (free tier: a handful of reviews then a
~30-min cooldown; it posts a "rate limited by coderabbit.ai" comment while the
PR's `CodeRabbit` check can still misleadingly read "Review completed"). Running
`coderabbit review` locally (CLI is at `~/.local/bin/coderabbit`, `auth` once)
catches and lets you fix issues up front, so the eventual GitHub review is clean
and you burn fewer of the limited GitHub reviews. The CLI pass does **not**
replace the GitHub review gate (see Before Merging) — it precedes it.

## PR Body — fill the template's sections, or CodeRabbit flags the description
`.github/pull_request_template.md` has 16 sections. `gh pr create --body` does **not**
apply it, so a hand-written body silently skips it and CodeRabbit's **Description check**
warns "omits most sections required by the repository template" (advisory, non-blocking —
seen on #769 and #770). Practice is split today: #767 and #756 follow the template, #758
and #747 are free prose.

**Always fill these five**, which is what the check looks for:
`## Description`, `## Related Issues` (write "None" rather than deleting the heading),
`## Type of Change`, `## Changes Made`, `## Testing` (paste the real pytest tail).
Add `## Performance Impact` and `## Backward Compatibility` when the change touches a
processing path or a public signature; drop `## Screenshots` and the reviewer block when
they do not apply.

**Two template checkboxes are stale — do NOT follow them:**
- *"Ran formatting: `black bfs2/ tests/`"* — **ruff is the formatter.** black is not a
  declared dependency and appears in no CI job or pre-commit hook (`.pre-commit-config.yaml`
  pins `ruff` + `ruff-format`); the PostToolUse hook runs `ruff format` on Python files
  edited via `Edit`/`Write`. Stale black instructions do still sit in the repo -- this
  checkbox and `docs/testing/ci-cd.md` (3 places, and they name a `BFS/` tree that no
  longer exists) -- so treat any black command you find as stale, not as a second option.
- *"CHANGELOG.md updated"* — there is no root `CHANGELOG.md`; `docs/CHANGELOG.md` is
  **generated by release-please** from commit messages. Hand-editing it conflicts with the
  release PR. Write the user-visible change in the commit message instead.

## Before Merging (CRITICAL)
**Never merge a PR with open CodeRabbit comments or failing CI checks.**

Before calling `gh pr merge`, verify:
1. **CI is green**: `gh pr checks <PR#>` — every blocking check (Lint, Test (Linux), Test (Windows), Docs Build, Codecov) must pass. The `build-and-push` docker job is non-blocking; everything else is.
2. **CodeRabbit feedback resolved**: `gh api repos/<owner>/<repo>/pulls/<PR#>/comments` and read every inline comment from `coderabbitai[bot]`. Each one must be either:
   - Fixed in code with the fix pushed to the PR branch, or
   - Explicitly dismissed with a reply explaining why it doesn't apply (e.g., false positive, out of scope).
3. **Re-check CI** after pushing fixes — pushing new commits restarts the checks.

**CodeRabbit rate limit (CRITICAL):** never merge on a rate-limited skip. When the GitHub bot is rate-limited it posts a `rate limited by coderabbit.ai` comment ("more reviews available in N minutes") **yet the `CodeRabbit` check may still show "pass / Review completed"** — that review did NOT run. Before merging, confirm a *genuine* review: a CodeRabbit **walkthrough/summary** comment AND **no** rate-limit notice on that PR (`gh api repos/<owner>/<repo>/issues/<PR#>/comments` → grep for `rate limited by coderabbit`). If rate-limited, wait out the stated window, re-request with a `@coderabbitai review` PR comment, and only merge after the genuine review lands. The local `coderabbit review` CLI pass (above) is the *first* gate; the genuine GitHub review is still *required* to merge.

- **The rate-limit notice lives in an EDITED-IN-PLACE comment — grep the current body, never the timeline.** CodeRabbit reuses one summary comment (the earliest `coderabbitai[bot]` issue comment) and rewrites it: while throttled its body holds "Review limit reached"; once a real review lands, the *same* comment is overwritten with the walkthrough and the warning vanishes from history (`created_at` stays put, `updated_at` jumps). So "I saw a rate-limit comment earlier" and "there is no rate-limit comment now" are both weak evidence. Test the live body:
  ```bash
  gh api --paginate repos/derekthirstrup/BFS/issues/<PR#>/comments \
    --jq '.[] | select(.user.login == "coderabbitai[bot]") | "created=\(.created_at) updated=\(.updated_at) ratelimited=\(.body | test("Review limit reached|rate limited by coderabbit"))"' \
    | head -n 1 | grep . || echo "NO CodeRabbit summary comment - this PR has not been reviewed"
  ```
  Select the bot's comment, never `.[0]`: the first comment is often someone else's (on Dependabot
  PRs it is Dependabot's), and reading it reports `ratelimited=false` for a PR CodeRabbit never
  reviewed.
  `ratelimited=false` **plus** a bot reply carrying `<review_comment_addressed>` on each thread is the real all-clear. `gh pr checks` reading "pass / Review completed" proves nothing either way. (PR #592, 2026-08-04.)
- **Incremental auto-review is paused after 1 commit — request the review by hand.** The throttling is *per-developer PR reviews per hour*, and every push to an open PR spent one, so a branch with a dozen fix commits burned a dozen reviews and starved every other PR. `.coderabbit.yaml` now sets `reviews.auto_review.auto_pause_after_reviewed_commits: 1`: CodeRabbit reviews a PR when it opens, then stops reviewing subsequent pushes. **Follow-up pushes getting no review is the expected behavior, not a rate-limit symptom** — don't "fix" it by re-pushing. **Do not send `@coderabbitai review` after pushing fixes** — see the next bullet for how fix commits are verified instead. `@coderabbitai review` is for a PR whose opening review never ran (rate-limited, or cancelled by a push), not for re-reviewing fixes. `ignore_title_keywords` also skips release-please (`chore(main): release`), Dependabot (`deps(deps)`, `deps-dev(deps-dev)`) and WIP titles.
- **CLI reviews do not consume the PR review quota, but the CLI has its own.** CodeRabbit meters each surface separately (PR / IDE / CLI / chat), so `coderabbit review` never eats a *GitHub* review — that is why the local pass belongs before every push. It is **not** unlimited, though: the CLI carries its own included-review budget (0.8.1 reports **5 of 5** on a **rolling 1-hour** window, per `coderabbit usage`) and refuses with `✗ Review limit reached / You've used all 5 included reviews currently available` once spent. Budget it across a session — a batch of PRs can exhaust it and leave a later push with no local pass. When it does, say so in the PR rather than presenting it as reviewed; the GitHub review is still the merge gate.
- **ONE GitHub review per PR — fix commits are verified by the CLI, not by a second GitHub review.** The GitHub review is the one CodeRabbit runs when the PR opens. After you push fixes for its findings, verify ONLY the new commits locally, scoped to what GitHub has not seen: `coderabbit review --committed --base-commit <sha GitHub last reviewed>` (the CLI has its own quota, so this costs no PR review). Then reply on each thread with the fixing SHA and let the bot acknowledge. A second GitHub review is warranted only for a substantial rework — not for routine fixes. *Why this is a rule:* the old merge gate said the newest bot review "must name the current head", which forced a fresh GitHub review after every fix push and silently defeated `auto_pause_after_reviewed_commits: 1`. The CodeRabbit dashboard (2026-09-25) showed the cost: incremental review events matched manual `@coderabbitai review` comments exactly (#765: 5 and 5, #766: 3 and 3; PRs with none had exactly one event), **84% of review events were on PRs reviewed more than once**, 56 events across 25 PRs, and the adaptive refill fell 5 → 4 → 3 reviews/hour over a week — until #774 was blocked with "included plan limit reached" on its last commit.
- **The refill rate is adaptive, not a fixed number — and it moves daily.** Observed 5 → 4 → 3 → 4 → 3 reviews/hour between 2026-09-19 and 09-25, each drop following a heavy day. Do not assume the plan tier from memory: the CLI's `coderabbit auth status` and every PR walkthrough this period report `Plan: Essentials` for org `derekthirstrup`, while the dashboard shows usage-based reviews enabled behind a monthly spend cap — check the dashboard (Review capacity) before reasoning about limits. Under the Fair Usage Limits Policy, a developer whose recent PR review volume hits the 95th percentile among CodeRabbit users gets quota refilled *gradually* rather than at the plan's normal rate — which is why the wait reads "31 minutes" / "37 minutes" instead of a clean hourly reset. Waiting out the window works; so does enabling usage-based reviews in Billing ($0.25/file past the plan limit), which is an org-admin billing decision, not a config change.
- **When throttled, check the quota with `@coderabbitai rate limit` — never probe with `@coderabbitai review`.** `@coderabbitai rate limit` (or `@coderabbitai reviews remaining?`) reports remaining capacity **without** starting a review, so it costs nothing and cannot extend the throttle. `@coderabbitai review` is the opposite: sent while still limited it is *rejected* and the bot rewrites the summary comment with a longer countdown. Ask for the quota, and only send `review` once capacity is reported available.
  *Documented behaviour* (docs.coderabbit.ai/management/plans): limits are per developer on a **rolling hourly window**, not a top-of-hour reset — capacity returns as earlier reviews age out. Pro is 5 PR reviews/hour; the Fair Usage Limits Policy spaces reviews out further for developers at the 95th percentile of recent volume. A rate-limited PR gets a **passing** "Review rate limited" check by design, so it never blocks merging on a protected branch — which is exactly why a green CodeRabbit check proves nothing (see above).
  *Observed on PR #641 (2026-08-10), not documented — treat as anecdote, not contract*: a rejected `review` request bumped the stated countdown **29 → 57 minutes**; a retry **+18 min past** the stated window was still rejected while **~+41 min past** was accepted; and the summary comment's body is only rewritten when CodeRabbit *acts*, so once throttled it sits frozen at the last countdown and is **stale, not evidence** of the current state. These are why guessing from the countdown is unreliable — and why the quota check above replaces the guess entirely.
  If the quota check reports capacity and `review` is still refused, stop retrying and raise it with the user: the remedies are waiting or an org admin enabling usage-based reviews ($0.25/file), and re-requesting is neither.
- **Force-pushing a rebase costs a full re-review — don't rebase a PR that's only waiting on CodeRabbit.** Rewritten SHAs break GitHub's incremental comparison, so the bot posts "GitHub couldn't provide a complete incremental comparison … performing a full review instead" and re-reviews every file from scratch — slower, and it spends another review against the same quota that may already be throttling you. Rebase to resolve a real conflict or to pick up required main commits; if the branch is `MERGEABLE`/`CLEAN` and you're just waiting on review, leave the SHAs alone. Corollary: after any force-push, re-verify the review with the live-body check above — prior `✅ Addressed in commit <sha>` markers now point at SHAs that no longer exist.
- **Pushing while a review is in flight cancels it — `@coderabbitai review` then reports "Action not completed / Head commit changed" and NOTHING is reviewed.** Land your fixes, wait for the push to settle, and only then request the review; if you push again, request it again. Verify which commit was actually reviewed rather than trusting the green check: `gh api repos/<owner>/<repo>/pulls/<PR#>/reviews --jq '.[] | select(.user.login=="coderabbitai[bot]") | "\(.submitted_at) \(.state) on \(.commit_id[0:8])"'` — the newest entry must name the head that was **genuinely** reviewed (a pause or rate-limit acknowledgement arrives as an empty-body review and is not one). Commits pushed after that are covered by the scoped CLI pass above, not by requesting another GitHub review.
- **Expect several rounds on one thread, each narrower than the last.** On #742 the bot re-raised the same defect class four times as the fix tightened (custom identifier excluded from features -> also guard `normalize()` -> also guard `impute_missing()` -> also guard when feature selection later drops the column). Each round was a real hole. Read the new comment as a *different* case, not a repeat, before replying "already fixed".

Skipping this is how a PR ends up with an unfixed bug shipped to main and a follow-up "fix(...): address CodeRabbit findings from #N" PR. Don't do this. If the user says "merge it", check the above first; if anything is open, surface it and ask.

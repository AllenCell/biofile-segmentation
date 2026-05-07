# commit-push-pr

Commit changes, push to remote, and create a pull request.

---

## Current Git Status

Here's the current git status:
```
`git status`
```

Here's the current branch:
```
`git branch --show-current`
```

Here are recent commits (to understand commit style):
```
`git log --oneline -10`
```

Here are the uncommitted changes:
```
`git diff HEAD`
```

---

## Your Task

Based on the above information:

1. **Stage and commit the changes**
   - Use `git add` to stage relevant files
   - Create a commit message following conventional commits:
     - Format: `<type>(<scope>): <description>`
     - Types: feat, fix, docs, refactor, test, chore
     - Scopes: preprocessing, segmentation, tracking, features, api, cli, ui
   - Keep message concise (1-2 sentences), focus on "why" not "what"
   - Use HEREDOC for the commit message
   - Always include: `Co-Authored-By: Claude Sonnet 4.5 <noreply@anthropic.com>`

2. **Push to remote**
   - Use `git push` or `git push -u origin <branch>` if branch not tracking remote

3. **Create pull request**
   - Use `gh pr create` with title and body
   - Title matches commit message format
   - Body format:
     ```
     ## Summary
     - [Bullet points explaining changes and why]

     ## Test plan
     - [ ] Tests pass: `pytest -m "not slow and not gpu"`
     - [ ] Linting passes: `ruff check --fix bfs2/ tests/`
     - [ ] Type checking passes: `mypy bfs2/`

     🤖 Generated with [Claude Code](https://claude.com/claude-code)
     ```
   - Use HEREDOC for PR body
   - Base branch: `main` (unless user specifies otherwise)

4. **Return the PR URL** to the user

---

## Example Commands

```bash
# Stage and commit
git add .
git commit -m "$(cat <<'EOF'
feat(ui): add export functionality to metrics page

Co-Authored-By: Claude Sonnet 4.5 <noreply@anthropic.com>
EOF
)"

# Push
git push

# Create PR
gh pr create --title "feat(ui): add export functionality to metrics page" --body "$(cat <<'EOF'
## Summary
- Added CSV export button to metrics dashboard
- Implemented download handler for processed data

## Test plan
- [ ] Tests pass: `pytest -m "not slow and not gpu"`
- [ ] Linting passes: `ruff check --fix bfs2/ tests/`
- [ ] Type checking passes: `mypy bfs2/`

🤖 Generated with [Claude Code](https://claude.com/claude-code)
EOF
)"
```

---

## Rules

- **NEVER** commit files with secrets (.env, credentials.json, etc.)
- **NEVER** use `--no-verify` or skip hooks
- **NEVER** use `git commit --amend` (always create new commits)
- **NEVER** force push to main/master
- If there are no changes to commit, tell the user and stop
- Run git commands sequentially (add → commit → push → PR)

# Claude Code Workflow Guide

This guide explains when and how to use each slash command, and the recommended order for different development scenarios.

---

## Quick Reference

| Command | Purpose | When to Use |
|---------|---------|-------------|
| `/verify` | Static checks (tests, lint, types) | Before every commit |
| `/verify-app` | Runtime verification (actually use the app) | After UI/state changes |
| `/simplify` | Code cleanup and refactoring | After feature complete, before commit |
| `/commit-push-pr` | Git commit and PR creation | When ready to submit |
| `/audit-deadcode` | Find unused code | Before refactors, quarterly cleanup |
| `/repo-hygiene` | General codebase sweep | Quarterly, when context feels polluted |

---

## Command Descriptions

### `/verify` - Static Verification

**What it does:**
- Runs unit tests (`pytest -m unit`)
- Runs integration tests (`pytest -m "not slow and not gpu"`)
- Runs linting (`ruff check bfs2/ tests/`)
- Runs type checking (`mypy bfs2/`)
- Checks for common issues (CRLF, architecture violations)

**When to use:**
- ✅ Before every commit (mandatory)
- ✅ After making code changes
- ✅ Before running `/commit-push-pr`
- ✅ After fixing bugs

**Output:**
```
✅ Unit tests: 42 passed, 0 failed
✅ Integration tests: 15 passed, 0 failed
✅ Linting: passed
✅ Type checking: passed
```

---

### `/verify-app` - Runtime Verification

**What it does:**
- Actually launches and uses the Streamlit app
- Tests real user interactions
- Catches state management bugs that unit tests miss
- Verifies UI elements work correctly

**Modes:**
- `/verify-app` - Smart test based on git changes (default)
- `/verify-app quick` - Just startup and navigation
- `/verify-app full` - Comprehensive test of all functionality

**When to use:**
- ✅ After ANY UI changes (mandatory)
- ✅ After state management changes
- ✅ After changes to Streamlit pages
- ✅ After changes to caching logic
- ❌ Not needed for backend-only changes

**Why it matters:**
Static tests can pass while the app is broken. Common issues only caught by `/verify-app`:
- Session state lost between pages
- Cached data becoming stale
- Widget parameters not updating
- UI elements not rendering

---

### `/simplify` - Code Simplification

**What it does:**
- Reviews recently modified code
- Removes unnecessary complexity
- Improves clarity and consistency
- Follows CLAUDE.md patterns
- Preserves all functionality

**When to use:**
- ✅ After completing a feature (before commit)
- ✅ When code feels overcomplicated
- ✅ After rapid prototyping
- ✅ Before code review
- ❌ Not needed for trivial changes

**What it looks for:**
- Premature abstractions (three similar lines > helper function)
- Over-engineered error handling
- Unnecessary comments/docstrings
- Redundant type hints on unchanged code
- Complex patterns that can be simplified

---

### `/commit-push-pr` - Git Workflow

**What it does:**
- Creates a git commit with proper message format
- Pushes to remote branch
- Creates or updates a pull request
- Formats PR description properly

**When to use:**
- ✅ After `/verify` passes
- ✅ After `/verify-app` passes (if UI changes)
- ✅ When feature is complete and tested

**Prerequisites:**
- All tests must pass
- Linting must pass
- Type checking must pass
- No CRLF warnings

---

### `/audit-deadcode` - Dead Code Scanner

**What it does:**
Uses a 4-phase workflow:
1. **IDENTIFY**: Find potentially unused code (ruff, LSP)
2. **ANALYZE**: Deep verification with cross-references
3. **VERIFY**: Present findings and STOP for confirmation
4. **REMOVE**: Delete only after explicit approval

**When to use:**
- ✅ Before major refactoring (know what to delete)
- ✅ Quarterly codebase cleanup
- ✅ When onboarding (understand what's legacy)
- ✅ After removing a feature
- ❌ Not during active feature development

**Confidence levels:**
- 🟢 **HIGH**: Safe to remove (0 references, no dynamic usage)
- 🟡 **MEDIUM**: Needs review (low refs, test-only usage)
- 🔴 **LOW**: Do not remove (unclear usage, possible reflection)

**Safety features:**
- Always stops for user confirmation
- Never auto-removes LOW confidence items
- Runs tests after removal to catch breakage

---

### `/repo-hygiene` - Repository Hygiene Sweep

**What it does:**
Comprehensive audit for:
- Commented-out code
- Overly verbose docstrings
- Near-duplicate functions
- Circular import risks
- Heavy module-level imports
- Stale TODOs/FIXMEs
- Unused config parameters
- Orphaned test files

**When to use:**
- ✅ Quarterly maintenance
- ✅ When context feels "polluted"
- ✅ Before major releases
- ✅ When onboarding new team members
- ❌ Not during active feature development

**What it finds that `/audit-deadcode` doesn't:**
- Code that's used but redundant (duplication)
- Code that works but wastes context (verbose docs)
- Technical debt markers (stale TODOs)
- Architectural issues (circular imports)

---

## Recommended Workflows

### Standard Feature Development

```
1. Write code
2. /verify              # Catch errors early
3. /verify-app          # If UI changes
4. /simplify            # Clean up before commit
5. /verify              # Re-verify after simplification
6. /commit-push-pr      # Submit
```

### Bug Fix

```
1. Fix bug
2. /verify              # Ensure fix works, no regressions
3. /verify-app          # If UI-related bug
4. /commit-push-pr      # Submit
```

### UI/State Management Changes

```
1. Make changes
2. /verify              # Basic checks
3. /verify-app full     # CRITICAL: Full app verification
4. /simplify            # If needed
5. /verify-app          # Re-test after simplification
6. /commit-push-pr      # Submit
```

### Before Major Refactor

```
1. /audit-deadcode      # Find what can be deleted
2. Review findings, approve removals
3. /repo-hygiene        # Find other cleanup opportunities
4. Address findings
5. /verify              # Ensure nothing broke
6. /commit-push-pr      # Submit cleanup as separate PR
7. Begin refactor work
```

### Quarterly Maintenance

```
1. /repo-hygiene        # Full sweep
2. Address quick wins (commented code, stale TODOs)
3. /audit-deadcode      # Find unused code
4. Review and approve removals
5. /verify              # Full verification
6. /verify-app full     # Full app test
7. /commit-push-pr      # Submit maintenance PR
```

### After Removing a Feature

```
1. Remove feature code
2. /audit-deadcode      # Find newly orphaned code
3. Approve removals
4. /verify              # Ensure clean removal
5. /commit-push-pr      # Submit
```

### Code Review Preparation

```
1. /verify              # Ensure everything passes
2. /verify-app          # If UI changes
3. /simplify            # Clean up for reviewers
4. /verify              # Re-verify
5. /commit-push-pr      # Create PR for review
```

---

## Decision Tree: Which Command Do I Need?

```
START
  │
  ├─ Did you write/change code?
  │   ├─ YES → Run /verify
  │   │   │
  │   │   ├─ Did you change UI/Streamlit?
  │   │   │   ├─ YES → Run /verify-app
  │   │   │   └─ NO → Skip /verify-app
  │   │   │
  │   │   ├─ Is code complex or over-engineered?
  │   │   │   ├─ YES → Run /simplify, then /verify again
  │   │   │   └─ NO → Skip /simplify
  │   │   │
  │   │   └─ Ready to commit?
  │   │       └─ YES → Run /commit-push-pr
  │   │
  │   └─ NO → See below
  │
  ├─ Planning a refactor?
  │   └─ YES → Run /audit-deadcode first
  │
  ├─ Quarterly maintenance?
  │   └─ YES → Run /repo-hygiene, then /audit-deadcode
  │
  └─ Just removed a feature?
      └─ YES → Run /audit-deadcode to find orphaned code
```

---

## Common Mistakes

### ❌ Skipping `/verify-app` for UI changes
**Problem:** Tests pass but app is broken (state bugs, cache issues)
**Solution:** Always run `/verify-app` after UI changes

### ❌ Running `/commit-push-pr` before `/verify`
**Problem:** CI fails, wasted time
**Solution:** Always verify locally first

### ❌ Running `/audit-deadcode` during active development
**Problem:** Flags code you're about to use
**Solution:** Wait until feature is complete

### ❌ Auto-removing MEDIUM confidence items
**Problem:** May delete code used via reflection/dynamic access
**Solution:** Review each MEDIUM item manually

### ❌ Skipping `/simplify` after rapid prototyping
**Problem:** Overcomplicated code gets committed
**Solution:** Always simplify before finalizing

### ❌ Running `/repo-hygiene` too frequently
**Problem:** Wastes time, diminishing returns
**Solution:** Quarterly is usually sufficient

---

## Command Dependencies

```
                    ┌─────────────────┐
                    │  Write Code     │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │    /verify      │ ◄── Always first
                    └────────┬────────┘
                             │
              ┌──────────────┼──────────────┐
              │              │              │
              ▼              ▼              ▼
     ┌────────────┐  ┌─────────────┐  ┌───────────┐
     │/verify-app │  │  /simplify  │  │  (skip)   │
     │ (if UI)    │  │ (if needed) │  │           │
     └──────┬─────┘  └──────┬──────┘  └─────┬─────┘
            │               │               │
            │               ▼               │
            │      ┌─────────────┐          │
            │      │   /verify   │ ◄── Re-verify after simplify
            │      └──────┬──────┘          │
            │             │                 │
            └─────────────┼─────────────────┘
                          │
                          ▼
                 ┌─────────────────┐
                 │ /commit-push-pr │ ◄── Only when verified
                 └─────────────────┘


        ┌─────────────────────────────────────┐
        │     Maintenance Commands            │
        │  (Run separately from dev work)     │
        │                                     │
        │   /repo-hygiene ──► /audit-deadcode │
        │         │                 │         │
        │         └────────┬────────┘         │
        │                  ▼                  │
        │             /verify                 │
        │                  │                  │
        │                  ▼                  │
        │          /commit-push-pr            │
        └─────────────────────────────────────┘
```

---

## Tips

1. **Run `/verify` early and often** - Catch issues before they compound
2. **Trust `/verify-app` over unit tests for UI** - It catches what tests can't
3. **Don't over-use `/simplify`** - Sometimes simple code looks "too simple"
4. **Batch maintenance work** - Run hygiene commands together, not piecemeal
5. **Review `/audit-deadcode` findings carefully** - Not all "unused" code is dead
6. **Keep PRs focused** - Separate maintenance PRs from feature PRs

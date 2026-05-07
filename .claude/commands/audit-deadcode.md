# audit-deadcode

Scan the repository for unused exports, functions, classes, and imports using a safe multi-step verification workflow.

---

## Workflow Overview

This command uses a **4-phase workflow** with explicit confirmation gates:

```
Phase 1: IDENTIFY → Phase 2: ANALYZE → Phase 3: VERIFY (STOP) → Phase 4: REMOVE
```

**CRITICAL**: You MUST stop after Phase 3 and wait for user confirmation before any deletions.

---

## Phase 1: IDENTIFY (Automated Discovery)

Run automated tools to find candidates for removal.

### 1.1 Unused Imports
```bash
ruff check bfs2/ --select F401 --output-format text
```

### 1.2 Unused Variables
```bash
ruff check bfs2/ --select F841 --output-format text
```

### 1.3 Potentially Unused Functions/Classes

Use LSP `documentSymbol` on each module to list all defined symbols, then use `findReferences` to check usage counts.

Focus on:
- Functions defined but never imported/called elsewhere
- Classes defined but never instantiated or subclassed
- Constants defined but never referenced
- Type aliases defined but never used

### 1.4 Orphaned Files

Look for Python files that:
- Are never imported by any other module
- Don't define CLI entry points
- Aren't test files

---

## Phase 2: ANALYZE (Deep Verification)

For each candidate from Phase 1, perform deep analysis:

### 2.1 Cross-Reference with LSP
```
For each suspect symbol:
1. LSP findReferences → count usages
2. LSP incomingCalls → check if called
3. Verify usages aren't just in tests (test-only usage = still dead in prod)
```

### 2.2 Check for Dynamic Usage

Search for patterns that static analysis misses:
```bash
# Check for getattr/dynamic access
grep -r "getattr.*symbol_name" bfs2/
# Check for string references (reflection)
grep -r "'symbol_name'" bfs2/
grep -r '"symbol_name"' bfs2/
```

### 2.3 Categorize Confidence

Assign confidence levels:
- **HIGH (100%)**: Zero references, no dynamic usage patterns, not in exclusions
- **MEDIUM (80-99%)**: Low references, might be test-only, needs review
- **LOW (<80%)**: Unclear usage, possible dynamic access, DO NOT auto-remove

---

## Phase 3: VERIFY (STOP AND REPORT)

**⚠️ MANDATORY STOP POINT - DO NOT PROCEED WITHOUT USER CONFIRMATION**

Present findings in this format:

```markdown
## Dead Code Audit Report

### 🟢 HIGH Confidence (Safe to Remove)
| File | Symbol | Line | Type | Reason |
|------|--------|------|------|--------|
| bfs2/foo.py | `unused_helper` | 42 | function | 0 refs, no dynamic usage |
| bfs2/bar.py | `OldClass` | 100 | class | Never instantiated |

### 🟡 MEDIUM Confidence (Review Required)
| File | Symbol | Line | Type | Notes |
|------|--------|------|------|-------|
| bfs2/utils.py | `legacy_fn` | 50 | function | Only used in deprecated code |

### 🔴 LOW Confidence (Do Not Remove)
| File | Symbol | Line | Type | Why Keep |
|------|--------|------|------|---------|
| bfs2/types.py | `MaybeUsed` | 20 | type | Possible dynamic usage |

### Unused Imports (Auto-fixable)
X unused imports found. Run: `ruff check bfs2/ --select F401 --fix`

### Summary
- HIGH confidence: X items (safe to remove)
- MEDIUM confidence: Y items (need review)
- LOW confidence: Z items (keep)
- Unused imports: W items (auto-fixable)

---

## ⏸️ AWAITING CONFIRMATION

Please review the findings above. Reply with one of:
- `Remove HIGH confidence items` - Remove only 🟢 items
- `Remove HIGH and MEDIUM` - Remove 🟢 and 🟡 items (after your review)
- `Remove specific: <list>` - Remove only specified items
- `Fix imports only` - Only run `ruff --fix` for unused imports
- `Cancel` - Do not remove anything
```

---

## Phase 4: REMOVE (After Confirmation Only)

**Only execute after explicit user approval from Phase 3.**

### 4.1 For Unused Imports
```bash
ruff check bfs2/ --select F401 --fix
```

### 4.2 For Functions/Classes/Constants

For each approved removal:
1. Use Edit tool to remove the code
2. Run `ruff check` to verify no new errors
3. Run `pytest -m unit` to verify no breakage

### 4.3 Post-Removal Verification
```bash
# Verify no import errors
python -c "import bfs2"

# Run tests
pytest -m unit -v

# Check for new linting issues
ruff check bfs2/
```

---

## Exclusions (Never Flag as Dead)

- `__init__.py` public API exports
- CLI entry points in `bfs2/cli.py`
- FastAPI route handlers in `bfs2/service/`
- Streamlit page files in `bfs2/ui/streamlit_app/pages/`
- pytest fixtures in `tests/conftest.py`
- Dunder methods (`__init__`, `__str__`, etc.)
- Abstract methods meant for override
- Anything decorated with `@app.route`, `@st.cache`, etc.

---

## Important Rules

1. **NEVER skip Phase 3** - Always stop for confirmation
2. **NEVER remove LOW confidence items** - Even if user asks
3. **Focus on `bfs2/` not `tests/`** - Test helpers may look unused
4. **Preserve public API** - Even if unused internally
5. **Run tests after removal** - Catch unexpected breakage

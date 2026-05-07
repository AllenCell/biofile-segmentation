# repo-hygiene

Perform a general sweep for redundant code, context pollution, and codebase hygiene issues.

---

## Your Task

Launch a comprehensive hygiene audit across the repository. This goes beyond dead code to find patterns that pollute context and make the codebase harder to work with.

### 1. Context Pollution Audit

Find things that waste tokens/attention when reading code:

**Commented-Out Code**
```bash
# Find blocks of commented code (not docstrings or explanatory comments)
ruff check bfs2/ --select ERA001 --output-format text
```

**Overly Verbose Docstrings**
- Docstrings that just restate the function name
- Parameter docs that just repeat the type hint
- Example: `def get_name(self): """Get the name."""` - adds nothing

**Redundant Type Comments**
- `# type: ignore` that are no longer needed
- Type comments when type hints exist

### 2. Duplication Audit

**Near-Duplicate Functions**
Look for functions that:
- Have very similar implementations (>80% same)
- Could be consolidated with a parameter
- Are copy-pasted across modules

**Repeated Magic Values**
- Same magic number/string appears in multiple places
- Should be a constant

### 3. Import Hygiene

**Circular Import Risks**
- Modules that import each other
- `TYPE_CHECKING` blocks that could be simplified

**Heavy Imports at Module Level**
- Imports that slow down startup
- Should be lazy/deferred

### 4. Configuration Hygiene

**Unused Config Parameters**
Cross-reference `BFS2Configuration` with actual usage:
- Parameters defined but never read
- CSV parameters that don't map to code

**Stale Environment Variables**
- `.env.example` entries not used in code
- Environment reads that are never called

### 5. Test Hygiene

**Orphaned Test Files**
- Test files for modules that no longer exist
- Test fixtures never used

**Skipped Tests**
```bash
grep -r "@pytest.mark.skip" tests/ --include="*.py"
grep -r "pytest.skip(" tests/ --include="*.py"
```

### 6. Documentation Staleness

**Outdated README Sections**
- References to removed features
- Wrong command examples
- Broken internal links

**Stale TODOs**
```bash
grep -rn "TODO" bfs2/ --include="*.py" | head -50
grep -rn "FIXME" bfs2/ --include="*.py" | head -50
grep -rn "XXX" bfs2/ --include="*.py" | head -50
```

---

## Report Format

```
## Repository Hygiene Report

### Context Pollution
| Type | File | Line | Issue |
|------|------|------|-------|
| Commented code | foo.py | 42-50 | 8 lines of dead code |
| Verbose docstring | bar.py | 100 | Restates function name |

### Duplication
| Files | Functions | Similarity | Suggestion |
|-------|-----------|------------|------------|
| a.py, b.py | `process_x`, `process_y` | 85% | Consolidate with parameter |

### Import Issues
| File | Issue | Suggestion |
|------|-------|------------|
| heavy.py | Imports pandas at module level | Defer to function |

### Stale TODOs (Top 10 Oldest)
| File | Line | TODO | Age |
|------|------|------|-----|
| old.py | 42 | "TODO: remove after v2" | Unknown |

### Quick Wins (Safe to Fix Now)
1. Remove commented code blocks (X occurrences)
2. Delete unused imports (Y occurrences)
3. Remove stale TODOs (Z occurrences)

### Needs Discussion
1. Consolidate duplicate functions (list them)
2. Refactor heavy imports (list them)

### Summary
- X context pollution issues
- Y duplication issues
- Z import hygiene issues
- W stale TODOs
```

---

## Important

- **Report findings, don't auto-fix** (except safe ruff --fix)
- Prioritize by impact (what wastes the most context?)
- Some redundancy is intentional (explicit > implicit)
- Focus on `bfs2/` primarily, `tests/` secondarily

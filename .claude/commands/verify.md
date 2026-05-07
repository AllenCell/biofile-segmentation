# verify

Verify the application works end-to-end after changes. Run tests, linting, type checking.

---

## Current Branch Status

```
`git status --short`
```

```
`git diff --name-only HEAD~1..HEAD`
```

---

## Your Task

Run the following verification steps **in parallel** where possible:

### 1. Run Tests
```bash
# Run fast tests first
pytest -m unit -v

# If unit tests pass, run integration tests
pytest -m "not slow and not gpu" -v
```

### 2. Run Linting
```bash
ruff check bfs2/ tests/
```

### 3. Run Type Checking
```bash
mypy bfs2/
```

### 4. Check for Common Issues
- Line endings: Check for CRLF warnings
- Architecture: Ensure typed request/result pattern used
- Array backend: Ensure `xp` used instead of `np`
- Context variables: Ensure context used for logging

---

## Report Results

Provide a summary:
```
✅ Unit tests: X passed, Y failed
✅ Integration tests: X passed, Y failed
✅ Linting: passed / X issues found
✅ Type checking: passed / X errors found
⚠️  Issues found: [list any issues]
```

If any tests failed:
- Show the failure output
- Suggest what might be wrong
- Don't fix automatically - ask user first

---

## Pre-Commit Checklist

Before the user commits, remind them:
- [ ] All tests pass
- [ ] Linting passes (or issues are intentional)
- [ ] Type checking passes
- [ ] No CRLF line ending warnings
- [ ] Changes follow CLAUDE.md conventions

# Ralph Wiggum Task Template for BFS2

Run with:
```bash
/ralph-wiggum:ralph-loop "Execute the task defined in <filename>.md" --max-iterations 20 --completion-promise "COMPLETE"
```

---

## Task: [Clear task description]

[Detailed explanation of what needs to be accomplished]

### Requirements:
- [Specific requirement 1]
- [Specific requirement 2]
- [Specific requirement 3]

### Implementation Steps:

**Step 1: [First major step]**
```bash
# Commands to run
```
- [Sub-task]
- [Sub-task]

**Step 2: [Second major step]**
```bash
# Commands to run
```
- [Sub-task]
- [Sub-task]

### Success Criteria:
- [Measurable outcome 1]
- [Measurable outcome 2]
- [Measurable outcome 3]

### Failure Handling:
If after 10 iterations you cannot complete the task:
- Document what's blocking progress
- List approaches you've tried
- Suggest alternative solutions

Output `<promise>COMPLETE</promise>` when all criteria are met.
Output `<promise>STUCK</promise>` if blocked after 10 iterations.

---

## BFS2 Example Tasks

### Example 1: TDD for New Feature
```markdown
## Task: Implement [feature] using TDD

1. Write failing tests in tests/test_[module].py
2. Implement minimal code in bfs2/[module].py
3. Run: pytest tests/test_[module].py -v
4. If tests fail, debug and fix
5. Run full suite: pytest tests/ -v
6. Check coverage: pytest --cov=bfs2 --cov-report=term-missing

Success: All tests green, coverage >= 80%
Output `<promise>COMPLETE</promise>` when done.
```

### Example 2: Add New API Function
```markdown
## Task: Add run_[operation] API function

Phase 1: Define types
- Add [Operation]Request to bfs2/types/requests.py
- Add [Operation]Result to bfs2/types/results.py
- Update __init__.py exports

Phase 2: Implement API function
- Add run_[operation] to bfs2/api.py
- Handle progress callbacks
- Write run manifest on completion

Phase 3: Add CLI command
- Add [operation] command to bfs2/cli.py
- Add proper argument parsing

Phase 4: Write tests
- Unit tests for types
- Integration tests for API
- CLI tests

Verify: pytest tests/ --cov=bfs2
Output `<promise>COMPLETE</promise>` when all phases done.
```

### Example 3: Fix Bug with Regression Test
```markdown
## Task: Fix [bug description]

1. Reproduce: [steps to reproduce]
2. Write failing test that captures the bug
3. Identify root cause in bfs2/[module].py
4. Implement fix
5. Verify test now passes
6. Run full test suite to check for regressions

Output `<promise>COMPLETE</promise>` when fixed.
Output `<promise>STUCK</promise>` if cannot diagnose.
```

### Example 4: Module Migration from Legacy
```markdown
## Task: Migrate [functionality] from BFS_legacy.py to bfs2

1. Locate legacy implementation in BFS_legacy.py
2. Identify all functions/classes to migrate
3. Create new module: bfs2/[module]/
4. Migrate with modernization:
   - Type hints
   - Dataclasses for configs
   - Proper error handling
5. Write comprehensive tests
6. Update imports in dependent modules
7. Verify no regressions

Output `<promise>COMPLETE</promise>` when migration verified.
```

---

## Quick Reference

```bash
# BFS2 test commands
pytest tests/ -v                          # All tests
pytest tests/ -m unit                     # Unit tests only
pytest tests/ -m integration              # Integration tests
pytest tests/ --cov=bfs2                  # With coverage

# Import verification
python -c "from bfs2 import run_segmentation"

# CLI
python -m bfs2.cli --help
python -m bfs2.cli segment --help
```

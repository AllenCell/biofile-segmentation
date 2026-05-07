# simplify

Simplify and refine code for clarity, consistency, and maintainability after making changes.

---

## Recent Changes

Here are the recently modified files:
```
`git diff --name-only HEAD~3..HEAD`
```

Here's what changed:
```
`git diff HEAD~3..HEAD --stat`
```

---

## Your Task

Launch the **code-simplifier** subagent to:
- Simplify recently modified code
- Improve clarity and consistency
- Remove unnecessary complexity
- Preserve all functionality
- Follow patterns in CLAUDE.md

Use the Task tool with `subagent_type="code-simplifier"`.

**Important**:
- Focus only on files modified in the recent commits above
- Don't over-engineer or add unnecessary abstractions
- Don't modify unchanged files
- Keep it simple - three similar lines > premature abstraction

After simplification, report what was simplified and why.

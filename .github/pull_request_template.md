# Pull Request

## Description

Brief description of what this PR does.

## Related Issues

Fixes #(issue number)
Related to #(issue number)

## Type of Change

- [ ] Bug fix (non-breaking change which fixes an issue)
- [ ] New feature (non-breaking change which adds functionality)
- [ ] Breaking change (fix or feature that would cause existing functionality to not work as expected)
- [ ] Documentation update
- [ ] Performance improvement
- [ ] Code refactoring
- [ ] Test addition/improvement
- [ ] CI/CD improvement

## Changes Made

Detailed list of changes:
- Change 1
- Change 2
- Change 3

## Testing

### Test Coverage

- [ ] Unit tests added/updated
- [ ] Integration tests added/updated
- [ ] GUI tests added/updated (if applicable)
- [ ] All existing tests passing
- [ ] Coverage maintained or improved

**Test commands run:**
```bash
pytest -m "unit and not slow" -v
pytest --cov=bfs2 --cov-report=html
```

**Coverage before:** XX%
**Coverage after:** XX%

### Manual Testing

Describe the testing you did:
1. Test scenario 1
2. Test scenario 2

**Test data used:**
- Dataset: [description or path]
- Dimensions: [e.g., T=10, Z=40, Y=512, X=512, C=2]

## Performance Impact

- [ ] No performance impact
- [ ] Performance improved
- [ ] Performance decreased (explain why acceptable)

**Benchmarks (if applicable):**
```
Before: X.XX seconds
After:  X.XX seconds
```

## Screenshots (if applicable)

Add screenshots to demonstrate changes (especially for GUI changes).

## Documentation

- [ ] Code is well-commented
- [ ] Docstrings added/updated for public methods
- [ ] Release note carried in the commit message (release-please generates `docs/CHANGELOG.md`; do not edit it by hand)
- [ ] Documentation files updated (if needed)
- [ ] README.md updated (if needed)
- [ ] Parameter guide updated (if new parameters added)

## Code Quality

- [ ] Code follows project style guidelines
- [ ] Ran linting: `ruff check bfs2/ tests/`
- [ ] Ran formatting: `ruff format bfs2/ tests/`
- [ ] Ran type checking: `mypy bfs2/`
- [ ] No new warnings introduced

## Backward Compatibility

- [ ] No breaking changes
- [ ] Breaking changes described in the PR body and commit message (note: a `!` immediately before the colon of a conventional header, e.g. `feat(scope)!:`, or a `BREAKING CHANGE:` line, cuts a MAJOR release and is blocked by CI -- a `!` elsewhere in the title is fine; see CLAUDE.md)
- [ ] Migration guide provided (if breaking changes)

## Deployment Notes

Any special deployment considerations:
- New dependencies added
- Environment variable changes
- Configuration changes
- Database migrations (if applicable)

## Checklist

- [ ] My code follows the project's code style
- [ ] I have performed a self-review of my own code
- [ ] I have commented my code, particularly in hard-to-understand areas
- [ ] I have made corresponding changes to the documentation
- [ ] My changes generate no new warnings
- [ ] I have added tests that prove my fix is effective or that my feature works
- [ ] New and existing unit tests pass locally with my changes
- [ ] Any dependent changes have been merged and published
- [ ] My commit message describes the user-visible change (release-please writes the changelog from it)
- [ ] I have checked my code for security vulnerabilities (SQL injection, XSS, command injection, etc.)

## Additional Notes

Any additional information that reviewers should know.

---

## For Reviewers

### Review Focus Areas

Please pay special attention to:
- [ ] Algorithm correctness
- [ ] Edge case handling
- [ ] Performance implications
- [ ] Security considerations
- [ ] Documentation completeness

### Review Checklist

- [ ] Code is readable and maintainable
- [ ] Tests are comprehensive
- [ ] Documentation is clear
- [ ] No obvious bugs or issues
- [ ] Performance is acceptable
- [ ] Security is not compromised

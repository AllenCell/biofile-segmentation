# AllenCell Mirror

BFS2 develops on [`derekthirstrup/BFS`](https://github.com/AllenCell/biofile-segmentation) (the canonical source of truth) and is mirrored to [`AllenCell/biofile-segmentation`](https://github.com/AllenCell/biofile-segmentation) (the public Allen Institute–hosted repository). Both repositories contain the same code, but they have different roles.

## Which repo to use

| Activity | Use |
|---|---|
| Reporting bugs / feature requests | [Issues on personal repo](https://github.com/AllenCell/biofile-segmentation/issues) (tighter feedback loop) |
| Reading docs, browsing code, citing the project | Either; the AllenCell mirror is the more permanent public URL |
| Pulling Docker images | Personal: `ghcr.io/allencell/bfs2-gpu`. Public mirror: `ghcr.io/allencell/bfs2-gpu` |
| Cloning to develop locally | Either — both are kept in sync |
| Submitting a PR | See "Contributing from the AllenCell side" below |

## How the mirror is kept in sync

Sync is **bidirectional**, but the directions are not symmetric:

- **Personal → AllenCell** (forward): runs automatically after a PR is merged on personal. Each merged PR becomes an AllenCell PR that is auto-rebased and merged. AllenCell's history therefore tracks personal's main branch within minutes of each merge.
- **AllenCell → Personal** (reverse): runs when an AllenCell contributor opens a PR there. The change is pulled back to personal as a normal PR which goes through human review and merge — it does **not** auto-merge. Once merged on personal, the regular forward sync carries it back to AllenCell.

Both directions are implemented as GitHub Actions workflows under `.github/workflows/` (search for `*-sync-prs-*-allencell.yml` and `pull-prs-from-allencell.yml`).

### Files that never cross the mirror

A small set of files is excluded from sync because it is harness-internal (e.g. local agent configuration, the sync workflows themselves, and the helper scripts that drive them). The exclusion is enforced by both directions of the sync — there is no path where a user-submitted change can leak `.claude/`-style internals into AllenCell or pull AllenCell-side automation back into personal.

### URL rewriting

When code crosses to AllenCell, the sync rewrites a small number of identifiers so the mirror's docs and CI badges point at the AllenCell namespace:

| Personal | AllenCell |
|---|---|
| `github.com/AllenCell/biofile-segmentation` | `github.com/AllenCell/biofile-segmentation` |
| `codecov.io/gh/AllenCell/biofile-segmentation` | `codecov.io/gh/AllenCell/biofile-segmentation` |
| `ghcr.io/allencell/bfs2-gpu` | `ghcr.io/allencell/bfs2-gpu` |
| `allencell.github.io/biofile-segmentation` | `allencell.github.io/biofile-segmentation` |

Author/maintainer attribution and Allen-internal share paths are not rewritten.

## Contributing from the AllenCell side

If you want to contribute and only have access to the AllenCell mirror:

1. Fork [`AllenCell/biofile-segmentation`](https://github.com/AllenCell/biofile-segmentation) and open a PR there as you normally would.
2. Use a **non-`sync/`-prefixed** branch name (the loop-breaker explicitly refuses branches starting with `sync/personal-pr-`, which are reserved for forward-sync artifacts).
3. The change will be pulled back to personal as a fresh PR for review. Allen contributors do not need to also open a PR on personal.
4. After it merges on personal, the forward sync re-mirrors it back to AllenCell.

## Operational notes

- AllenCell-side automation (Dependabot, release-please) is intentionally disabled — releases and dependency bumps flow through personal.
- Versions, releases and tags appear on AllenCell only after they are cut on personal.
- The Docker image build runs on personal's release tag and the resulting image is republished to the AllenCell namespace via the URL rewrite above.

For the per-step operator runbook (intended for the project maintainer, not contributors), see `.claude/ALLENCELL_SYNC.md` in the personal repo.

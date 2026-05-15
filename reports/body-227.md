## Synced from personal-fork PR

- **Source PR:** https://github.com/AllenCell/biofile-segmentation/pull/227
- **Original author:** @app/github-actions
- **Merged at:** 2026-05-14T21:01:07Z
- **Merge commit:** `2ab46c06f85a52480ea138f6887d45a7e9eb5e23`

- **Labels (personal):** `autorelease: tagged`

---

## Original PR description

:robot: I have created a release *beep* *boop*
---


## [2.11.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.10.0...v2.11.0) (2026-05-14)


### Added

* add global feature catalog with tagging and training-set export ([#244](https://github.com/AllenCell/biofile-segmentation/issues/244)) ([9bce238](https://github.com/AllenCell/biofile-segmentation/commit/9bce2389fe9c25c0e5b9ebbfa2f185832d39cb70))
* **deps:** torch 2.12.0 + CUDA 13.2 default for Blackwell, Python 3.14t ([#253](https://github.com/AllenCell/biofile-segmentation/issues/253)) ([feb032d](https://github.com/AllenCell/biofile-segmentation/commit/feb032d8c5af22a6523e79b93b584b329ae0ce1d))
* **workflows:** add 3D spheroid thickness training recipe + scaffolding docs ([#235](https://github.com/AllenCell/biofile-segmentation/issues/235)) ([8019f40](https://github.com/AllenCell/biofile-segmentation/commit/8019f4062e5c78f70c9d929d20c4ec02a43c453f))


### Fixed

* **docs:** switch rendered HTML links to GitHub Pages + fix mike alias-type ([#234](https://github.com/AllenCell/biofile-segmentation/issues/234)) ([ce40187](https://github.com/AllenCell/biofile-segmentation/commit/ce4018788a5b0c96bc7cbe9ac1593bb3cae62640))
* **docs:** use htmlpreview.github.io for HTML links + harden Pages deploy ([#231](https://github.com/AllenCell/biofile-segmentation/issues/231)) ([1d51be6](https://github.com/AllenCell/biofile-segmentation/commit/1d51be67036f658e1cb116820d2322614d880436))
* **plugins:** emit spheroid CSV row even when lumen is undetectable ([#226](https://github.com/AllenCell/biofile-segmentation/issues/226)) ([b4f45a2](https://github.com/AllenCell/biofile-segmentation/commit/b4f45a2ee732132c594eba8300352df3667951a1))
* **postprocess,ui:** make page render fast on pyramid OME-Zarr projects ([#228](https://github.com/AllenCell/biofile-segmentation/issues/228)) ([4c35a3c](https://github.com/AllenCell/biofile-segmentation/commit/4c35a3c045c52a551f41cee8f146bc099348bd0e))
* **preprocessing:** CP3 denoise stack + label-free UX bundle ([#242](https://github.com/AllenCell/biofile-segmentation/issues/242)) ([6def1aa](https://github.com/AllenCell/biofile-segmentation/commit/6def1aa67b19338c2255374d7b134211cc2a048a))
* **ui:** cache directory scans + lazy file reads on classification/visualize pages ([#239](https://github.com/AllenCell/biofile-segmentation/issues/239)) ([99703e1](https://github.com/AllenCell/biofile-segmentation/commit/99703e1f1f23b6739e289b07032b0c62a2a632d4))
* **ui:** expose label-free channels in Features page selector ([#240](https://github.com/AllenCell/biofile-segmentation/issues/240)) ([4335b3b](https://github.com/AllenCell/biofile-segmentation/commit/4335b3b7653d32d69e84bb73946df5163cdfc470))


### Performance

* **ui:** cache cellpose/classification model discovery scans ([#241](https://github.com/AllenCell/biofile-segmentation/issues/241)) ([9de3edb](https://github.com/AllenCell/biofile-segmentation/commit/9de3edb7817ba85df81632f7d11665042dabc38f))


### Documentation

* add Workflow / Actions Bumps section to CLAUDE.md ([9235650](https://github.com/AllenCell/biofile-segmentation/commit/9235650deb4dc68eb1dffb9404040e98cc92f900))
* clarify which workflow deploys docs on release tags ([#232](https://github.com/AllenCell/biofile-segmentation/issues/232)) ([673bc3a](https://github.com/AllenCell/biofile-segmentation/commit/673bc3a2fa54d2dbba12c279d779489c488c0a2e))
* **workflows:** add step-by-step example workflow guides ([#230](https://github.com/AllenCell/biofile-segmentation/issues/230)) ([ad42f0a](https://github.com/AllenCell/biofile-segmentation/commit/ad42f0a1a5cab414728de6a09b3abef7319090d8))
* **workflows:** regenerate HTML [skip ci] ([71f7eeb](https://github.com/AllenCell/biofile-segmentation/commit/71f7eebbd8b44c1ed8fe2366f1f8a3c7bec6e620))
* **workflows:** regenerate HTML [skip ci] ([14a1556](https://github.com/AllenCell/biofile-segmentation/commit/14a1556a3236552cb4122d73aec959f432f65d1b))
* **workflows:** regenerate HTML [skip ci] ([2c2241d](https://github.com/AllenCell/biofile-segmentation/commit/2c2241dbd1a07393bb8ca9ff41c8adb094a66920))
* **workflows:** regenerate HTML [skip ci] ([e65d1fc](https://github.com/AllenCell/biofile-segmentation/commit/e65d1fc45e9f519a0b2c3801a4a5d4e12805e450))


### CI/CD

* add AllenCell sync workflows (per-PR and batch) ([#252](https://github.com/AllenCell/biofile-segmentation/issues/252)) ([cbd76fd](https://github.com/AllenCell/biofile-segmentation/commit/cbd76fd984596facbbcb9c634bd82f93181e0665))
* bump actions/download-artifact from 4 to 8 ([#238](https://github.com/AllenCell/biofile-segmentation/issues/238)) ([6d9c5a4](https://github.com/AllenCell/biofile-segmentation/commit/6d9c5a4a94fa97b661f0b5f052180b6fb2c1a02a))
* bump actions/upload-artifact from 4 to 7 ([#236](https://github.com/AllenCell/biofile-segmentation/issues/236)) ([b171004](https://github.com/AllenCell/biofile-segmentation/commit/b17100492940fc4df21f701090f0d9c8c554634b))
* bump checkout/setup-python/cache to Node-24 versions ([#245](https://github.com/AllenCell/biofile-segmentation/issues/245)) ([cd7a1ec](https://github.com/AllenCell/biofile-segmentation/commit/cd7a1ecc70eb3429a0cf508472d83a050d984a1a))
* bump codecov/codecov-action from 4 to 6 ([#237](https://github.com/AllenCell/biofile-segmentation/issues/237)) ([c6a6c5a](https://github.com/AllenCell/biofile-segmentation/commit/c6a6c5a7b98fcd5285737085a4da74c3a3f19876))
* bump docker/build-push-action from 5 to 7 ([#251](https://github.com/AllenCell/biofile-segmentation/issues/251)) ([b500aca](https://github.com/AllenCell/biofile-segmentation/commit/b500acaebe6531cd3e57baa2e26921b50ec7856a))
* bump docker/login-action from 3 to 4 ([#249](https://github.com/AllenCell/biofile-segmentation/issues/249)) ([905a327](https://github.com/AllenCell/biofile-segmentation/commit/905a327a871785f42cb982406868b3d3dda049a3))
* bump docker/metadata-action from 5 to 6 ([#247](https://github.com/AllenCell/biofile-segmentation/issues/247)) ([24f06e3](https://github.com/AllenCell/biofile-segmentation/commit/24f06e386dccb936348fc731d514ada3984dff4d))
* bump docker/setup-buildx-action from 3 to 4 ([#246](https://github.com/AllenCell/biofile-segmentation/issues/246)) ([3da4359](https://github.com/AllenCell/biofile-segmentation/commit/3da4359e032f5ac6acf1438c3ce740eebe61ad92))
* bump googleapis/release-please-action from 4 to 5 ([#248](https://github.com/AllenCell/biofile-segmentation/issues/248)) ([1ebcd17](https://github.com/AllenCell/biofile-segmentation/commit/1ebcd17b8906ec5f8caa5cb2633fe93a05036928))
* bump softprops/action-gh-release from 2 to 3 ([#250](https://github.com/AllenCell/biofile-segmentation/issues/250)) ([33a3cc2](https://github.com/AllenCell/biofile-segmentation/commit/33a3cc2edd1f63cbe59581d91c62f87fb3c391c6))
* **docker:** only build on release tags + manual dispatch ([#254](https://github.com/AllenCell/biofile-segmentation/issues/254)) ([1742c53](https://github.com/AllenCell/biofile-segmentation/commit/1742c5375d9b1e2b222e25423fb7ca61580f9cc2))

---
This PR was generated with [Release Please](https://github.com/googleapis/release-please). See [documentation](https://github.com/googleapis/release-please#release-please).

---

## Conversation

**@coderabbitai[bot]** (2026-05-08T19:53:46Z):

<!-- This is an auto-generated comment: summarize by coderabbit.ai -->
<!-- This is an auto-generated comment: skip review by coderabbit.ai -->

> [!IMPORTANT]
> ## Review skipped
> 
> Bot user detected.
> 
> To trigger a single review, invoke the `@coderabbitai review` command.
> 
> <details>
> <summary>⚙️ Run configuration</summary>
> 
> **Configuration used**: Path: .coderabbit.yaml
> 
> **Review profile**: CHILL
> 
> **Plan**: Free
> 
> **Run ID**: `3c5b1664-adea-49b6-bca5-ef1ef0a03110`
> 
> </details>
> 
> You can disable this status message by setting the `reviews.review_status` to `false` in the CodeRabbit configuration file.
> 
> Use the checkbox below for a quick retry:
> - [ ] <!-- {"checkboxId": "e9bb8d72-00e8-4f67-9cb2-caf3b22574fe"} --> 🔍 Trigger review

<!-- end of auto-generated comment: skip review by coderabbit.ai -->

<!-- tips_start -->

---




<sub>Comment `@coderabbitai help` to get the list of available commands and usage tips.</sub>

<!-- tips_end -->

**@derekthirstrup** (2026-05-12T18:41:04Z):

@claude update changelog with all new PRs that have been merged since this one.

**@claude[bot]** (2026-05-12T18:41:43Z):

**Claude finished @derekthirstrup's task in 5m 24s** —— [View job](https://github.com/AllenCell/biofile-segmentation/actions/runs/25754826090)

---
### Updating Changelog with New PRs

- [x] Find all PRs merged to main since this release PR was created
- [x] Read current CHANGELOG.md
- [x] Compare merged PRs against current changelog entries

### Findings

The changelog is **already up to date**. The release-please bot has been automatically updating this PR each time a new PR is merged to main.

All 7 PRs merged since the 2.10.0 release (2026-05-07) are already in the `[2.11.0]` section:

| PR | Scope | Type | Status |
|---|---|---|---|
| [#226](https://github.com/AllenCell/biofile-segmentation/issues/226) | plugins | fix | ✅ in changelog |
| [#228](https://github.com/AllenCell/biofile-segmentation/issues/228) | postprocess,ui | fix | ✅ in changelog |
| [#230](https://github.com/AllenCell/biofile-segmentation/issues/230) | workflows | docs | ✅ in changelog |
| [#231](https://github.com/AllenCell/biofile-segmentation/issues/231) | docs | fix | ✅ in changelog |
| [#232](https://github.com/AllenCell/biofile-segmentation/issues/232) | — | docs | ✅ in changelog |
| [#234](https://github.com/AllenCell/biofile-segmentation/issues/234) | docs | fix | ✅ in changelog |
| [#235](https://github.com/AllenCell/biofile-segmentation/issues/235) | workflows | feat | ✅ in changelog |

There are no gaps. The most recent update (`f17403d`) was created at 18:38 UTC today — 1 minute after PR #228 landed — so release-please is current.

**Open branches not yet merged** (not included, as expected):
- `origin/docs/add-12-rule-template` — docs: prepend 12-rule template to CLAUDE.md
- `origin/claude/document-analytics-usage-P5Gw9` — feat(analytics): expose cross-run feature catalog
- 3 Dependabot CI action bumps

No changes were needed — the changelog already reflects all merged PRs.

**@github-actions[bot]** (2026-05-14T21:01:21Z):

🤖 Created releases:

- [v2.11.0](https://github.com/AllenCell/biofile-segmentation/releases/tag/v2.11.0)

:sunflower:

## Synced from personal-fork PR

- **Source PR:** https://github.com/AllenCell/biofile-segmentation/pull/238
- **Original author:** @app/dependabot
- **Merged at:** 2026-05-14T15:59:56Z
- **Merge commit:** `6d9c5a4a94fa97b661f0b5f052180b6fb2c1a02a`

---

## Original PR description

Bumps [actions/download-artifact](https://github.com/actions/download-artifact) from 4 to 8.
<details>
<summary>Release notes</summary>
<p><em>Sourced from <a href="https://github.com/actions/download-artifact/releases">actions/download-artifact's releases</a>.</em></p>
<blockquote>
<h2>v8.0.0</h2>
<h2>v8 - What's new</h2>
<blockquote>
<p>[!IMPORTANT]
actions/download-artifact@v8 has been migrated to an ESM module. This should be transparent to the caller but forks might need to make significant changes.</p>
</blockquote>
<blockquote>
<p>[!IMPORTANT]
Hash mismatches will now error by default. Users can override this behavior with a setting change (see below).</p>
</blockquote>
<h3>Direct downloads</h3>
<p>To support direct uploads in <code>actions/upload-artifact</code>, the action will no longer attempt to unzip all downloaded files. Instead, the action checks the <code>Content-Type</code> header ahead of unzipping and skips non-zipped files. Callers wishing to download a zipped file as-is can also set the new <code>skip-decompress</code> parameter to <code>true</code>.</p>
<h3>Enforced checks (breaking)</h3>
<p>A previous release introduced digest checks on the download. If a download hash didn't match the expected hash from the server, the action would log a warning. Callers can now configure the behavior on mismatch with the <code>digest-mismatch</code> parameter. To be secure by default, we are now defaulting the behavior to <code>error</code> which will fail the workflow run.</p>
<h3>ESM</h3>
<p>To support new versions of the @actions/* packages, we've upgraded the package to ESM.</p>
<h2>What's Changed</h2>
<ul>
<li>Don't attempt to un-zip non-zipped downloads by <a href="https://github.com/danwkennedy"><code>@​danwkennedy</code></a> in <a href="https://redirect.github.com/actions/download-artifact/pull/460">actions/download-artifact#460</a></li>
<li>Add a setting to specify what to do on hash mismatch and default it to <code>error</code> by <a href="https://github.com/danwkennedy"><code>@​danwkennedy</code></a> in <a href="https://redirect.github.com/actions/download-artifact/pull/461">actions/download-artifact#461</a></li>
</ul>
<p><strong>Full Changelog</strong>: <a href="https://github.com/actions/download-artifact/compare/v7...v8.0.0">https://github.com/actions/download-artifact/compare/v7...v8.0.0</a></p>
<h2>v7.0.0</h2>
<h2>v7 - What's new</h2>
<blockquote>
<p>[!IMPORTANT]
actions/download-artifact@v7 now runs on Node.js 24 (<code>runs.using: node24</code>) and requires a minimum Actions Runner version of 2.327.1. If you are using self-hosted runners, ensure they are updated before upgrading.</p>
</blockquote>
<h3>Node.js 24</h3>
<p>This release updates the runtime to Node.js 24. v6 had preliminary support for Node 24, however this action was by default still running on Node.js 20. Now this action by default will run on Node.js 24.</p>
<h2>What's Changed</h2>
<ul>
<li>Update GHES guidance to include reference to Node 20 version by <a href="https://github.com/patrikpolyak"><code>@​patrikpolyak</code></a> in <a href="https://redirect.github.com/actions/download-artifact/pull/440">actions/download-artifact#440</a></li>
<li>Download Artifact Node24 support by <a href="https://github.com/salmanmkc"><code>@​salmanmkc</code></a> in <a href="https://redirect.github.com/actions/download-artifact/pull/415">actions/download-artifact#415</a></li>
<li>fix: update <code>@​actions/artifact</code> to fix Node.js 24 punycode deprecation by <a href="https://github.com/salmanmkc"><code>@​salmanmkc</code></a> in <a href="https://redirect.github.com/actions/download-artifact/pull/451">actions/download-artifact#451</a></li>
<li>prepare release v7.0.0 for Node.js 24 support by <a href="https://github.com/salmanmkc"><code>@​salmanmkc</code></a> in <a href="https://redirect.github.com/actions/download-artifact/pull/452">actions/download-artifact#452</a></li>
</ul>
<h2>New Contributors</h2>
<ul>
<li><a href="https://github.com/patrikpolyak"><code>@​patrikpolyak</code></a> made their first contribution in <a href="https://redirect.github.com/actions/download-artifact/pull/440">actions/download-artifact#440</a></li>
<li><a href="https://github.com/salmanmkc"><code>@​salmanmkc</code></a> made their first contribution in <a href="https://redirect.github.com/actions/download-artifact/pull/415">actions/download-artifact#415</a></li>
</ul>
<p><strong>Full Changelog</strong>: <a href="https://github.com/actions/download-artifact/compare/v6.0.0...v7.0.0">https://github.com/actions/download-artifact/compare/v6.0.0...v7.0.0</a></p>
<h2>v6.0.0</h2>
<!-- raw HTML omitted -->
</blockquote>
<p>... (truncated)</p>
</details>
<details>
<summary>Commits</summary>
<ul>
<li><a href="https://github.com/actions/download-artifact/commit/3e5f45b2cfb9172054b4087a40e8e0b5a5461e7c"><code>3e5f45b</code></a> Add regression tests for CJK characters (<a href="https://redirect.github.com/actions/download-artifact/issues/471">#471</a>)</li>
<li><a href="https://github.com/actions/download-artifact/commit/e6d03f67377d4412c7aa56a8e2e4988e6ec479dd"><code>e6d03f6</code></a> Add a regression test for artifact name + content-type mismatches (<a href="https://redirect.github.com/actions/download-artifact/issues/472">#472</a>)</li>
<li><a href="https://github.com/actions/download-artifact/commit/70fc10c6e5e1ce46ad2ea6f2b72d43f7d47b13c3"><code>70fc10c</code></a> Merge pull request <a href="https://redirect.github.com/actions/download-artifact/issues/461">#461</a> from actions/danwkennedy/digest-mismatch-behavior</li>
<li><a href="https://github.com/actions/download-artifact/commit/f258da9a506b755b84a09a531814700b86ccfc62"><code>f258da9</code></a> Add change docs</li>
<li><a href="https://github.com/actions/download-artifact/commit/ccc058e5fbb0bb2352213eaec3491e117cbc4a5c"><code>ccc058e</code></a> Fix linting issues</li>
<li><a href="https://github.com/actions/download-artifact/commit/bd7976ba57ecea96e6f3df575eb922d11a12a9fd"><code>bd7976b</code></a> Add a setting to specify what to do on hash mismatch and default it to <code>error</code></li>
<li><a href="https://github.com/actions/download-artifact/commit/ac21fcf45e0aaee541c0f7030558bdad38d77d6c"><code>ac21fcf</code></a> Merge pull request <a href="https://redirect.github.com/actions/download-artifact/issues/460">#460</a> from actions/danwkennedy/download-no-unzip</li>
<li><a href="https://github.com/actions/download-artifact/commit/15999bff51058bc7c19b50ebbba518eaef7c26c0"><code>15999bf</code></a> Add note about package bumps</li>
<li><a href="https://github.com/actions/download-artifact/commit/974686ed5098c7f9c9289ec946b9058e496a2561"><code>974686e</code></a> Bump the version to <code>v8</code> and add release notes</li>
<li><a href="https://github.com/actions/download-artifact/commit/fbe48b1d2756394be4cd4358ed3bc1343b330e75"><code>fbe48b1</code></a> Update test names to make it clearer what they do</li>
<li>Additional commits viewable in <a href="https://github.com/actions/download-artifact/compare/v4...v8">compare view</a></li>
</ul>
</details>
<br />


---

## Conversation

**@dependabot[bot]** (2026-05-11T12:32:02Z):

### Labels

The following labels could not be found: `dependencies`, `github-actions`. Please create them before Dependabot can add them to a pull request.


Please fix the above issues or remove invalid values from `dependabot.yml`.

**@coderabbitai[bot]** (2026-05-11T12:32:07Z):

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
> **Run ID**: `ec98d3cc-bfe0-4c5e-ac56-9515896d6c4c`
> 
> </details>
> 
> You can disable this status message by setting the `reviews.review_status` to `false` in the CodeRabbit configuration file.
> 
> Use the checkbox below for a quick retry:
> - [ ] <!-- {"checkboxId": "e9bb8d72-00e8-4f67-9cb2-caf3b22574fe"} --> 🔍 Trigger review

<!-- end of auto-generated comment: skip review by coderabbit.ai -->

<!-- walkthrough_start -->

## Walkthrough

The build-installer workflow is updated to use a newer version of the GitHub Actions download-artifact action. Both Windows and Linux artifact download steps are upgraded from `actions/download-artifact@v4` to `@v8` while preserving existing artifact names and destination paths.

## Changes

**Artifact Download Action Upgrade**

|Layer / File(s)|Summary|
|---|---|
|**Download artifact action upgrade** <br> `.github/workflows/build-installer.yml`|The `actions/download-artifact` action is upgraded from v4 to v8 for Windows and Linux build artifact downloads, with artifact names and dist/ destination preserved.|

## Estimated code review effort

🎯 1 (Trivial) | ⏱️ ~3 minutes

<!-- walkthrough_end -->
<!-- tips_start -->

---




<sub>Comment `@coderabbitai help` to get the list of available commands and usage tips.</sub>

<!-- tips_end -->
<!-- internal state start -->


<!-- DwQgtGAEAqAWCWBnSTIEMB26CuAXA9mAOYCmGJATmriQCaQDG+Ats2bgFyRUDuki2VmgoBPSACMxTWpTTjx8XADo08SBAB8AKB2gIOpUUWxs4gPQ98FANYAzADb4eiM+Ozx7tMPAyJcae3tKJRFmew4tACJorQBiWMgAQQBJYjJZGnoBIVFIfFtGWExSRB04EkhLGwcnSAxa2icMRzRaZHF8XFhILoqAdR9G53QMegAZH2wADwl3T3QKXHhbNAZcZGxEHyJIAANVpfxfMyHm/FawYSWVtYABADcADl2UXxpWvILdh4AWXaUYLB+oMnMhTi0sjQAA6VNAbKG0ah0dAMJgUWjbewiAA0rwY9mwGIwO16ewwaDYL0Q+GwFAYyNsFBYez8JChiCUbH8ShpuCheA5PB8L0w9FJMj8Pmo8COewxfjM/0BFQmGGmkHB50hbMAmATIXabEiIF4UEi2Shkemw5ABamQbAIpFi/B7B7PSC2KyMI5bVkYBgiJQ6HTxJL2GhUQ6+Hou8UkfHCaU+z6QEhTKFWTJ5CiQfniezwBipjBLJZGnRQAByRwqAAp6qn05m6GY8wWi9IKuxFPAjYVinQANw9BDIVBoSAAcUUAAlTEk1jLo1U7I4+EwMLZ4ERaUmsA7ETQAJRBkMJACymGWRtwkAAYh4KolyViAF6UHSqvsMIrEuhcABqAAmMwwCAnQAFFJWYJ1vRkbgSHuXs+DNT1Fi4c86HgQQohiLRNF0cAoDIeh8hwAg0nISNkSYVh2C4Xh+EEGDckkODZHkRQVDUAi9CgOBUHHLA0DwQhSCo2DaLYEsuBkfxH3oTsJEcBhrCYnIxCoP92ikfAZCoTjlFUdQwG0LQAG0AG9Ii00hkloSIOBsgcAH0AE5xAAVjQH4AHYAGZfJIAAGWhPMibFIihahYEcyJDGMUwLCsVdQVcOYvB8PwAiCCgQjCCLImyxYv0ctzHkikjSo4ABGYKfki7IWJEOKAFVHSzUkrmWA4NSaCEUSjD0vVJAZRlBV5ssCShIFrUURwqYrbzI0lVXVLL/GmnNNQ+VkoSPD0mWYPYDiXFwdq8bqblwX4XgIE7Fx9E5+q1S5Fh6u4nl2XFrBINltgWhZrl63ZyUpPI8H5W8hQoAH5ougGfHu0ldnlXBFQ1eBTTWKxA0iABfABdQiIGLUiChEijxIyGiWGkzgNRIeSgkUvSKnzfBVPU5ruAHHT2IMhQjJ40ytD471WEUFz4DaFzTSQkgeDoFzGT+lylpMszxeCx5yp+TzaFofzHmC2wgtscQ0Dcn5xGC63fM8x23JqkhWiAhg0F88QSB+IDNZJqApKlmXEDlxDkOV1WSBckj/fFyn8Bc6LDXV/waFTq5/a0az7DhXAAAURMQOhElwAAlcPFboABhOnFFr7AS0c4L8YD8jE+T4uM/T2PNCAA== -->

<!-- internal state end -->

**@derekthirstrup** (2026-05-12T18:40:10Z):

@coderabbitai review

**@coderabbitai[bot]** (2026-05-12T18:40:15Z):

<!-- This is an auto-generated reply by CodeRabbit -->
<details>
<summary>✅ Actions performed</summary>

Review triggered.

> Note: CodeRabbit is an incremental review system and does not re-review already reviewed commits. This command is applicable only when automatic reviews are paused.

</details>

**@derekthirstrup** (2026-05-14T15:55:04Z):

@dependabot rebase

# Changelog

All notable changes to the BFS2 project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.49.2](https://github.com/AllenCell/biofile-segmentation/compare/v2.49.1...v2.49.2) (2026-12-16)


### Fixed

* **io:** keep SIGPIPE ignored after reading a remote CZI on Linux ([#1007](https://github.com/AllenCell/biofile-segmentation/issues/1007)) ([797bc0f](https://github.com/AllenCell/biofile-segmentation/commit/797bc0ff5496678020cd29cc1ab1cecc5ee7d2d9))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([ef16bd9](https://github.com/AllenCell/biofile-segmentation/commit/ef16bd98b8f70848b05c183c8248fea49b37ab12))


### Testing

* **ci:** stop the mirror-only test failures and fix five mypy 2.5 errors ([#1005](https://github.com/AllenCell/biofile-segmentation/issues/1005)) ([817e433](https://github.com/AllenCell/biofile-segmentation/commit/817e4338ceec645211c1de08040bd1dfae66bcc4))

## [2.49.1](https://github.com/AllenCell/biofile-segmentation/compare/v2.49.0...v2.49.1) (2026-12-16)


### Fixed

* **installer:** point the default models folder at the public models path ([#1003](https://github.com/AllenCell/biofile-segmentation/issues/1003)) ([6979702](https://github.com/AllenCell/biofile-segmentation/commit/69797025d4c23a02c0afce6b96b4bc37eae537d0))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([a6612c8](https://github.com/AllenCell/biofile-segmentation/commit/a6612c8fe9b10f9e58aff1457f1eeb34c7ff045c))

## [2.49.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.48.0...v2.49.0) (2026-12-16)


### Added

* **cli:** choose the napari layout of review-tracks with --layout ([#1002](https://github.com/AllenCell/biofile-segmentation/issues/1002)) ([7736f43](https://github.com/AllenCell/biofile-segmentation/commit/7736f4394f956bbf683361c17130b9eaa3d766df))
* **cli:** review tracking cases in a browser page written by make-review-cases ([#999](https://github.com/AllenCell/biofile-segmentation/issues/999)) ([dca75b6](https://github.com/AllenCell/biofile-segmentation/commit/dca75b68b04712f5a16fdbac1f035285c712216e))
* **installer:** fetch the default public models folder when none is given ([#1000](https://github.com/AllenCell/biofile-segmentation/issues/1000)) ([9a245ef](https://github.com/AllenCell/biofile-segmentation/commit/9a245ef41ecc4a6e737fc7591db0a2e42907a2ca))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([c262575](https://github.com/AllenCell/biofile-segmentation/commit/c2625755e1b65b054934abb304a9154bd4089a40))

## [2.48.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.47.0...v2.48.0) (2026-12-15)


### Added

* **claude:** add the triage-track-cases skill for tracking review ([#997](https://github.com/AllenCell/biofile-segmentation/issues/997)) ([b9d237a](https://github.com/AllenCell/biofile-segmentation/commit/b9d237a5415e4ccca0470b7e2f5faa121e9975a6))
* **cli:** build the review-tracks case sheet from a run's lineage ([#996](https://github.com/AllenCell/biofile-segmentation/issues/996)) ([a13c804](https://github.com/AllenCell/biofile-segmentation/commit/a13c804085dd7ac66671fea29971b947cd8d1778))


### Fixed

* **ui:** render napari on the GPU under WSL ([#994](https://github.com/AllenCell/biofile-segmentation/issues/994)) ([a6e13bb](https://github.com/AllenCell/biofile-segmentation/commit/a6e13bb43bea8019613e63b4d7c5c7b6fcbc0049))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([e2f69a3](https://github.com/AllenCell/biofile-segmentation/commit/e2f69a3243f417f356aa7bb3622e43225426e93f))

## [2.47.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.46.1...v2.47.0) (2026-12-14)


### Added

* **cli:** add bfs make-review-cases to write a review-tracks case sheet from a tracking run ([#995](https://github.com/AllenCell/biofile-segmentation/issues/995)) ([3773186](https://github.com/AllenCell/biofile-segmentation/commit/37731868c3f0478ba8cdb2e7b3cf1fc4786c678f))
* **installer:** accept an https:// or s3:// URL of a models .zip ([#991](https://github.com/AllenCell/biofile-segmentation/issues/991)) ([e86fefb](https://github.com/AllenCell/biofile-segmentation/commit/e86fefb0153b33b4ff563d08f24b654f2e332fd8))


### Documentation

* **cli:** point the review-tracks Figure 5 example at the complete archived run ([#992](https://github.com/AllenCell/biofile-segmentation/issues/992)) ([7bad39c](https://github.com/AllenCell/biofile-segmentation/commit/7bad39cb177038b88b8e38875b83b0c34c2df0ab))
* **workflows:** regenerate HTML [skip ci] ([090d4a4](https://github.com/AllenCell/biofile-segmentation/commit/090d4a4ef71773612bb4288fc896116c27feb198))

## [2.46.1](https://github.com/AllenCell/biofile-segmentation/compare/v2.46.0...v2.46.1) (2026-12-13)


### Fixed

* **segmentation:** segment single-plane 2-D images on the default anchored grid ([#989](https://github.com/AllenCell/biofile-segmentation/issues/989)) ([d71257e](https://github.com/AllenCell/biofile-segmentation/commit/d71257e0f27a127e2a6094d8dce673e220671698))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([1dfd8b3](https://github.com/AllenCell/biofile-segmentation/commit/1dfd8b35ed454476b7c433b295a664a36cf129bd))

## [2.46.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.45.1...v2.46.0) (2026-12-12)


### Added

* **cli:** add bfs review-tracks, a napari reviewer for tracking cases ([#988](https://github.com/AllenCell/biofile-segmentation/issues/988)) ([07864b9](https://github.com/AllenCell/biofile-segmentation/commit/07864b9461ed827bce6172c9fcf47c3e0eeb5c64))


### Fixed

* **preprocessing:** load a label-free epoch snapshot beside the config of its run ([#986](https://github.com/AllenCell/biofile-segmentation/issues/986)) ([d7beb3a](https://github.com/AllenCell/biofile-segmentation/commit/d7beb3a1d36d548467f6c2a82ed1216961a545f6))
* **training:** drop leftover head tensors from label-free checkpoints and write every setting to run.sh ([#984](https://github.com/AllenCell/biofile-segmentation/issues/984)) ([74e4e94](https://github.com/AllenCell/biofile-segmentation/commit/74e4e9409f0601066bd66cf9ef07a690691d3356))
* **training:** make the weights a label-free run creates follow --seed ([#981](https://github.com/AllenCell/biofile-segmentation/issues/981)) ([afa8352](https://github.com/AllenCell/biofile-segmentation/commit/afa8352834857e011c80efed5a5b39c564469d10))


### Documentation

* **reproducibility:** point the manifests, training recipes and guides at the public data release ([#987](https://github.com/AllenCell/biofile-segmentation/issues/987)) ([eef7c29](https://github.com/AllenCell/biofile-segmentation/commit/eef7c29f1f07677c000ec825de60cc8d3e8dea48))
* **training:** bring the label-free time-lapse guide up to date with the retrains and the runs that did not help ([#983](https://github.com/AllenCell/biofile-segmentation/issues/983)) ([1fd456b](https://github.com/AllenCell/biofile-segmentation/commit/1fd456b9d786724fd1cdc691592b9cf7520a4a91))
* **workflows:** regenerate HTML [skip ci] ([06f55fe](https://github.com/AllenCell/biofile-segmentation/commit/06f55fe486fd7914c2dd0f1e0cd7b81eade1c645))
* **workflows:** regenerate HTML [skip ci] ([1c4d596](https://github.com/AllenCell/biofile-segmentation/commit/1c4d5965bad4f4e3b8c15a119682f2c9d615d3f8))
* **workflows:** regenerate HTML [skip ci] ([6debf06](https://github.com/AllenCell/biofile-segmentation/commit/6debf06533d1128997db115d18fa3d8425063733))
* **workflows:** regenerate HTML [skip ci] ([224df0f](https://github.com/AllenCell/biofile-segmentation/commit/224df0fff735d5a650013dc5a6816c96ced03a26))

## [2.45.1](https://github.com/AllenCell/biofile-segmentation/compare/v2.45.0...v2.45.1) (2026-12-09)


### Fixed

* **training:** make the l1_msssim warm-up as long as it is set, and keep evaluation out of it ([#979](https://github.com/AllenCell/biofile-segmentation/issues/979)) ([40fa7cb](https://github.com/AllenCell/biofile-segmentation/commit/40fa7cbe04b0a64e2de5f0da0a533aa43ff5bb31))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([fe6e87b](https://github.com/AllenCell/biofile-segmentation/commit/fe6e87b08b99355ac25c5c88e3400c4bcaaa2874))

## [2.45.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.44.5...v2.45.0) (2026-12-08)


### Added

* **training:** label-free time-lapse project builder, dim-light augmentation, weight averaging and test-time augmentation ([#975](https://github.com/AllenCell/biofile-segmentation/issues/975)) ([6f6b467](https://github.com/AllenCell/biofile-segmentation/commit/6f6b467b6c077075f4392a78afc7e303c5976f10))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([afeaf06](https://github.com/AllenCell/biofile-segmentation/commit/afeaf06162e445a115fe725c9cbef8aa7fd32bff))

## [2.44.5](https://github.com/AllenCell/biofile-segmentation/compare/v2.44.4...v2.44.5) (2026-12-08)


### Documentation

* **workflows:** regenerate HTML [skip ci] ([8b04444](https://github.com/AllenCell/biofile-segmentation/commit/8b0444431f3aa711b9de4a0695af52d3e0a7cbef))

## [2.44.4](https://github.com/AllenCell/biofile-segmentation/compare/v2.44.3...v2.44.4) (2026-12-08)


### Fixed

* **reproducibility:** follow the two archive folders renamed out of Users/derekt ([#972](https://github.com/AllenCell/biofile-segmentation/issues/972)) ([efef24c](https://github.com/AllenCell/biofile-segmentation/commit/efef24c4c6907be4458233651cc63b322268644b))
* **reproducibility:** take moved raw URLs from the bucket listing, not FMS metadata ([#971](https://github.com/AllenCell/biofile-segmentation/issues/971)) ([2832b54](https://github.com/AllenCell/biofile-segmentation/commit/2832b54a4879a70acf9eb3bcefaf6b49a514f1f7))
* skip-if-exists no longer passes over a partly finished tracking or segmentation stage ([#969](https://github.com/AllenCell/biofile-segmentation/issues/969)) ([97b42dd](https://github.com/AllenCell/biofile-segmentation/commit/97b42ddb9166cc1939a0f71a58c78145f9b6e1b2))


### Documentation

* bring README and docs up to v2.44.2 and keep the version and counts in step ([#964](https://github.com/AllenCell/biofile-segmentation/issues/964)) ([3e9e519](https://github.com/AllenCell/biofile-segmentation/commit/3e9e5190f2336205505e8a111a99a8694bbb8037))
* **workflows:** regenerate HTML [skip ci] ([4036c90](https://github.com/AllenCell/biofile-segmentation/commit/4036c90aa08ffe164442896dbba739efb9472f90))

## [2.44.3](https://github.com/AllenCell/biofile-segmentation/compare/v2.44.2...v2.44.3) (2026-12-06)


### Fixed

* **tracking:** find intensity images in symlinked scene folders and write geff metadata in a fixed order ([#962](https://github.com/AllenCell/biofile-segmentation/issues/962)) ([2529bc3](https://github.com/AllenCell/biofile-segmentation/commit/2529bc3edaa54ddbe767b304639241dd88136430))
* **tracking:** remove the gap distance settings that tracking never read ([#963](https://github.com/AllenCell/biofile-segmentation/issues/963)) ([ccd9df4](https://github.com/AllenCell/biofile-segmentation/commit/ccd9df4e86355a14b967754f62fbc60fc1bf631a))
* **ui:** show which pipeline stage is running and progress within a volume during segmentation ([#967](https://github.com/AllenCell/biofile-segmentation/issues/967)) ([7b99aa9](https://github.com/AllenCell/biofile-segmentation/commit/7b99aa93013c2e39cc89cd6839fc6582e1a84a28))
* **ui:** stop counting a stage as done when its re-run fails ([#968](https://github.com/AllenCell/biofile-segmentation/issues/968)) ([22e7f24](https://github.com/AllenCell/biofile-segmentation/commit/22e7f243e4a68cd71b92e6675a344f5d3730638b))


### Documentation

* **reproducibility:** pin the tracker version for the Figure 6 and TRIF records ([#966](https://github.com/AllenCell/biofile-segmentation/issues/966)) ([8f3341b](https://github.com/AllenCell/biofile-segmentation/commit/8f3341bf8f9c0dced8c7f17677fd7e631d96d4c1))
* **workflows:** regenerate HTML [skip ci] ([8a67368](https://github.com/AllenCell/biofile-segmentation/commit/8a67368df2b79a31ab606499ba579552e0ea4694))

## [2.44.2](https://github.com/AllenCell/biofile-segmentation/compare/v2.44.1...v2.44.2) (2026-12-04)


### Fixed

* **deps:** cap opentelemetry-api below 1.46 until fastapi supports it ([#961](https://github.com/AllenCell/biofile-segmentation/issues/961)) ([98bf779](https://github.com/AllenCell/biofile-segmentation/commit/98bf7795be640582b88946820c08b171fe4a40a9))
* **features:** take GPU 3D second moments in float64 ([#958](https://github.com/AllenCell/biofile-segmentation/issues/958)) ([929c71d](https://github.com/AllenCell/biofile-segmentation/commit/929c71d0901d151a9cd9e70ba22dbd7f9d7b2f55)), closes [#957](https://github.com/AllenCell/biofile-segmentation/issues/957)
* **ui:** warm cuBLAS before CuPy in the installed GUI entrypoint ([#959](https://github.com/AllenCell/biofile-segmentation/issues/959)) ([166949c](https://github.com/AllenCell/biofile-segmentation/commit/166949c220569958dd6e4f3f8d723c394b6fa7a6))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([a979b71](https://github.com/AllenCell/biofile-segmentation/commit/a979b71d90fc49dc90267be5d52299edeaddc649))

## [2.44.1](https://github.com/AllenCell/biofile-segmentation/compare/v2.44.0...v2.44.1) (2026-12-03)


### Fixed

* **features:** give flat structure objects nan elongation wherever they sit ([#953](https://github.com/AllenCell/biofile-segmentation/issues/953)) ([a85e56e](https://github.com/AllenCell/biofile-segmentation/commit/a85e56e5d17ad51f39f9a6139dbd050cced4962c)), closes [#952](https://github.com/AllenCell/biofile-segmentation/issues/952)


### Documentation

* **reproducibility:** point at BFS_paper_2026_not_released for archive files that are not released ([#954](https://github.com/AllenCell/biofile-segmentation/issues/954)) ([07856f2](https://github.com/AllenCell/biofile-segmentation/commit/07856f2004b05def7a3a634d09684f26943fc5f5))
* **reproducibility:** the Figure 5 tier-2 check run is in BFS_paper_2026_not_released ([#956](https://github.com/AllenCell/biofile-segmentation/issues/956)) ([1ab4379](https://github.com/AllenCell/biofile-segmentation/commit/1ab43793dd98360768f4069c779c869629843a84))
* **workflows:** regenerate HTML [skip ci] ([6f31a84](https://github.com/AllenCell/biofile-segmentation/commit/6f31a84713663122264a8b3dfd621d629c2dd164))

## [2.44.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.43.0...v2.44.0) (2026-12-02)


### Added

* **segmentation:** add SubCellSeg as a third structure segmentation engine ([#950](https://github.com/AllenCell/biofile-segmentation/issues/950)) ([6eaa8a9](https://github.com/AllenCell/biofile-segmentation/commit/6eaa8a91bfd69194a9ad26883898af9478ce08b1))


### Fixed

* **scripts:** take the rechunk output path from RECHUNK_OUTPUT_PATH ([#951](https://github.com/AllenCell/biofile-segmentation/issues/951)) ([4663264](https://github.com/AllenCell/biofile-segmentation/commit/46632648e19c0647e325e6b1dade86428a6ee810))


### Documentation

* **reproducibility:** reproduce main Figures 1-7 and every supplementary figure and table ([#841](https://github.com/AllenCell/biofile-segmentation/issues/841)) ([4d90099](https://github.com/AllenCell/biofile-segmentation/commit/4d900996df8db3974dbb0fd6a7a6a95551875dcd))
* split CLAUDE.md into nested per-area files; record the 5090 workstation ([#948](https://github.com/AllenCell/biofile-segmentation/issues/948)) ([cc3e2cc](https://github.com/AllenCell/biofile-segmentation/commit/cc3e2cca0c68599bc6b6970dc154465bc81408ef))

## [2.43.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.42.2...v2.43.0) (2026-12-01)


### Added

* **preprocessing:** label-free temporal context (lf_temporal_context) ([#942](https://github.com/AllenCell/biofile-segmentation/issues/942)) ([ac16094](https://github.com/AllenCell/biofile-segmentation/commit/ac16094261d1f3ae33f513cfcf338d2600496373))
* **preprocessing:** resample label-free input to the model's z spacing ([#939](https://github.com/AllenCell/biofile-segmentation/issues/939)) ([ca9f7a3](https://github.com/AllenCell/biofile-segmentation/commit/ca9f7a399b5742ecd4ef372f6e62e4c0ab12cf56))


### Fixed

* **preprocessing:** raise instead of extracting full-frame when crop detection fails ([#944](https://github.com/AllenCell/biofile-segmentation/issues/944)) ([bc0e7b0](https://github.com/AllenCell/biofile-segmentation/commit/bc0e7b050def9807538aa5b3823716205ac42fca))
* **tracking:** keep a refused swap's released match on one track ([#945](https://github.com/AllenCell/biofile-segmentation/issues/945)) ([16aeff8](https://github.com/AllenCell/biofile-segmentation/commit/16aeff88ad7de8c9cfcc539c3a4948a8bacfe066))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([8a22dd6](https://github.com/AllenCell/biofile-segmentation/commit/8a22dd6b86b186e318e60122c2bbca24c7b6bfff))


### Testing

* **tracking:** leave GPU histogram scratch out of the sparse-volume memory guard ([#946](https://github.com/AllenCell/biofile-segmentation/issues/946)) ([2fe9246](https://github.com/AllenCell/biofile-segmentation/commit/2fe9246b0fc5ada903019141c57495d49fb9c007))


### CI/CD

* one BLAS/OpenMP/numba thread per xdist worker in Test (Linux) and Test (Windows) ([#947](https://github.com/AllenCell/biofile-segmentation/issues/947)) ([421e09b](https://github.com/AllenCell/biofile-segmentation/commit/421e09b716ef6bddded890c1e1af6db568b4e086))

## [2.42.2](https://github.com/AllenCell/biofile-segmentation/compare/v2.42.1...v2.42.2) (2026-11-25)


### Fixed

* **cli:** parse comma-list arguments that Fire has already split into a tuple ([#938](https://github.com/AllenCell/biofile-segmentation/issues/938)) ([b78e835](https://github.com/AllenCell/biofile-segmentation/commit/b78e835f4ea9403c6142a28716f0ccdcfbb188d0))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([f5d5386](https://github.com/AllenCell/biofile-segmentation/commit/f5d53863967ab5ea17186e394683c75a0e696463))

## [2.42.1](https://github.com/AllenCell/biofile-segmentation/compare/v2.42.0...v2.42.1) (2026-11-21)


### Documentation

* **workflows:** regenerate HTML [skip ci] ([bb671f2](https://github.com/AllenCell/biofile-segmentation/commit/bb671f2ee693da693a34c0cc8f82be1369a7069e))


### CI/CD

* prune untagged build layers in the docker runner cleanup ([#936](https://github.com/AllenCell/biofile-segmentation/issues/936)) ([bdaa5f7](https://github.com/AllenCell/biofile-segmentation/commit/bdaa5f73ac67ece44816e2e32eca09547abbd8f0))

## [2.42.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.41.0...v2.42.0) (2026-11-19)


### Added

* **plugins:** Cell Sorting Kinetics assigns populations from channel intensities and reads BFS features tables ([#929](https://github.com/AllenCell/biofile-segmentation/issues/929)) ([4830bfb](https://github.com/AllenCell/biofile-segmentation/commit/4830bfb0f99098ec2b77e1a9270abb382b6c8325))
* **recipes:** every training recipe checked against its real data, with assistant guidance to run it ([#933](https://github.com/AllenCell/biofile-segmentation/issues/933)) ([4ebdba2](https://github.com/AllenCell/biofile-segmentation/commit/4ebdba254ab1865630c8fc4e8c4f424da08089e2))
* **recipes:** ship a full file list and named examples with every training recipe ([#922](https://github.com/AllenCell/biofile-segmentation/issues/922)) ([16af30b](https://github.com/AllenCell/biofile-segmentation/commit/16af30b61410e63941736f8e41938c132ac46486))
* **segmentation:** load custom Cellpose weights from a URL, verified and cached ([#927](https://github.com/AllenCell/biofile-segmentation/issues/927)) ([d7a92ff](https://github.com/AllenCell/biofile-segmentation/commit/d7a92ff504d028d71d2b5ef340b2a9a03916c9b2))
* **ui:** Data Viewer overhaul with view modes, curve fits, batch-effect QC and assistant analysis ([#905](https://github.com/AllenCell/biofile-segmentation/issues/905)) ([28753d4](https://github.com/AllenCell/biofile-segmentation/commit/28753d4e8ddfc4738eb4e29a64304239ab6a5e7b))
* **ui:** the assistant counts tracks and reads plugin output tables ([#935](https://github.com/AllenCell/biofile-segmentation/issues/935)) ([25f08e3](https://github.com/AllenCell/biofile-segmentation/commit/25f08e3422631ebf56f515b26e2c67eff800c1b3))


### Fixed

* **cli:** a wider timepoint range re-runs the project-scoped batch stages ([#924](https://github.com/AllenCell/biofile-segmentation/issues/924)) ([2059f9a](https://github.com/AllenCell/biofile-segmentation/commit/2059f9a77da49b7d59d5f2f6a0a732832af83bad))
* **cli:** bfs segment --input_path &lt;preprocessed folder&gt; segments the folder it is given ([#907](https://github.com/AllenCell/biofile-segmentation/issues/907)) ([c4e094b](https://github.com/AllenCell/biofile-segmentation/commit/c4e094bbe84b567090d8e22bb5cab23ded546eb4))
* **config:** preflight plans the dual nuclei merged channel ([#928](https://github.com/AllenCell/biofile-segmentation/issues/928)) ([1c5771b](https://github.com/AllenCell/biofile-segmentation/commit/1c5771b8dcdd0d29e124cd53893db2065bb455ae))
* **features:** a features run that writes no table is not checkpointed as done ([#934](https://github.com/AllenCell/biofile-segmentation/issues/934)) ([1488d30](https://github.com/AllenCell/biofile-segmentation/commit/1488d305a7698a3eea4df0a010df1ff66440ce0f))
* **features:** GPU and CellProfiler features measure the mask their compartment names ([#925](https://github.com/AllenCell/biofile-segmentation/issues/925)) ([ebf18b5](https://github.com/AllenCell/biofile-segmentation/commit/ebf18b564a580451b84f32117ff05c370bfd9519))
* **io:** a stopped multi-position ND2 timelapse keeps every position ([#923](https://github.com/AllenCell/biofile-segmentation/issues/923)) ([49dac4b](https://github.com/AllenCell/biofile-segmentation/commit/49dac4ba0872ef261e413a725fc70d36f203ad29))
* **io:** parallel reads of a remote CZI no longer corrupt the heap on Linux ([#931](https://github.com/AllenCell/biofile-segmentation/issues/931)) ([091a76f](https://github.com/AllenCell/biofile-segmentation/commit/091a76ffe3bc0ba901aca57145ec08c790e6d79a))
* **plugins:** Cell Sorting Kinetics reads the project's own features table when its path is blank ([#932](https://github.com/AllenCell/biofile-segmentation/issues/932)) ([a8d8ed3](https://github.com/AllenCell/biofile-segmentation/commit/a8d8ed30182aad9df07df61dfeed0f4bc31c4e09))
* **recipes:** run ids and exported recipes no longer carry the host name ([#919](https://github.com/AllenCell/biofile-segmentation/issues/919)) ([51c3a5e](https://github.com/AllenCell/biofile-segmentation/commit/51c3a5e59bc281137db9e69e87d49f3019d855f7))
* **tracking:** detect the lattice profile from remote CZI, OME-TIFF and OME-Zarr inputs ([#926](https://github.com/AllenCell/biofile-segmentation/issues/926)) ([770933b](https://github.com/AllenCell/biofile-segmentation/commit/770933bb4de9024a35b0ddf8846d733965eba4d3))
* **tracking:** volume mitosis detector takes only newborn daughters of a mother whose track ended ([#921](https://github.com/AllenCell/biofile-segmentation/issues/921)) ([64f4bf5](https://github.com/AllenCell/biofile-segmentation/commit/64f4bf5dc52127fdbdfe46bc550dcfd550565f5a))
* **tracking:** warn when the sliding-window tracker ignores volume-mitosis settings ([#920](https://github.com/AllenCell/biofile-segmentation/issues/920)) ([d058d06](https://github.com/AllenCell/biofile-segmentation/commit/d058d0693a5fde9e93b732c1692a81bd0c87c668))
* **ui:** a pipeline run detached during its last stage no longer blocks Claude after that stage ends ([#918](https://github.com/AllenCell/biofile-segmentation/issues/918)) ([10a424c](https://github.com/AllenCell/biofile-segmentation/commit/10a424c2eb182b5f45c9dc6cee0f7cde891a6afa))
* **ui:** assistant applies any tracking profile by name and counts tracked masks where tracking writes them ([#915](https://github.com/AllenCell/biofile-segmentation/issues/915)) ([d94f4a6](https://github.com/AllenCell/biofile-segmentation/commit/d94f4a68db5bfc73217be53206baca20be30ebef))
* **ui:** assistant request limit defaults to 6 h and can be switched off ([#917](https://github.com/AllenCell/biofile-segmentation/issues/917)) ([d3e2e8c](https://github.com/AllenCell/biofile-segmentation/commit/d3e2e8c3637e00b9d102f43f0b835c7389cbc924))
* **ui:** import the assistant package without mcp again ([#916](https://github.com/AllenCell/biofile-segmentation/issues/916)) ([d51aae2](https://github.com/AllenCell/biofile-segmentation/commit/d51aae2d6632eecbd7cabe0c2a23ec3bd6791e5f))
* **ui:** the assistant's status shows the file list's scenes and timepoints ([#930](https://github.com/AllenCell/biofile-segmentation/issues/930)) ([8aba5c4](https://github.com/AllenCell/biofile-segmentation/commit/8aba5c4ba94a20096b185cefcdcc46d4b7964842))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([77f2c36](https://github.com/AllenCell/biofile-segmentation/commit/77f2c360db7573db0cb27ebcdebb4954249a5ed9))
* **workflows:** regenerate HTML [skip ci] ([1f79d49](https://github.com/AllenCell/biofile-segmentation/commit/1f79d49aa3301921c4e1a6a9ee975bec94a20df1))

## [2.41.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.40.0...v2.41.0) (2026-11-11)


### Added

* **classification:** train-fraction subsampling for the classifier benchmark (label-efficiency curves) ([#897](https://github.com/AllenCell/biofile-segmentation/issues/897)) ([3de5d04](https://github.com/AllenCell/biofile-segmentation/commit/3de5d04b214c5c7837e1aba05d9f1d000c41f7e9))
* **preprocessing:** add selfcal_reference_tp to pin the timepoint the selfcal recast is measured on ([#902](https://github.com/AllenCell/biofile-segmentation/issues/902)) ([c19af91](https://github.com/AllenCell/biofile-segmentation/commit/c19af91cdf5d1d10cbf2433ac41bfaf10cab4a72))


### Fixed

* **docker:** keep mahotas/tests so cp_measure imports in the image ([#904](https://github.com/AllenCell/biofile-segmentation/issues/904)) ([9bd6ef4](https://github.com/AllenCell/biofile-segmentation/commit/9bd6ef4cc1326c10382e0b0a6b4d2e038e610c0b))
* **preprocessing:** stop the occupancy floor cancelling the z-attenuation debris clamp ([#900](https://github.com/AllenCell/biofile-segmentation/issues/900)) ([1002190](https://github.com/AllenCell/biofile-segmentation/commit/10021906b9f59170371f07b26f9dbe8bb62abe05))
* **tracking:** return stolen daughters when the mother's drop is a frame off the birth ([#903](https://github.com/AllenCell/biofile-segmentation/issues/903)) ([f75a19f](https://github.com/AllenCell/biofile-segmentation/commit/f75a19f2c0047dc8cc40d746e092d5792407740a))


### Documentation

* update CLAUDE.md torch index note to cu134 and add WSL GPU smoke-test notes ([#898](https://github.com/AllenCell/biofile-segmentation/issues/898)) ([83c75d0](https://github.com/AllenCell/biofile-segmentation/commit/83c75d0de032ce03ceeab817855bad6a20b6aa5e))
* **workflows:** regenerate HTML [skip ci] ([014b744](https://github.com/AllenCell/biofile-segmentation/commit/014b7447867d6ff6f1268e3e28c3f15ceea30628))

## [2.40.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.39.0...v2.40.0) (2026-11-07)


### Added

* **classification:** CellDINO-3D embedding backend and classifier benchmark for the mitotic head-to-head ([#884](https://github.com/AllenCell/biofile-segmentation/issues/884)) ([0dcf8c1](https://github.com/AllenCell/biofile-segmentation/commit/0dcf8c1240482b6d5b05f511a840a9f0e0deb469))
* **classification:** scene-grouped cross-validation and ranked importance CSV in the report ([#878](https://github.com/AllenCell/biofile-segmentation/issues/878)) ([1114865](https://github.com/AllenCell/biofile-segmentation/commit/1114865452d3ca4f6708d53d5b1058dac12a65a6))
* **features:** Cell Painting plate schema, DINOv2 embedding features and profiling stage ([#877](https://github.com/AllenCell/biofile-segmentation/issues/877)) ([4019cf7](https://github.com/AllenCell/biofile-segmentation/commit/4019cf7cf87eef7fdaaebde9a04aac8323944b05))
* **installer:** one cp314t wheel set - TensorRT 11.4, google-crc32c, duckdb 2.0, centrosome 1.3.4 ([#888](https://github.com/AllenCell/biofile-segmentation/issues/888)) ([1f6ba18](https://github.com/AllenCell/biofile-segmentation/commit/1f6ba18df53146273fb5912672abe20c786748fa))
* **io:** S-BIAD2254 3-D spheroid Cell Painting mirror and z-stack plate loader ([#881](https://github.com/AllenCell/biofile-segmentation/issues/881)) ([4e6ae27](https://github.com/AllenCell/biofile-segmentation/commit/4e6ae274365e66a0f23742af80e8e863940edb85))
* plate schema, Cell Painting loader, and 2-D images through every stage ([#879](https://github.com/AllenCell/biofile-segmentation/issues/879)) ([9836398](https://github.com/AllenCell/biofile-segmentation/commit/98363987758e943434cbf185d69f117710ffb6a4))
* **ui:** embedding parameters, feature-family picker and classifier benchmark in the GUI ([#890](https://github.com/AllenCell/biofile-segmentation/issues/890)) ([a649176](https://github.com/AllenCell/biofile-segmentation/commit/a6491766d9cb9c0f9d1a6b13c80b810583fc004d))
* **ui:** let the Claude assistant set page widgets and press most buttons ([#886](https://github.com/AllenCell/biofile-segmentation/issues/886)) ([7e7f7d5](https://github.com/AllenCell/biofile-segmentation/commit/7e7f7d5978c221bebc64f0b7ee60877a65913f7d))


### Fixed

* **deps:** hold pyside6 at 6.11.2 until cp314t 6.11.3 wheels exist ([#870](https://github.com/AllenCell/biofile-segmentation/issues/870)) ([1c7ce6f](https://github.com/AllenCell/biofile-segmentation/commit/1c7ce6f6cbdd1dfc4f33f37c6d16ad88bcbe742b))
* **features:** exact 3D GPU ConvexArea, Solidity and FilledArea ([#893](https://github.com/AllenCell/biofile-segmentation/issues/893)) ([3982309](https://github.com/AllenCell/biofile-segmentation/commit/3982309893c853804236ccb380446f1a6ff12a40))
* **installer:** Windows installer builds again, install.sh on 3.14/3.14t, TensorRT guard on 3.14t ([#894](https://github.com/AllenCell/biofile-segmentation/issues/894)) ([9785538](https://github.com/AllenCell/biofile-segmentation/commit/9785538734555098358e1cb0e4249ae64e5a8fc0))
* **memory:** size every host-RAM budget from the container's memory limit ([#873](https://github.com/AllenCell/biofile-segmentation/issues/873)) ([a591df1](https://github.com/AllenCell/biofile-segmentation/commit/a591df14a498d737552a2c8b854998b732a59b9c))
* **preprocessing:** compute a blank crop box for headless TIFF inputs ([#880](https://github.com/AllenCell/biofile-segmentation/issues/880)) ([b7631c8](https://github.com/AllenCell/biofile-segmentation/commit/b7631c8e31cce970ac84aa6f6f54df7eea7cfc71))
* **preprocessing:** pin the CP3 denoise subprocess to the parent's physical GPU ([#872](https://github.com/AllenCell/biofile-segmentation/issues/872)) ([fe77caf](https://github.com/AllenCell/biofile-segmentation/commit/fe77caf1fcf47c2005d21f66e0f80d4c72a8f542))
* **preprocessing:** retry the dynamic-adjustment record when os.replace is refused ([#892](https://github.com/AllenCell/biofile-segmentation/issues/892)) ([ee68bc4](https://github.com/AllenCell/biofile-segmentation/commit/ee68bc4ec4ca15ceed16b03e32794f9bbdfa3f3f))
* **segmentation:** stitch threshold params reach Cellpose; S-BIAD2254 PB000137 run record ([#882](https://github.com/AllenCell/biofile-segmentation/issues/882)) ([b1f202f](https://github.com/AllenCell/biofile-segmentation/commit/b1f202f0a1ba18abf38e35c26283233064fae819))
* **ui:** contact-sheet export no longer freezes napari or wastes ~10 s per volume ([#883](https://github.com/AllenCell/biofile-segmentation/issues/883)) ([d6b87c4](https://github.com/AllenCell/biofile-segmentation/commit/d6b87c4ca18a5e382025b0d6e7dc569cd79eed15))
* **ui:** load the tracked layer whatever the mask pick order; survive unreadable links in Postprocess ([#885](https://github.com/AllenCell/biofile-segmentation/issues/885)) ([19775b6](https://github.com/AllenCell/biofile-segmentation/commit/19775b65afddcccb73e7ac976e0b01219815e5b2))
* **ui:** View Predictions select-all and nuclei colouring by predicted class ([#876](https://github.com/AllenCell/biofile-segmentation/issues/876)) ([5e90101](https://github.com/AllenCell/biofile-segmentation/commit/5e90101a44196a97428b6057c7459c936be37457))


### Documentation

* **classification:** trained CellDINO-3D head-to-head results on the mitotic benchmark page ([#896](https://github.com/AllenCell/biofile-segmentation/issues/896)) ([3c69b4b](https://github.com/AllenCell/biofile-segmentation/commit/3c69b4bf09418248ac244d74be0994bb638e26c4))
* link label-free fine-tuning pages from the User Guide ([#874](https://github.com/AllenCell/biofile-segmentation/issues/874)) ([f7b0965](https://github.com/AllenCell/biofile-segmentation/commit/f7b0965a364c74167c2028dd0fdd72effe5d7015))
* **workflows:** regenerate HTML [skip ci] ([22a6bd3](https://github.com/AllenCell/biofile-segmentation/commit/22a6bd389e2fa4c28666eaa5872bdf1f46403d08))


### Testing

* isolate the embeddings-tab session state and fix the CZI reader-pool flake ([#895](https://github.com/AllenCell/biofile-segmentation/issues/895)) ([3bc235b](https://github.com/AllenCell/biofile-segmentation/commit/3bc235b574445006c22d3790b3ad85346ed0c2e7))
* **tracking:** stop the frame_stream reference helper allocating a 32 GiB histogram ([#891](https://github.com/AllenCell/biofile-segmentation/issues/891)) ([cf26539](https://github.com/AllenCell/biofile-segmentation/commit/cf26539990456bc013b764c4222fa41fc0ccf2b7))

## [2.39.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.38.0...v2.39.0) (2026-10-30)


### Added

* **recipes:** validate the recipe library against public example datasets ([#862](https://github.com/AllenCell/biofile-segmentation/issues/862)) ([45ecea8](https://github.com/AllenCell/biofile-segmentation/commit/45ecea8c165f351627e0578faf36bb28679f4a78))


### Fixed

* **features:** port Costes to cp_measure 0.3; the &lt;0.3 cap from [#864](https://github.com/AllenCell/biofile-segmentation/issues/864) stays until its own re-lock ([#867](https://github.com/AllenCell/biofile-segmentation/issues/867)) ([dc26983](https://github.com/AllenCell/biofile-segmentation/commit/dc26983c554cfe525e5fe8093f9407765ba80f95))
* **segmentation:** make TensorRT engines match PyTorch; TensorRT 11.4 + torch 2.15 ([#864](https://github.com/AllenCell/biofile-segmentation/issues/864)) ([defadd9](https://github.com/AllenCell/biofile-segmentation/commit/defadd9e6cc561e2b37fd8c3c4d491e2b65c4849))
* **ui:** show objects in the Data Viewer for projects without tracking ([#868](https://github.com/AllenCell/biofile-segmentation/issues/868)) ([4d728c5](https://github.com/AllenCell/biofile-segmentation/commit/4d728c5c6ac7c9f8c21c6e604af6a9c091ae19b7))


### Documentation

* bring the README and roadmap up to date with v2.38 ([#863](https://github.com/AllenCell/biofile-segmentation/issues/863)) ([5c2ecb2](https://github.com/AllenCell/biofile-segmentation/commit/5c2ecb234c208abd9f134d1212e3e9b67b867090))
* **workflows:** regenerate HTML [skip ci] ([64c268c](https://github.com/AllenCell/biofile-segmentation/commit/64c268cbb0f6854e677ec1eecdce70e6e4f728b4))
* **workflows:** regenerate HTML [skip ci] ([3ccace7](https://github.com/AllenCell/biofile-segmentation/commit/3ccace757363e220e4422e83311ab885e066efab))

## [2.38.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.37.2...v2.38.0) (2026-10-28)


### Added

* **recipes:** ship reviewed assistant guidance with workflow recipes ([#856](https://github.com/AllenCell/biofile-segmentation/issues/856)) ([a8f405e](https://github.com/AllenCell/biofile-segmentation/commit/a8f405eee2e2e3ff61dce825b538cc5e5752a04f))
* **segmentation:** fit the Cellpose batch to the GPU's memory ([#843](https://github.com/AllenCell/biofile-segmentation/issues/843)) ([4d7ed14](https://github.com/AllenCell/biofile-segmentation/commit/4d7ed149b4b2f3a94996f666082a930d7b62c4fb))
* **segmentation:** honour seg_roi_timeout in the in-RAM and out-of-core ROI paths ([#853](https://github.com/AllenCell/biofile-segmentation/issues/853)) ([86f889a](https://github.com/AllenCell/biofile-segmentation/commit/86f889a1b8d91686c89d3d14cb935bc35b75bb08))
* **segmentation:** opt-in mitotic mask correction for strongly anisotropic nuclei ([#848](https://github.com/AllenCell/biofile-segmentation/issues/848)) ([60d8078](https://github.com/AllenCell/biofile-segmentation/commit/60d8078518f2ae7f630b114ac381c4fac9b25ac0))
* **segmentation:** size the out-of-core RAM budget from available RAM ([#858](https://github.com/AllenCell/biofile-segmentation/issues/858)) ([57e685e](https://github.com/AllenCell/biofile-segmentation/commit/57e685e804a3c0504834e19b67568a638856bc42))
* **segmentation:** stream the fragment merge over z-slabs and run it out of core ([#844](https://github.com/AllenCell/biofile-segmentation/issues/844)) ([a16db1a](https://github.com/AllenCell/biofile-segmentation/commit/a16db1a7d028f184e2da35e52bd817ee04713502))
* **tracking:** mitotic resplit gate, mouse_organoid profile and lineage override ([#830](https://github.com/AllenCell/biofile-segmentation/issues/830)) ([d41ef71](https://github.com/AllenCell/biofile-segmentation/commit/d41ef715471bccbb4c14a10a31612486eba84501))
* **training:** cut, review and stage Cellpose fine-tuning crops ([#835](https://github.com/AllenCell/biofile-segmentation/issues/835)) ([2a8a53e](https://github.com/AllenCell/biofile-segmentation/commit/2a8a53ed248473a4966b078b491b1da509be1c9e))
* **ui:** full lineage tree view in the Data Viewer ([#828](https://github.com/AllenCell/biofile-segmentation/issues/828)) ([e2ed810](https://github.com/AllenCell/biofile-segmentation/commit/e2ed810e8a74c21b147f2dfc02d05ff30f4b6681))
* **visualization:** add shared membrane boundary annotation in napari ([#846](https://github.com/AllenCell/biofile-segmentation/issues/846)) ([f30b1d2](https://github.com/AllenCell/biofile-segmentation/commit/f30b1d277f1c1436dcd4a376d6580aec6c1ba706))


### Fixed

* **beaker:** run BFS on AI Hub clusters and bake dinov3, models and classifiers into the image ([#837](https://github.com/AllenCell/biofile-segmentation/issues/837)) ([3f81b39](https://github.com/AllenCell/biofile-segmentation/commit/3f81b39b8c04ca5a9026a8f7c2365862f5c94395))
* **docker:** require cuda&gt;=13.0 so 580-series driver hosts can run the image ([#845](https://github.com/AllenCell/biofile-segmentation/issues/845)) ([f822c1b](https://github.com/AllenCell/biofile-segmentation/commit/f822c1b2769243649d2130e946bc744a7cf1c805))
* OME-Zarr frame interval, assistant connection drops, and project state carried across imports and new projects ([#859](https://github.com/AllenCell/biofile-segmentation/issues/859)) ([454c51a](https://github.com/AllenCell/biofile-segmentation/commit/454c51a4d9b290ea5c45a2f862f2462f601ed286))
* **preprocessing:** honour denoise_model on the multi-GPU denoise path ([#826](https://github.com/AllenCell/biofile-segmentation/issues/826)) ([6f6f419](https://github.com/AllenCell/biofile-segmentation/commit/6f6f419632bf97f76849cede1a60e7aee858b6aa))
* **segmentation:** add seg_roi_extend_dim_edges so runs made before [#825](https://github.com/AllenCell/biofile-segmentation/issues/825) reproduce their ROI ([#857](https://github.com/AllenCell/biofile-segmentation/issues/857)) ([568fced](https://github.com/AllenCell/biofile-segmentation/commit/568fced4e5e163a653229a8352d03687ce9295e6))
* **segmentation:** make the manual ROI threshold method apply a threshold ([#829](https://github.com/AllenCell/biofile-segmentation/issues/829)) ([4b0c015](https://github.com/AllenCell/biofile-segmentation/commit/4b0c015f231de5a21d435fbbf90518c815ce67bb))
* **segmentation:** replay the TensorRT timing cache so a rebuilt engine reproduces its output ([#834](https://github.com/AllenCell/biofile-segmentation/issues/834)) ([f1d7478](https://github.com/AllenCell/biofile-segmentation/commit/f1d747833569a21d431a1106536bc01c1c6bdec8))
* **segmentation:** write mask TIFFs as BigTIFF when the volume passes 4 GiB ([#850](https://github.com/AllenCell/biofile-segmentation/issues/850)) ([22bd12e](https://github.com/AllenCell/biofile-segmentation/commit/22bd12e6f502999e3ce49f1e91d48ad4f3016415))
* **tools:** stop labelfree_train putting bfs2/ on sys.path ([#838](https://github.com/AllenCell/biofile-segmentation/issues/838)) ([1322419](https://github.com/AllenCell/biofile-segmentation/commit/13224196181faca1442d0e9750f00cb0356579a2))
* tracked-mask lineage consistency ([#842](https://github.com/AllenCell/biofile-segmentation/issues/842)) ([2f8bea6](https://github.com/AllenCell/biofile-segmentation/commit/2f8bea617d60d9cad425818932c9198cdb52d9f1))
* **tracking:** drop divisions whose daughter re-fuses into its sister, and return stolen daughters ([#849](https://github.com/AllenCell/biofile-segmentation/issues/849)) ([1ad611a](https://github.com/AllenCell/biofile-segmentation/commit/1ad611a15624d46501ae9a347749253a3c674745))
* **tracking:** retry the relabel rename while Windows holds the mask open ([#855](https://github.com/AllenCell/biofile-segmentation/issues/855)) ([a6de2ca](https://github.com/AllenCell/biofile-segmentation/commit/a6de2cacb26e08711cd0fcd845c1b3f982591518))
* **tracking:** write label masks past 4 GiB as BigTIFF, and stop retrying failed writes uncompressed ([#847](https://github.com/AllenCell/biofile-segmentation/issues/847)) ([60d2bcb](https://github.com/AllenCell/biofile-segmentation/commit/60d2bcb7cb020fc706e8b118c5ae4243e8c09513))
* **training:** let bfs train use sparse slices, staged crops and a --planes list ([#836](https://github.com/AllenCell/biofile-segmentation/issues/836)) ([9c11b3c](https://github.com/AllenCell/biofile-segmentation/commit/9c11b3cabb3d6facaa04b8e31d288c74f8168912))
* **training:** stop Cellpose flow targets leaking across touching nuclei ([#833](https://github.com/AllenCell/biofile-segmentation/issues/833)) ([7886c47](https://github.com/AllenCell/biofile-segmentation/commit/7886c4724672efd5868f1ef592da1b9f29489eab))


### Performance

* **segmentation:** write mask TIFFs in 4 MiB strips and upsample OOC pages without np.repeat ([#851](https://github.com/AllenCell/biofile-segmentation/issues/851)) ([4b66ae4](https://github.com/AllenCell/biofile-segmentation/commit/4b66ae47c2e09466cfb51b8d5b9e792d4496fd14))


### Documentation

* **ui:** document moving assistant memory between workstations ([#854](https://github.com/AllenCell/biofile-segmentation/issues/854)) ([3f64f09](https://github.com/AllenCell/biofile-segmentation/commit/3f64f0918862682f0973dcc573c89f1cd2798167))
* **workflows:** regenerate HTML [skip ci] ([c00feb4](https://github.com/AllenCell/biofile-segmentation/commit/c00feb4ad8409ece4e180ff1b08a0b9233bb47d3))


### Testing

* make three tests pass on pytest 9.2.0 ([#852](https://github.com/AllenCell/biofile-segmentation/issues/852)) ([f23bdd9](https://github.com/AllenCell/biofile-segmentation/commit/f23bdd9b2a90e43f612d562495c1cceb44c161ff))

## [2.37.2](https://github.com/AllenCell/biofile-segmentation/compare/v2.37.1...v2.37.2) (2026-10-10)


### Fixed

* **segmentation:** segment jobs survive leaving the page, use both GPUs for one file, and keep dim tissue edges in the ROI ([#825](https://github.com/AllenCell/biofile-segmentation/issues/825)) ([117f1e9](https://github.com/AllenCell/biofile-segmentation/commit/117f1e9c0d44a6a0a3fdeda56d7dd845f1d974a8))
* **ui:** native Browse dialogs that start in the project folders, and pages that fill a maximized window ([#823](https://github.com/AllenCell/biofile-segmentation/issues/823)) ([020c13f](https://github.com/AllenCell/biofile-segmentation/commit/020c13f905c466faf2207e15b6955518464853a0))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([287712d](https://github.com/AllenCell/biofile-segmentation/commit/287712db147562b55d833a9e1e1a6546ac98c163))

## [2.37.1](https://github.com/AllenCell/biofile-segmentation/compare/v2.37.0...v2.37.1) (2026-10-09)


### Performance

* **preprocessing:** fit label-free GPU batches to free VRAM on small GPUs ([#821](https://github.com/AllenCell/biofile-segmentation/issues/821)) ([3a632bf](https://github.com/AllenCell/biofile-segmentation/commit/3a632bf3e3f34b4ba37735cf7ad65065be97cc15))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([9fd1c3d](https://github.com/AllenCell/biofile-segmentation/commit/9fd1c3da54cc0eaf9edc47a06902465a16eb6373))

## [2.37.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.36.0...v2.37.0) (2026-10-09)


### Added

* Claude assistant drives the app, learns and gets runs right the first time; genuine cp314t wheels for 3.14t ([#817](https://github.com/AllenCell/biofile-segmentation/issues/817)) ([29749c1](https://github.com/AllenCell/biofile-segmentation/commit/29749c11029137898dd499c9101349f61dc50d56))
* **docker:** TensorRT in both image environments, a persistent engine cache, and a 19 GB image ([#818](https://github.com/AllenCell/biofile-segmentation/issues/818)) ([5cf0b66](https://github.com/AllenCell/biofile-segmentation/commit/5cf0b665e36c87ec2de8377f55bc13b576d5f7b2))


### Fixed

* **api:** make use_3d select 3-D segmentation, honour nuclei_method in REST, report the real version, and correct the CZI docs ([#816](https://github.com/AllenCell/biofile-segmentation/issues/816)) ([3c234d5](https://github.com/AllenCell/biofile-segmentation/commit/3c234d5d860e439208949e3f6cd3d47b40254e75))
* **cli:** honour ignored CLI flags, TensorRT by default, lattice tracking profile, and one source of truth for tracking defaults ([#815](https://github.com/AllenCell/biofile-segmentation/issues/815)) ([4cafb14](https://github.com/AllenCell/biofile-segmentation/commit/4cafb14f7f735cdeb6fb9aaf7acde11488eba8f1))
* fit label-free, segmentation and denoise TensorRT engine builds to 8 GB GPUs ([#820](https://github.com/AllenCell/biofile-segmentation/issues/820)) ([4d95d0a](https://github.com/AllenCell/biofile-segmentation/commit/4d95d0afc0076a2531e881fa0bc086071a29fa9f))
* **installer:** larger controls, open maximized, and confirm a 3.14t choice ([#813](https://github.com/AllenCell/biofile-segmentation/issues/813)) ([d3d8c4a](https://github.com/AllenCell/biofile-segmentation/commit/d3d8c4af2ebb917cde0d4ed859db7f2ce27ecb35))


### Documentation

* bring the README, roadmap and docs site up to date with v2.36 ([#810](https://github.com/AllenCell/biofile-segmentation/issues/810)) ([58aa1c0](https://github.com/AllenCell/biofile-segmentation/commit/58aa1c0cf43ff13992b63269735ab31b7fc4232e))
* step-by-step Claude assistant setup, plain nuclei_method guidance, and the use_3d fix plan ([#812](https://github.com/AllenCell/biofile-segmentation/issues/812)) ([14c0f27](https://github.com/AllenCell/biofile-segmentation/commit/14c0f270896aa4d44e8291e88760fd4e4846c4d0))
* update CLAUDE.md - CI-like env before pushing, relayed-message guard for workers ([#819](https://github.com/AllenCell/biofile-segmentation/issues/819)) ([998566a](https://github.com/AllenCell/biofile-segmentation/commit/998566a67357e4f730b8cccbf23e134d7aeb3de3))
* **workflows:** regenerate HTML [skip ci] ([239975e](https://github.com/AllenCell/biofile-segmentation/commit/239975ea4abea8ddbb824aaad52bcbffa575d27e))
* **workflows:** regenerate HTML [skip ci] ([4b47578](https://github.com/AllenCell/biofile-segmentation/commit/4b475788d10f5d0b2da7c3fa7fe60300e2b98870))
* **workflows:** regenerate HTML [skip ci] ([2547868](https://github.com/AllenCell/biofile-segmentation/commit/2547868281e8ebeebeef69a39159d1f01ac4f3fd))
* **workflows:** regenerate HTML [skip ci] ([ab9b2fe](https://github.com/AllenCell/biofile-segmentation/commit/ab9b2fef4f2b1c10ef1281584ea0abd74d193d43))
* **workflows:** regenerate HTML [skip ci] ([dc2f0bb](https://github.com/AllenCell/biofile-segmentation/commit/dc2f0bbd6d4884c19f6a951f9a1ecfb83c8e3eac))


### CI/CD

* scan for committed secrets with gitleaks ([#814](https://github.com/AllenCell/biofile-segmentation/issues/814)) ([eba5667](https://github.com/AllenCell/biofile-segmentation/commit/eba5667a90ff318e5bf0866864cd138666f6fcf7))

## [2.36.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.35.0...v2.36.0) (2026-10-08)


### Added

* **segmentation:** translation-equivariant Cellpose segmentation, on by default (seg_tile_grid=anchored) ([#806](https://github.com/AllenCell/biofile-segmentation/issues/806)) ([50cc061](https://github.com/AllenCell/biofile-segmentation/commit/50cc06109b075f4837572ea7c040450a47abd7f1))


### Fixed

* **ci:** v2.35.0 release jobs - reclaim the docker runner's disk and survive main moving during dependency sync ([#807](https://github.com/AllenCell/biofile-segmentation/issues/807)) ([1fe3439](https://github.com/AllenCell/biofile-segmentation/commit/1fe343943dea2da44beca18c763ce4f117886f9d))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([99f8b54](https://github.com/AllenCell/biofile-segmentation/commit/99f8b543fb63b2c29e5f2af1dcb90299924610bd))

## [2.35.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.34.0...v2.35.0) (2026-10-07)


### Added

* **cli:** export tracks to luxar and check splat fits per nucleus ([#794](https://github.com/AllenCell/biofile-segmentation/issues/794)) ([6771288](https://github.com/AllenCell/biofile-segmentation/commit/677128839df65483d091e1051c4dc58088c32b0c))
* **installer:** branded installer, app window, Start Menu shortcuts and Settings &gt; Apps uninstall ([#768](https://github.com/AllenCell/biofile-segmentation/issues/768)) ([c5fb480](https://github.com/AllenCell/biofile-segmentation/commit/c5fb48081d15bd23bd711efbacbe69d42f7e16c5))
* **preprocessing:** cross-project denoise normalisation (profile, matched constants, dynamic baseline) ([#801](https://github.com/AllenCell/biofile-segmentation/issues/801)) ([54a132f](https://github.com/AllenCell/biofile-segmentation/commit/54a132fffb44d080fef52e14e6660ec809683953))
* read s3:// CZI without the GPL extra, and resolve eight more open issues ([#788](https://github.com/AllenCell/biofile-segmentation/issues/788)) ([348fb7d](https://github.com/AllenCell/biofile-segmentation/commit/348fb7d24ad1fd775eb02b8906d1538e9b57f155))
* **recipes:** ship workflow-guide recipes bound to their example datasets ([#781](https://github.com/AllenCell/biofile-segmentation/issues/781)) ([6484367](https://github.com/AllenCell/biofile-segmentation/commit/6484367ea5c70bb62ee277db926ccf7d0aa2e88a))
* **segmentation:** add expand_cells boundary mode to mask harmonization ([#796](https://github.com/AllenCell/biofile-segmentation/issues/796)) ([740fc74](https://github.com/AllenCell/biofile-segmentation/commit/740fc74c73eb4055801f96fabbe313bc95ff0191))
* stream preprocessing, features, classification and OME-Zarr for 100+ Gvox volumes ([#799](https://github.com/AllenCell/biofile-segmentation/issues/799)) ([71c3376](https://github.com/AllenCell/biofile-segmentation/commit/71c337663d2dd420cb4f801730953c989ac215c3))
* **structure:** structure masks per input/engine, per-object structure features, Nellie organelle tracking ([#766](https://github.com/AllenCell/biofile-segmentation/issues/766)) ([520e2c4](https://github.com/AllenCell/biofile-segmentation/commit/520e2c448e52530e4c86c4483d709b86c2ad67cd))
* **tracking:** CTC root-cause fixes, learned division veto and memory cuts with BFS vs HOCT benchmark ([#777](https://github.com/AllenCell/biofile-segmentation/issues/777)) ([fe69ff6](https://github.com/AllenCell/biofile-segmentation/commit/fe69ff6c138df0100ed6ca559f691ae6e3217659))
* **tracking:** seeded merge-split, corrective-pass parity, and drift fiducials ([#764](https://github.com/AllenCell/biofile-segmentation/issues/764)) ([23abf21](https://github.com/AllenCell/biofile-segmentation/commit/23abf21e9b7f3ef78f2887be5c90b46e94a1c13b))
* **ui:** brand theme, shared UI kit and page redesign for the Streamlit GUI ([#795](https://github.com/AllenCell/biofile-segmentation/issues/795)) ([7275f8a](https://github.com/AllenCell/biofile-segmentation/commit/7275f8ab01b6bd8a2863444906a845807c731bbd))
* **ui:** Claude assistant that sets up, tunes and runs analyses ([#765](https://github.com/AllenCell/biofile-segmentation/issues/765)) ([7a555a3](https://github.com/AllenCell/biofile-segmentation/commit/7a555a3e757ab72e89aad61a91c719179c19460e))
* **ui:** point the Examples page at the example packs that exist ([#769](https://github.com/AllenCell/biofile-segmentation/issues/769)) ([8a09278](https://github.com/AllenCell/biofile-segmentation/commit/8a092787e6652f4f4ec768520b527ef04f293580))


### Fixed

* **docs:** check out Git LFS so the narrated walkthrough video plays ([#759](https://github.com/AllenCell/biofile-segmentation/issues/759)) ([24af108](https://github.com/AllenCell/biofile-segmentation/commit/24af108f4a0e8aed28de214030b95c68223b3a2a))
* **features:** shut the feature queues' Manager down with their process pool, so a failed run no longer keeps the Manager's server process alive ([2ac1b34](https://github.com/AllenCell/biofile-segmentation/commit/2ac1b3474d13370b6c08c50abf4d863eb929eaa0))
* **features:** stop starting an unused multiprocessing Manager on CPU-only feature runs, the cause of the Windows CI hangs ([2ac1b34](https://github.com/AllenCell/biofile-segmentation/commit/2ac1b3474d13370b6c08c50abf4d863eb929eaa0))
* **io:** read 2-D CZI files and retry an expired presigned s3:// URL ([#789](https://github.com/AllenCell/biofile-segmentation/issues/789)) ([bf28df2](https://github.com/AllenCell/biofile-segmentation/commit/bf28df2b18654d66bbac2bc9f0974bf0c8dac627))
* **io:** stop requiring a Z spacing for single-plane ND2 and BioImage files ([#791](https://github.com/AllenCell/biofile-segmentation/issues/791)) ([1bd1df9](https://github.com/AllenCell/biofile-segmentation/commit/1bd1df9b29dd9c1ea665154ea021a2a28fbfab96))
* **legal:** classify licences by identifier, and ship the complete third-party notice ([#783](https://github.com/AllenCell/biofile-segmentation/issues/783)) ([71faed2](https://github.com/AllenCell/biofile-segmentation/commit/71faed208a9666c916deabfd52e3fed54267c8c7))
* **legal:** keep the third-party notice in step with the Windows lock, automatically ([#786](https://github.com/AllenCell/biofile-segmentation/issues/786)) ([2d65061](https://github.com/AllenCell/biofile-segmentation/commit/2d650618cb4144290ccde170c9deee9bf714152e))
* **preprocessing:** disable denoise bf16 under TensorRT; make label-free float stats match the run ([#767](https://github.com/AllenCell/biofile-segmentation/issues/767)) ([7a314b4](https://github.com/AllenCell/biofile-segmentation/commit/7a314b4a745d3661ba2a8ca0ac1b435529c724a4))
* **segmentation:** blank ROI-viz cadence, memfix alloc for segment/pipeline, and denoise profile input/GPU pinning ([#805](https://github.com/AllenCell/biofile-segmentation/issues/805)) ([b223645](https://github.com/AllenCell/biofile-segmentation/commit/b223645ccb48eb1048f9033caf1f934725662c62))
* **segmentation:** stop the ROI z-range dropping a specimen next to glow or beyond a gap ([#800](https://github.com/AllenCell/biofile-segmentation/issues/800)) ([07237b6](https://github.com/AllenCell/biofile-segmentation/commit/07237b65f8f10f1822ee01497886882bb06fd21e))
* **tracking:** recover lineage hidden by bead-fused nuclei and segmentation merges ([#780](https://github.com/AllenCell/biofile-segmentation/issues/780)) ([c68668b](https://github.com/AllenCell/biofile-segmentation/commit/c68668b0db21a881b2f7d33e588b09cf10b0b400))
* **ui:** keep voxel overrides apart from file-derived values ([#793](https://github.com/AllenCell/biofile-segmentation/issues/793)) ([5aadedc](https://github.com/AllenCell/biofile-segmentation/commit/5aadedc9c8c0a7ed3467af4ed13739836ae140c5))


### Performance

* **segmentation:** bound Cellpose 3-D segmentation memory and segment volumes of any size out of core ([#802](https://github.com/AllenCell/biofile-segmentation/issues/802)) ([f67d996](https://github.com/AllenCell/biofile-segmentation/commit/f67d99673fb3e26fedc79dd12925b28717626bd1))
* **tracking:** scale tracking to a million nuclei per frame and to frames larger than memory ([#803](https://github.com/AllenCell/biofile-segmentation/issues/803)) ([5960ac4](https://github.com/AllenCell/biofile-segmentation/commit/5960ac428a0c8a25ddd4c76f5732311b506681e8))


### Documentation

* archive finished code-review and refactor campaign docs to planning/ ([#760](https://github.com/AllenCell/biofile-segmentation/issues/760)) ([f4dc86c](https://github.com/AllenCell/biofile-segmentation/commit/f4dc86ca044542550cf0ca1a9965ac16d00a5ccc))
* **legal:** ship third-party licence notices, and a generator for them ([#773](https://github.com/AllenCell/biofile-segmentation/issues/773)) ([1b25fc6](https://github.com/AllenCell/biofile-segmentation/commit/1b25fc6ffd4244eed6ebceed1e54bcc745b337ff))
* one GitHub CodeRabbit review per PR -- verify fixes with the CLI ([#775](https://github.com/AllenCell/biofile-segmentation/issues/775)) ([03fce9a](https://github.com/AllenCell/biofile-segmentation/commit/03fce9a1469858f324770bae8ad6ee09b38777cc))
* record how the Windows CI hang was misdiagnosed, and how it was found ([#785](https://github.com/AllenCell/biofile-segmentation/issues/785)) ([ddb3e1c](https://github.com/AllenCell/biofile-segmentation/commit/ddb3e1c51a82bb818a56c32c0d77cb461d1256fb))
* retire the stale black and BFS/ instructions ([#772](https://github.com/AllenCell/biofile-segmentation/issues/772)) ([4aa7882](https://github.com/AllenCell/biofile-segmentation/commit/4aa78825af8aff7b62c66ada2b02e159bcbb8dfc))
* say which PR-template sections a PR body must fill ([#771](https://github.com/AllenCell/biofile-segmentation/issues/771)) ([2a87b61](https://github.com/AllenCell/biofile-segmentation/commit/2a87b610b6cd9b9a1e6e71a2a39b97b919b2da61))
* **testing:** make the testing guide describe the suite that exists ([#774](https://github.com/AllenCell/biofile-segmentation/issues/774)) ([15f3730](https://github.com/AllenCell/biofile-segmentation/commit/15f3730824ebe956d3d50f9c02fcd7b3b8fecc96))
* **training:** report crops @ plateau in every arm table, both compartments ([#758](https://github.com/AllenCell/biofile-segmentation/issues/758)) ([fff8cac](https://github.com/AllenCell/biofile-segmentation/commit/fff8cac1ba7bef8391fa2a5d5a058133a9b357a8))
* update the CodeRabbit CLI notes for 0.8.x ([#770](https://github.com/AllenCell/biofile-segmentation/issues/770)) ([04a1cd7](https://github.com/AllenCell/biofile-segmentation/commit/04a1cd7e39a8e9c2f1936882f9d993795af62e59))
* **workflows:** regenerate HTML [skip ci] ([56fa10a](https://github.com/AllenCell/biofile-segmentation/commit/56fa10a3e11f6a89768065df888b02a02fc296b0))
* **workflows:** regenerate HTML [skip ci] ([2262d2b](https://github.com/AllenCell/biofile-segmentation/commit/2262d2be583fb0ab72f3b057a8b4938224b87eac))


### Testing

* delete the dead test_data_dir fixture; label output blocks as text ([#776](https://github.com/AllenCell/biofile-segmentation/issues/776)) ([346d752](https://github.com/AllenCell/biofile-segmentation/commit/346d752e9056496f52f7c600571deb1a36e509f3))
* reuse bfs2.utils.xp.HAS_CUPY in the gpu_available fixture ([#778](https://github.com/AllenCell/biofile-segmentation/issues/778)) ([05fb1b6](https://github.com/AllenCell/biofile-segmentation/commit/05fb1b60ea07c652e9b02915c42d7318092e3a1e))
* **segmentation:** drive the parallel merge path inline, not through a real pool ([#784](https://github.com/AllenCell/biofile-segmentation/issues/784)) ([8f03303](https://github.com/AllenCell/biofile-segmentation/commit/8f03303242036b1002efc32cb5c60a99de8395da))
* stop four test files leaking module state into later tests ([#787](https://github.com/AllenCell/biofile-segmentation/issues/787)) ([4663351](https://github.com/AllenCell/biofile-segmentation/commit/466335139c9ee36619be0555a4ab8f4c7696543e))
* **ui:** accept streamlit 1.65 expander element type ([#798](https://github.com/AllenCell/biofile-segmentation/issues/798)) ([649ce15](https://github.com/AllenCell/biofile-segmentation/commit/649ce153ca5eb9e30acfa9794c927dbfeebaed8f))


### CI/CD

* dump every thread's stack for a test stalled past 5 minutes, and end a hung run in about 10 minutes instead of the 45-minute job cap ([2ac1b34](https://github.com/AllenCell/biofile-segmentation/commit/2ac1b3474d13370b6c08c50abf4d863eb929eaa0))

## [2.34.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.33.0...v2.34.0) (2026-09-10)


### Added

* **training:** complete all recipes with runnable example datasets ([#747](https://github.com/AllenCell/biofile-segmentation/issues/747)) ([9f94197](https://github.com/AllenCell/biofile-segmentation/commit/9f94197104a1004e5919c9722bfc77195be383ba))
* **ui:** add Home actions and workflow guide discovery ([#746](https://github.com/AllenCell/biofile-segmentation/issues/746)) ([9e1e527](https://github.com/AllenCell/biofile-segmentation/commit/9e1e527498c7ba336b8941aaf2df931cb6c2a136))


### Fixed

* **deps:** drop unused btrack, which pulled GPL-3.0 cvxopt into the conda envs ([#752](https://github.com/AllenCell/biofile-segmentation/issues/752)) ([636e940](https://github.com/AllenCell/biofile-segmentation/commit/636e940e09d2c480637b25790bcdfacec30b1843))
* **gpu:** gate GPU use on the device probe, not on importing cupy ([#751](https://github.com/AllenCell/biofile-segmentation/issues/751)) ([447ac35](https://github.com/AllenCell/biofile-segmentation/commit/447ac35e1f7f58e9c2ed8c2051a90aa536cada8e))
* **postprocessing:** honour post_compression_backend, and force CPU examples by parameter ([#756](https://github.com/AllenCell/biofile-segmentation/issues/756)) ([b998744](https://github.com/AllenCell/biofile-segmentation/commit/b9987447a7991782b8466bc6002341850974ff04))
* resolve the 20 current-main defects from the [#740](https://github.com/AllenCell/biofile-segmentation/issues/740) review, verified on real data ([#742](https://github.com/AllenCell/biofile-segmentation/issues/742)) ([37aefe2](https://github.com/AllenCell/biofile-segmentation/commit/37aefe2aa75434b3fb1a65587facd2890464342c))


### Performance

* **postprocessing:** chunk OME-Zarr for reading, and write single-frame chunks ([#748](https://github.com/AllenCell/biofile-segmentation/issues/748)) ([cf6faee](https://github.com/AllenCell/biofile-segmentation/commit/cf6faee395efeb443311e9f2a07b50d7b1fff32a))


### Documentation

* record the [#740](https://github.com/AllenCell/biofile-segmentation/issues/740)/[#742](https://github.com/AllenCell/biofile-segmentation/issues/742) review-round lessons in CLAUDE.md ([#744](https://github.com/AllenCell/biofile-segmentation/issues/744)) ([36c1dc6](https://github.com/AllenCell/biofile-segmentation/commit/36c1dc6b24c876ac793cc0bbb7291059dfcecda3))
* **training:** cell alpha/beta sweep, 200-epoch crop curve, and the AP-cluster noise floor ([#745](https://github.com/AllenCell/biofile-segmentation/issues/745)) ([7b56596](https://github.com/AllenCell/biofile-segmentation/commit/7b56596793057c20358e9643e96d34900538899d))
* **training:** retract the AP-cluster finding -- the cell seg-eval is not reproducible ([#750](https://github.com/AllenCell/biofile-segmentation/issues/750)) ([509ac55](https://github.com/AllenCell/biofile-segmentation/commit/509ac558dcb58b2039a733e43454ea1192955489))
* **workflows:** regenerate HTML [skip ci] ([4066b11](https://github.com/AllenCell/biofile-segmentation/commit/4066b113a91abb82ccced48489d297c6c5a8f317))
* **workflows:** regenerate HTML [skip ci] ([b996162](https://github.com/AllenCell/biofile-segmentation/commit/b99616227ebd79d9ffe89ba40a61bf16a21ec9ab))
* **workflows:** regenerate HTML [skip ci] ([458d5d4](https://github.com/AllenCell/biofile-segmentation/commit/458d5d44ee515c26fc4dd8aec6d68c3cf7ac30f5))
* **workflows:** regenerate HTML [skip ci] ([4c8de4b](https://github.com/AllenCell/biofile-segmentation/commit/4c8de4baf54f74be0464b9f5f58ac1cd472e9a95))
* **workflows:** regenerate HTML [skip ci] ([1d7a777](https://github.com/AllenCell/biofile-segmentation/commit/1d7a7771a6a074561dc8222bb3e16c967099aaed))


### Testing

* **training:** run one example dry run in CI's default selection ([#754](https://github.com/AllenCell/biofile-segmentation/issues/754)) ([b656475](https://github.com/AllenCell/biofile-segmentation/commit/b6564751f80fed6cd662e10395af502b0869cdd2))

## [2.33.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.32.0...v2.33.0) (2026-09-06)


### Added

* **installer:** populate the Windows version resource and add optional signing ([#729](https://github.com/AllenCell/biofile-segmentation/issues/729)) ([fba6f14](https://github.com/AllenCell/biofile-segmentation/commit/fba6f14806b4bb8777d42b15aa345700dad7e003))


### Fixed

* **analytics:** report a NULL boundary volume as unknown, not as an interior one ([#731](https://github.com/AllenCell/biofile-segmentation/issues/731)) ([baf3a9b](https://github.com/AllenCell/biofile-segmentation/commit/baf3a9b1562442ba0248f82b9199e0a4026a3e73))
* **ci:** commit AllenCell sync messages from a file, not argv ([#726](https://github.com/AllenCell/biofile-segmentation/issues/726)) ([83c2ad1](https://github.com/AllenCell/biofile-segmentation/commit/83c2ad1433d9ce19e2c8264f206fb3a394d0bd76))
* **postprocessing:** honour `times` when converting TIFF position folders ([#736](https://github.com/AllenCell/biofile-segmentation/issues/736)) ([edf0b39](https://github.com/AllenCell/biofile-segmentation/commit/edf0b3942445cc1e29b26417c3aace574507284f))
* **postprocessing:** nvCOMP 2 GiB buffer limit, and stop the packaging picker narrowing conversion ([#730](https://github.com/AllenCell/biofile-segmentation/issues/730)) ([5bc9c5d](https://github.com/AllenCell/biofile-segmentation/commit/5bc9c5de22dc8495182db239a76632bdb348a8d1))
* **tests:** skip NEVER_SYNC-path guard tests on the AllenCell mirror ([#728](https://github.com/AllenCell/biofile-segmentation/issues/728)) ([458e2bf](https://github.com/AllenCell/biofile-segmentation/commit/458e2bfe79d9f2f35e71d754b3ac89e4104f4392))
* **ui:** run postprocessing, plugins, classifier and auto-tuning steps as background jobs ([#734](https://github.com/AllenCell/biofile-segmentation/issues/734)) ([77fbb23](https://github.com/AllenCell/biofile-segmentation/commit/77fbb23c004a7716955df021fa07562130ddb03b))
* **ui:** run stage actions as background jobs so a lost browser session cannot kill them ([#733](https://github.com/AllenCell/biofile-segmentation/issues/733)) ([5654728](https://github.com/AllenCell/biofile-segmentation/commit/5654728fa3f09e3ea70b65767df506b3e746a656))
* **ui:** sidebar background-job notices, refreshing job panel header, heal legacy zarr-format label on load ([#737](https://github.com/AllenCell/biofile-segmentation/issues/737)) ([d55741b](https://github.com/AllenCell/biofile-segmentation/commit/d55741b8bb3c883fad208b6ae4f46c8e5e495cb1))


### Performance

* **postprocessing:** pass a zstd TIFF's strips straight through as the OME-Zarr chunk ([#735](https://github.com/AllenCell/biofile-segmentation/issues/735)) ([8edfebb](https://github.com/AllenCell/biofile-segmentation/commit/8edfebb4d98b92a4590278ff4b8a563f518b1781))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([7b58cef](https://github.com/AllenCell/biofile-segmentation/commit/7b58cef23419f01e69d2263d2f8db9acdb78b3f4))
* **workflows:** regenerate HTML [skip ci] ([b40296d](https://github.com/AllenCell/biofile-segmentation/commit/b40296d55ceeef51fc5c17588ee1bd0d9461801c))

## [2.32.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.31.2...v2.32.0) (2026-08-31)


### ⚠ BREAKING CHANGES

* **installer:** CP3 TensorRT deps + remove dead seg_compile_model knob ([#718](https://github.com/AllenCell/biofile-segmentation/issues/718))

### Added

* **installer:** CP3 TensorRT deps + remove dead seg_compile_model knob ([#718](https://github.com/AllenCell/biofile-segmentation/issues/718)) ([9c82644](https://github.com/AllenCell/biofile-segmentation/commit/9c826444bf7ccdb08f1a87a55e38ea11f94e744b))
* **installer:** upgrade napari to 0.9 ([#723](https://github.com/AllenCell/biofile-segmentation/issues/723)) ([eb8639c](https://github.com/AllenCell/biofile-segmentation/commit/eb8639c696fa5fafc888c2723ee7a608a0f5d97e))
* **scripts:** standalone GPU performance benchmark harness + docs ([#717](https://github.com/AllenCell/biofile-segmentation/issues/717)) ([c7a9e5d](https://github.com/AllenCell/biofile-segmentation/commit/c7a9e5de95ad4ac0e50282d7270529404b316289))


### Fixed

* **cli:** route bfs analytics, regenerate the param guide, render analytics.md, refresh the README ([#722](https://github.com/AllenCell/biofile-segmentation/issues/722)) ([fc7f5ce](https://github.com/AllenCell/biofile-segmentation/commit/fc7f5ceee558bbf4f835d9a286fb8dfdc37c8b10))
* **installer:** pin kaleido&lt;1 on cp314t to avoid orjson source-build failure ([#708](https://github.com/AllenCell/biofile-segmentation/issues/708)) ([4b409a4](https://github.com/AllenCell/biofile-segmentation/commit/4b409a4eed8a51ffe7d672fc6085e73a1aa2c93b))
* **installer:** repin tensorrt cp314t win_amd64 wheel to a real free-threaded build ([#713](https://github.com/AllenCell/biofile-segmentation/issues/713)) ([b8d4bc4](https://github.com/AllenCell/biofile-segmentation/commit/b8d4bc4ebfdc69914e48e924a8899b39973f0f1c))
* **preprocessing:** discover labelfree models without config.yaml, auto-detect variant layout ([65d0c11](https://github.com/AllenCell/biofile-segmentation/commit/65d0c1100ab5b1bfa938e1a74da1ce9216500854))
* **preprocessing:** label-free CSV batch mode respects scene selection ([#711](https://github.com/AllenCell/biofile-segmentation/issues/711)) ([6b0a020](https://github.com/AllenCell/biofile-segmentation/commit/6b0a020bfe26a23508a9bf53a1d3dc27e194934c))
* **preprocessing:** prefer the checkpoint's embedded architecture over deriving it from weights ([#715](https://github.com/AllenCell/biofile-segmentation/issues/715)) ([5b0fddc](https://github.com/AllenCell/biofile-segmentation/commit/5b0fddc09635d1803838d0258af1f366b76398f5))
* **preprocessing:** retry the alignment commit's rename on a Windows sharing violation ([#724](https://github.com/AllenCell/biofile-segmentation/issues/724)) ([fee06b0](https://github.com/AllenCell/biofile-segmentation/commit/fee06b0b0941397f53516fb1b2f18d505dc53499))
* **scripts:** guard .bat prompts against parse errors on the default path ([#725](https://github.com/AllenCell/biofile-segmentation/issues/725)) ([0a72843](https://github.com/AllenCell/biofile-segmentation/commit/0a72843a0df5dbb84f86aa920a83a1175a32076f))
* **scripts:** record the CUDA version on drivers that label it "CUDA UMD Version" ([#721](https://github.com/AllenCell/biofile-segmentation/issues/721)) ([895edfa](https://github.com/AllenCell/biofile-segmentation/commit/895edfa9a539a50a12e08967c00c119f5d6c5386))
* **segmentation:** TRT engine dims per Cellpose backbone — cpdino support ([#714](https://github.com/AllenCell/biofile-segmentation/issues/714)) ([d2ac686](https://github.com/AllenCell/biofile-segmentation/commit/d2ac68632bc1850ced85504f8d84d42c0523de92))
* **ui:** pipeline stages read the saved params, not stale widget mirrors ([#712](https://github.com/AllenCell/biofile-segmentation/issues/712)) ([1cd1666](https://github.com/AllenCell/biofile-segmentation/commit/1cd1666e2d2b293bf0d3cd339064b62a940e19e5))


### Documentation

* **performance:** dual-GPU results and the parallelism-layer policy ([#720](https://github.com/AllenCell/biofile-segmentation/issues/720)) ([25eaf9d](https://github.com/AllenCell/biofile-segmentation/commit/25eaf9de62e106fdc30a247bb5a3ade5e737ec0b))
* **training:** 2026-08 label-free sweep results, plus the checkpoint, contrast and gate fixes it surfaced ([#648](https://github.com/AllenCell/biofile-segmentation/issues/648)) ([960c337](https://github.com/AllenCell/biofile-segmentation/commit/960c3376f1f58fb690b3a8f76812350efb8c15a9))
* **workflows:** regenerate HTML [skip ci] ([2b0de8e](https://github.com/AllenCell/biofile-segmentation/commit/2b0de8e01dc4f08dbcbce97d4bca553518e36f66))
* **workflows:** regenerate HTML [skip ci] ([f608514](https://github.com/AllenCell/biofile-segmentation/commit/f608514627bf9ae808a7687d4d6174b8b4114e52))
* **workflows:** regenerate HTML [skip ci] ([050b868](https://github.com/AllenCell/biofile-segmentation/commit/050b8685356e70e69480372d6720896082ded751))


### CI/CD

* keep release-please on major 2 and reset the pending release to 2.32.0 ([7a2ac75](https://github.com/AllenCell/biofile-segmentation/commit/7a2ac7582c857da2163f6acf59c37e5839ec4bcf))

## [2.31.2](https://github.com/AllenCell/biofile-segmentation/compare/v2.31.1...v2.31.2) (2026-08-23)


### Fixed

* **installer:** stage centrosome from the -pillow12 release the pins verify against ([#705](https://github.com/AllenCell/biofile-segmentation/issues/705)) ([964cbb7](https://github.com/AllenCell/biofile-segmentation/commit/964cbb72ffbbe9848fd227cc12e959e87f059a75))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([5aea014](https://github.com/AllenCell/biofile-segmentation/commit/5aea01487c3887c337766e82b8c5fc0b64dcd628))

## [2.31.1](https://github.com/AllenCell/biofile-segmentation/compare/v2.31.0...v2.31.1) (2026-08-23)


### Fixed

* **docker:** install crun and set XDG_RUNTIME_DIR for rootless podman on runner ([#704](https://github.com/AllenCell/biofile-segmentation/issues/704)) ([156b9c9](https://github.com/AllenCell/biofile-segmentation/commit/156b9c91366efa2135585ab12f8b8222e938baec))
* **installer:** re-pin centrosome manylinux cp314/cp314t hashes after wheel rebuild ([#702](https://github.com/AllenCell/biofile-segmentation/issues/702)) ([3f383c8](https://github.com/AllenCell/biofile-segmentation/commit/3f383c8191fcbeebed960872b1852adc570cf5be))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([f513543](https://github.com/AllenCell/biofile-segmentation/commit/f51354372231e89a12e1875b74f2b83ba4373b52))

## [2.31.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.30.3...v2.31.0) (2026-08-23)


### Added

* **deps:** bump opencv to 5.x, ship cp314t wheels for Windows and Linux ([#665](https://github.com/AllenCell/biofile-segmentation/issues/665)) ([2244afb](https://github.com/AllenCell/biofile-segmentation/commit/2244afb6a22e33499fee0afb504522b756e1ba7c))
* **io:** broaden microscope-format coverage via bioio plugins ([#657](https://github.com/AllenCell/biofile-segmentation/issues/657)) ([bef59c4](https://github.com/AllenCell/biofile-segmentation/commit/bef59c41319642253e8076ce551041b8b3b22775))
* measure actual timelapse intervals from ND2 and CZI acquisition times ([#655](https://github.com/AllenCell/biofile-segmentation/issues/655)) ([337e992](https://github.com/AllenCell/biofile-segmentation/commit/337e992eeb30c11123e3cc2e9b5b64eadff70662))
* **postprocessing:** convert CZI to OME-Zarr via pylibczirw, fixing a broken path ([#678](https://github.com/AllenCell/biofile-segmentation/issues/678)) ([78e57f5](https://github.com/AllenCell/biofile-segmentation/commit/78e57f5107c3de92e3a8dea380657988e79006d8))
* **preprocessing:** tile-norm-derived level suggestions for the constant denoise rescale ([#688](https://github.com/AllenCell/biofile-segmentation/issues/688)) ([5811b6e](https://github.com/AllenCell/biofile-segmentation/commit/5811b6e8acdfdaf45a0e4385fe91619b2c9fbf3a))
* **segment:** Min/Max stretch with per-timepoint tile-norm bounds; wire tile-norm into the main seg path ([#689](https://github.com/AllenCell/biofile-segmentation/issues/689)) ([0ba6fe8](https://github.com/AllenCell/biofile-segmentation/commit/0ba6fe8dbfabbf62d822220a31b226830a4a9831))
* **ui:** wire the dead visualize-export widgets; remove the four no-op toggles (audit B2) ([#693](https://github.com/AllenCell/biofile-segmentation/issues/693)) ([b137cb4](https://github.com/AllenCell/biofile-segmentation/commit/b137cb48789c5c1de322466b32e9bf3f51de055e))


### Fixed

* **ci:** keep Windows test temp files out of Defender's way ([#674](https://github.com/AllenCell/biofile-segmentation/issues/674)) ([9acf02d](https://github.com/AllenCell/biofile-segmentation/commit/9acf02da2e3b2e491af4c1217f9ae3ca35c110ff))
* clear all 25 mypy findings and make the check blocking ([#691](https://github.com/AllenCell/biofile-segmentation/issues/691)) ([4fa7c42](https://github.com/AllenCell/biofile-segmentation/commit/4fa7c428efbc0719a1dca72f217dd3b7f2253db4))
* **config:** register feature/UI-read parameters and honor the CSV timepoint range ([#686](https://github.com/AllenCell/biofile-segmentation/issues/686)) ([68f3d20](https://github.com/AllenCell/biofile-segmentation/commit/68f3d2087d3f53e8d0706066a5d85f9430146982))
* **config:** register pipeline-read parameters that no CSV could carry ([#684](https://github.com/AllenCell/biofile-segmentation/issues/684)) ([2058830](https://github.com/AllenCell/biofile-segmentation/commit/20588309f8f1cd5ea473985813287d770d1cef4f))
* **deps:** serve centrosome without the pillow&lt;12 cap on 3.13, 3.14 and 3.14t ([#685](https://github.com/AllenCell/biofile-segmentation/issues/685)) ([e0ad0ef](https://github.com/AllenCell/biofile-segmentation/commit/e0ad0efca2b4e4c41d9be38f87eda19d43b12b04))
* **features,config:** make feat_cp_enabled effective everywhere; close Track D; opt-in tile-levels recast ([#697](https://github.com/AllenCell/biofile-segmentation/issues/697)) ([eea1fee](https://github.com/AllenCell/biofile-segmentation/commit/eea1fee0513de938a982c7c037848e12dd358e60))
* **features:** close [#654](https://github.com/AllenCell/biofile-segmentation/issues/654) — reachable moments gate, exact schema parity, no silent partial runs ([#677](https://github.com/AllenCell/biofile-segmentation/issues/677)) ([278fa00](https://github.com/AllenCell/biofile-segmentation/commit/278fa006311a3033e171db3e5a4c99ec6cb8ff4a))
* **features:** refuse to aggregate features when a GPU task failed ([#681](https://github.com/AllenCell/biofile-segmentation/issues/681)) ([2ef18e6](https://github.com/AllenCell/biofile-segmentation/commit/2ef18e646e0dff8e0c5ed96bd268ecbdc591aee2))
* **io,tracking:** parse TIFF metadata correctly, unblock folder-of-TIFs pipeline, fix GPU tracking crash ([#656](https://github.com/AllenCell/biofile-segmentation/issues/656)) ([ae4b90c](https://github.com/AllenCell/biofile-segmentation/commit/ae4b90c43fae7cc3a1927b54d9718c858026e654))
* **postprocessing:** retry zarr's atomic write past Windows WinError 5 ([#673](https://github.com/AllenCell/biofile-segmentation/issues/673)) ([baab52a](https://github.com/AllenCell/biofile-segmentation/commit/baab52a2fdbca0a9a7e28283792530d1cd8f2bfa))
* **preprocessing:** warp explicitly-moving brightfield; guard interrupted scene commits ([#675](https://github.com/AllenCell/biofile-segmentation/issues/675)) ([c387633](https://github.com/AllenCell/biofile-segmentation/commit/c387633268ddcfa4d94260809fc6f0eab267f8b0))
* **segment:** reachable noise-floor/radius knobs; remove the unreachable 2d/3d param generation ([#687](https://github.com/AllenCell/biofile-segmentation/issues/687)) ([6712389](https://github.com/AllenCell/biofile-segmentation/commit/671238958e42837edda9600e68081141155b3d27))
* **tests:** read the params CSV as text so pandas 3 accepts the edit ([#672](https://github.com/AllenCell/biofile-segmentation/issues/672)) ([2ffec41](https://github.com/AllenCell/biofile-segmentation/commit/2ffec41a0f0fdac0abe2f34ab4e494e9144e73bd))
* **training:** avoid a mypy internal crash on the np.unique unpack ([#682](https://github.com/AllenCell/biofile-segmentation/issues/682)) ([6f108b1](https://github.com/AllenCell/biofile-segmentation/commit/6f108b19e782d1e40bd02040fe7ea6e8b05d09a0))
* **typing:** complete mypy stage 13b — clear all 79 errors and delete every per-module override ([#695](https://github.com/AllenCell/biofile-segmentation/issues/695)) ([b57ea96](https://github.com/AllenCell/biofile-segmentation/commit/b57ea96202f24ce9d3ee933711a9a433dde6a43e))
* **typing:** complete mypy stage 13c — clear union-attr, operator and misc ([#698](https://github.com/AllenCell/biofile-segmentation/issues/698)) ([019c742](https://github.com/AllenCell/biofile-segmentation/commit/019c7427fb0cf433517fb7134793f7c46b8e91c9))
* **typing:** finish mypy stage 13 — 454 errors to 0, all grandfathering removed ([#699](https://github.com/AllenCell/biofile-segmentation/issues/699)) ([ee743d4](https://github.com/AllenCell/biofile-segmentation/commit/ee743d49d971858aabe29f4abc30f741558bc4ed))
* **ui:** PySide6 annotator crashes, stuck dock drags, and annotation/contact-sheet fixes ([#651](https://github.com/AllenCell/biofile-segmentation/issues/651)) ([389adc4](https://github.com/AllenCell/biofile-segmentation/commit/389adc4f9cb6a211178a5efcd2c0323c6f4b6635))


### Performance

* **training:** score saved predictions instead of re-running inference ([#650](https://github.com/AllenCell/biofile-segmentation/issues/650)) ([974193f](https://github.com/AllenCell/biofile-segmentation/commit/974193fa687c11910825dd5a1bd5fde27690f35c))


### Changed

* **classification:** consolidate mitotic stage class list to one source of truth ([#649](https://github.com/AllenCell/biofile-segmentation/issues/649)) ([d2ccf72](https://github.com/AllenCell/biofile-segmentation/commit/d2ccf729fa8caeda1ec599c8f3081824298d5314))
* **config:** remove five dead registered params (audit B1) ([#690](https://github.com/AllenCell/biofile-segmentation/issues/690)) ([9780f62](https://github.com/AllenCell/biofile-segmentation/commit/9780f6266b06db3471c2a797f274448655183570))
* remove dead widget params with no live consumer ([#530](https://github.com/AllenCell/biofile-segmentation/issues/530)) ([dbb3ac7](https://github.com/AllenCell/biofile-segmentation/commit/dbb3ac79cd645693a0f2f9689f9eac5bc99e97b4))
* **ui:** unify saved file-list CSV name on file_list_ ([#652](https://github.com/AllenCell/biofile-segmentation/issues/652)) ([50296ec](https://github.com/AllenCell/biofile-segmentation/commit/50296ec0a76b3a88c89b264e22b99856ea8459f6))


### Documentation

* correct the mypy debt register — the debt grew, it did not shrink ([#694](https://github.com/AllenCell/biofile-segmentation/issues/694)) ([5d8ec57](https://github.com/AllenCell/biofile-segmentation/commit/5d8ec57544ff42ed8bdd638deba7e8f6bcb776b7))
* update CLAUDE.md - param-audit lessons (grep false positives, multi-layer opt-in defaults, codecov vs CI-absent deps, superseded-head CI events) ([98a1213](https://github.com/AllenCell/biofile-segmentation/commit/98a121327bd01c058a9e892a7b9038a330824f9c))
* **workflows:** regenerate HTML [skip ci] ([32a7eae](https://github.com/AllenCell/biofile-segmentation/commit/32a7eae464027a69c7dab6a12e2b9d9cf958b3bb))


### CI/CD

* bump Jimver/cuda-toolkit from 0.2.35 to 0.2.36 ([#636](https://github.com/AllenCell/biofile-segmentation/issues/636)) ([b567c86](https://github.com/AllenCell/biofile-segmentation/commit/b567c868390e563aceefb0776bde318eae3b2f3d))
* **docker:** build on the self-hosted runner with podman, bake models in ([#664](https://github.com/AllenCell/biofile-segmentation/issues/664)) ([9bef16a](https://github.com/AllenCell/biofile-segmentation/commit/9bef16a96419e3619bb37e1b7b8f46c31a111bd6))
* **docker:** remount the models share automatically when it has dropped ([#666](https://github.com/AllenCell/biofile-segmentation/issues/666)) ([cc932b8](https://github.com/AllenCell/biofile-segmentation/commit/cc932b81dea1522f8edced22de2dcd526a58a46c))
* fix dependency advisories, cut Actions spend, and stop requirements-ci.txt drifting ([#658](https://github.com/AllenCell/biofile-segmentation/issues/658)) ([f055fcb](https://github.com/AllenCell/biofile-segmentation/commit/f055fcb8015d49982fe3c37a215f874946b7180a))
* **test:** run Windows on every push when self-hosted, cap its xdist workers ([#661](https://github.com/AllenCell/biofile-segmentation/issues/661)) ([25ba087](https://github.com/AllenCell/biofile-segmentation/commit/25ba0877c568c130154ea2517c6d042e962735ca))
* **test:** split the dependency audit out of Lint so tests stop waiting on it ([#662](https://github.com/AllenCell/biofile-segmentation/issues/662)) ([d840bd8](https://github.com/AllenCell/biofile-segmentation/commit/d840bd8637d26ab77e6eda291ae8e6694c6bdab6))

## [2.30.3](https://github.com/AllenCell/biofile-segmentation/compare/v2.30.2...v2.30.3) (2026-08-11)


### Fixed

* **installer:** deliver the cp314/cp314t fork wheels instead of 404ing ([#646](https://github.com/AllenCell/biofile-segmentation/issues/646)) ([0d00c66](https://github.com/AllenCell/biofile-segmentation/commit/0d00c66f65b85025fd60b2c98af7a078c843851d))
* **training:** run volumetric GPU eval in a worker on one GPU, not just several ([#645](https://github.com/AllenCell/biofile-segmentation/issues/645)) ([ed059ec](https://github.com/AllenCell/biofile-segmentation/commit/ed059ec45b80c688dafc56f3d9d010e4a6ff75ee))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([f17af60](https://github.com/AllenCell/biofile-segmentation/commit/f17af608c2ca4ca9642cbf2e20769817e86a7861))

## [2.30.2](https://github.com/AllenCell/biofile-segmentation/compare/v2.30.1...v2.30.2) (2026-08-10)


### Fixed

* **features:** order GPU→CPU result transfers after the compute that produced them ([#642](https://github.com/AllenCell/biofile-segmentation/issues/642)) ([9a15749](https://github.com/AllenCell/biofile-segmentation/commit/9a157498ee59720426b3ac5b25d7709d1940c6b6))
* **installer:** pin centrosome cp314 wheel SHA256s ([#643](https://github.com/AllenCell/biofile-segmentation/issues/643)) ([ba29e05](https://github.com/AllenCell/biofile-segmentation/commit/ba29e056cf218b9e2914208556874d5a461f83e5))
* **installer:** prebuilt centrosome cp314 wheels + numcodecs override ([#641](https://github.com/AllenCell/biofile-segmentation/issues/641)) ([af31db3](https://github.com/AllenCell/biofile-segmentation/commit/af31db3911d10821b060f3531a48296781d4b7d8))
* **io:** read unfinalized ND2s as Z stacks, and stop losing pipeline runs to browser disconnects ([#635](https://github.com/AllenCell/biofile-segmentation/issues/635)) ([47a46b5](https://github.com/AllenCell/biofile-segmentation/commit/47a46b51c5568ecada5f1083913b8af87837adac))
* **training:** lease a free GPU per run instead of a static index map ([#644](https://github.com/AllenCell/biofile-segmentation/issues/644)) ([5b0b5c3](https://github.com/AllenCell/biofile-segmentation/commit/5b0b5c3733771e8bba5f8d048f1916a08d4f220c))


### Performance

* **preprocessing,cli:** make the parallel-scenes slider actually fan out across files ([#640](https://github.com/AllenCell/biofile-segmentation/issues/640)) ([c6e8bbb](https://github.com/AllenCell/biofile-segmentation/commit/c6e8bbbe16b151f1155c433e66654e77956b0585))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([951c258](https://github.com/AllenCell/biofile-segmentation/commit/951c258e9d6bf8a7713b14a549f95d57f69d2c71))

## [2.30.1](https://github.com/AllenCell/biofile-segmentation/compare/v2.30.0...v2.30.1) (2026-08-09)


### Fixed

* **io:** trust the frame count over the declared scene count ([#632](https://github.com/AllenCell/biofile-segmentation/issues/632)) ([7e9b9ed](https://github.com/AllenCell/biofile-segmentation/commit/7e9b9ed8d789b37514b3c8a3b00a0411765ba23f))
* **ui:** keep the open file list when the project root changes ([#633](https://github.com/AllenCell/biofile-segmentation/issues/633)) ([2bb1acf](https://github.com/AllenCell/biofile-segmentation/commit/2bb1acf5a1a92c64da4d56508aa774481f9a70c0))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([9c55fcd](https://github.com/AllenCell/biofile-segmentation/commit/9c55fcd1f7651b126ad465953b9a41037ba3c3c9))

## [2.30.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.29.5...v2.30.0) (2026-08-09)


### Added

* **features:** compute radial distribution in 3D instead of refusing it (N07/N08) ([#626](https://github.com/AllenCell/biofile-segmentation/issues/626)) ([bab11b0](https://github.com/AllenCell/biofile-segmentation/commit/bab11b02d9cd772fa43836c1bb1fa70681476a8c))


### Fixed

* **api:** authenticate, confine paths and repair the pipeline/cancel endpoints ([#605](https://github.com/AllenCell/biofile-segmentation/issues/605)) ([e7b7335](https://github.com/AllenCell/biofile-segmentation/commit/e7b73351e961871769f26e21a04455fdfb2c8d36))
* **api:** repair the classifier training path and correct its class labels ([#607](https://github.com/AllenCell/biofile-segmentation/issues/607)) ([3930768](https://github.com/AllenCell/biofile-segmentation/commit/393076800433c22c7516af9512c3ca8da16bc068))
* **api:** validate run_id and harden the SQL fragment guard in analytics queries ([#604](https://github.com/AllenCell/biofile-segmentation/issues/604)) ([08509fe](https://github.com/AllenCell/biofile-segmentation/commit/08509fec0eff419fadaaa2ede92d42183109b96d))
* carry uv override-dependencies into bundled installer ([#624](https://github.com/AllenCell/biofile-segmentation/issues/624)) ([ca2d000](https://github.com/AllenCell/biofile-segmentation/commit/ca2d000f0a9e4c012e449edd585fab698840cfef))
* **cli:** propagate non-zero exit codes so failed runs stop reporting success ([#602](https://github.com/AllenCell/biofile-segmentation/issues/602)) ([c110b80](https://github.com/AllenCell/biofile-segmentation/commit/c110b8052af1231f7a90899168dfeacdda889db2))
* correctness batch — structure features, ND2 channel mapping, outlier splitter, tuner, CLI ([#618](https://github.com/AllenCell/biofile-segmentation/issues/618)) ([aaaa584](https://github.com/AllenCell/biofile-segmentation/commit/aaaa58438ec9067e75ca5d30a828ca202a65ac83))
* **deps:** make pyproject.toml the single source of truth for CP3 pins ([#611](https://github.com/AllenCell/biofile-segmentation/issues/611)) ([f8326cc](https://github.com/AllenCell/biofile-segmentation/commit/f8326ccac5d7aedd1b9d42e84969a2a5abdc4e21))
* **features:** correct the 2D radial Zernikes and implement them in 3D ([#630](https://github.com/AllenCell/biofile-segmentation/issues/630)) ([42b6da3](https://github.com/AllenCell/biofile-segmentation/commit/42b6da300a6dca17867a8a45c7cb8b1f159f131e))
* **postprocessing:** encode CPU zarr chunks with the codec the array declares ([#631](https://github.com/AllenCell/biofile-segmentation/issues/631)) ([7998d1c](https://github.com/AllenCell/biofile-segmentation/commit/7998d1cfba9a1c0d774d2dadf81fdc3d26feecce))
* **postprocessing:** publish OME-Zarr stores atomically and unwind failed stage threads ([#628](https://github.com/AllenCell/biofile-segmentation/issues/628)) ([aa487ff](https://github.com/AllenCell/biofile-segmentation/commit/aa487ffdd9bef0c663e6f03315109c2a38609150))
* **postprocessing:** stop OME-Zarr conversion publishing silently incomplete arrays ([#606](https://github.com/AllenCell/biofile-segmentation/issues/606)) ([ca45969](https://github.com/AllenCell/biofile-segmentation/commit/ca4596930689d6c786a0ff5edc28b9b59a9a0a61))
* **segmentation,features,tracking:** correct GPU/CPU divergence and 3D radial measurements ([#619](https://github.com/AllenCell/biofile-segmentation/issues/619)) ([3cf6e2c](https://github.com/AllenCell/biofile-segmentation/commit/3cf6e2c93c8084245c5a673978cd342befcd0c34))
* **segmentation:** repair the broken steps.py API and stop fusing touching nuclei ([#616](https://github.com/AllenCell/biofile-segmentation/issues/616)) ([b0a78de](https://github.com/AllenCell/biofile-segmentation/commit/b0a78de87e4b85df3f179b3e9c8d53e4b359d1ea))
* **test:** only defer typing's TYPE_CHECKING in the import-cycle scan ([#627](https://github.com/AllenCell/biofile-segmentation/issues/627)) ([a267e40](https://github.com/AllenCell/biofile-segmentation/commit/a267e40ba9ffbceee7a24e324c54882144620810))
* **ui,visualization:** bound the contact-sheet cache, align overlay timepoints, stop inventing TIFF shapes ([#620](https://github.com/AllenCell/biofile-segmentation/issues/620)) ([573b403](https://github.com/AllenCell/biofile-segmentation/commit/573b403b804f7e9123c8a67400fb876dcc05b9ca))
* **ui:** correct scene discovery, projection params and export success reporting ([#610](https://github.com/AllenCell/biofile-segmentation/issues/610)) ([03dafd3](https://github.com/AllenCell/biofile-segmentation/commit/03dafd3f3cbcd5a7df700632390cecb7b2557c57))
* **ui:** let the output tree decide which stages are complete ([#625](https://github.com/AllenCell/biofile-segmentation/issues/625)) ([372d518](https://github.com/AllenCell/biofile-segmentation/commit/372d51815c98c1ad26d534c8dec77b739c7bd068))


### Changed

* **config:** resolve symbol collisions and guard import cycles ([#613](https://github.com/AllenCell/biofile-segmentation/issues/613)) ([60ad94c](https://github.com/AllenCell/biofile-segmentation/commit/60ad94cc4e633b9eb099f03819274ee589b20d3c))
* **features:** remove dead code and de-loop the Manders/RWC coefficients ([#612](https://github.com/AllenCell/biofile-segmentation/issues/612)) ([0fae7a4](https://github.com/AllenCell/biofile-segmentation/commit/0fae7a491bf7964d85daa5fdc8e88934ccf7d91d))


### Documentation

* **gpu:** add an A/B verification harness and record the GPU verdicts ([#621](https://github.com/AllenCell/biofile-segmentation/issues/621)) ([3bae755](https://github.com/AllenCell/biofile-segmentation/commit/3bae755268f584d0f299f3507a6bf78e987978fb))
* **workflows:** regenerate HTML [skip ci] ([990743a](https://github.com/AllenCell/biofile-segmentation/commit/990743a00bc96ba105bd8b6dea8fa1a7d73de4bf))
* **workflows:** regenerate HTML [skip ci] ([e7fe9f1](https://github.com/AllenCell/biofile-segmentation/commit/e7fe9f1437bae9a2cff266901717a6d5c997598c))


### Testing

* **features:** fix the fake-CuPy shim so GPU-machine runs stop failing ([#609](https://github.com/AllenCell/biofile-segmentation/issues/609)) ([32f7b1f](https://github.com/AllenCell/biofile-segmentation/commit/32f7b1ff1c2844bc545566897b1c89d166067f5b))

## [2.29.5](https://github.com/AllenCell/biofile-segmentation/compare/v2.29.4...v2.29.5) (2026-08-07)


### Fixed

* **ci:** bring the AllenCell batch-sync run block under GitHub's 21k limit ([#599](https://github.com/AllenCell/biofile-segmentation/issues/599)) ([2ccc186](https://github.com/AllenCell/biofile-segmentation/commit/2ccc186ee5c4b213a6d8ec7a2f3ca7036d56ca85))
* **ci:** make AllenCell release-mirror failures fail the run ([#601](https://github.com/AllenCell/biofile-segmentation/issues/601)) ([01964c1](https://github.com/AllenCell/biofile-segmentation/commit/01964c1e568d15657e271afcd7431239b1d151f3))
* **ci:** pin mirrored AllenCell release tags and mirror container images ([#593](https://github.com/AllenCell/biofile-segmentation/issues/593)) ([482a846](https://github.com/AllenCell/biofile-segmentation/commit/482a8469fbec7dda243dc051e35a0355d9fae481))
* **ci:** read bfs2-models with a credential that can actually see it ([#600](https://github.com/AllenCell/biofile-segmentation/issues/600)) ([f8bf007](https://github.com/AllenCell/biofile-segmentation/commit/f8bf007128c3324e9f4aa2fcd14fc83ecc6f05ac))
* **deps:** replace PyQt6 with PySide6 and make bioio-czi opt-in for GPL compatibility ([#586](https://github.com/AllenCell/biofile-segmentation/issues/586)) ([cd6a4fc](https://github.com/AllenCell/biofile-segmentation/commit/cd6a4fc40cf2e6a66762e0b51ef1854475fc7123))
* Ensure Cellpose 4 loads requested models via pretrained_model= ([#597](https://github.com/AllenCell/biofile-segmentation/issues/597)) ([00cfb91](https://github.com/AllenCell/biofile-segmentation/commit/00cfb91e4db8b9312b9e4a0de13bcb84a554ddb7))
* **preprocessing:** make dual nuclei merge actually run and segment the merged channel ([#598](https://github.com/AllenCell/biofile-segmentation/issues/598)) ([1076662](https://github.com/AllenCell/biofile-segmentation/commit/1076662a9167c25ea6a459a92534e968ca7c4dee))
* **ui:** let the Trained Model selector accept a typed model path ([#596](https://github.com/AllenCell/biofile-segmentation/issues/596)) ([680a796](https://github.com/AllenCell/biofile-segmentation/commit/680a79655bcb016c8fea6a99239156567b81249d))


### Changed

* **ci:** move the per-PR sync loop out of the run: block, and stop it losing PR comments ([#603](https://github.com/AllenCell/biofile-segmentation/issues/603)) ([907e917](https://github.com/AllenCell/biofile-segmentation/commit/907e917e86652852b9b647f7ea4a7cd04bfbdde6))


### Documentation

* add empirically-verified codebase remediation plan ([f400ab9](https://github.com/AllenCell/biofile-segmentation/commit/f400ab9242dee5a724d4ff1c385fef1e1d5308ed))
* add master fix register for parallel worktree implementation ([e27d77d](https://github.com/AllenCell/biofile-segmentation/commit/e27d77dd5f0a1ac31d30e49758c426e8d118c62f))
* correct C3 severity in the register — Critical, not Medium ([dbc494f](https://github.com/AllenCell/biofile-segmentation/commit/dbc494ffbaf73e873aa12b5d81d405042a502b3a))
* correct C4 to Critical and record lane progress ([cc7e3ea](https://github.com/AllenCell/biofile-segmentation/commit/cc7e3ea2def559b2124234828b87fc0a46e45b02))
* correct CodeRabbit CLI flags in the commit-push-pr command ([#615](https://github.com/AllenCell/biofile-segmentation/issues/615)) ([f278e89](https://github.com/AllenCell/biofile-segmentation/commit/f278e898af1ee187593f1956ab231dfe61573a59))
* correct CodeRabbit CLI flags in the pre-push review step ([#614](https://github.com/AllenCell/biofile-segmentation/issues/614)) ([3e95d93](https://github.com/AllenCell/biofile-segmentation/commit/3e95d938c9d93fc0304f8b84b7035c8c1f864efd))
* correct stale main-env torch refs and the CP3 Python version ([#592](https://github.com/AllenCell/biofile-segmentation/issues/592)) ([10800a4](https://github.com/AllenCell/biofile-segmentation/commit/10800a4ed508ea4e6a1e201b02c3d8c6c6b83630))
* intake M01 — chunked GLCM crashes on GPU ([68d8cc6](https://github.com/AllenCell/biofile-segmentation/commit/68d8cc6001b4570aa71cacbfb7a4cc61e935d379))
* intake M02 — EDT test converts CuPy arrays with np.asarray ([9e6b28c](https://github.com/AllenCell/biofile-segmentation/commit/9e6b28ca5e4efff36ca91b2cd3720ed5d61a3579))
* merge safety assessment and merge-order plan for the 14 open PRs ([f5b8d9c](https://github.com/AllenCell/biofile-segmentation/commit/f5b8d9c66c8d8dae6f67770654624538daf3cdae))
* re-classify M01 as a test bug, not a production bug ([66bb59a](https://github.com/AllenCell/biofile-segmentation/commit/66bb59a31edf4904ad579d504e12cc2ace4bcdb2))
* re-scope C23 — the cited hot site is dead code ([6fb447d](https://github.com/AllenCell/biofile-segmentation/commit/6fb447dbe1dea5e067ea7460cde89ef7bfa09f59))
* record lane 01 results and cross-cutting implementation traps ([cce19d2](https://github.com/AllenCell/biofile-segmentation/commit/cce19d2e34af4fce3e4369ece907fbf11c071292))
* record lane 02 as partial and promote its six items to CONFIRMED ([9029475](https://github.com/AllenCell/biofile-segmentation/commit/90294752e94fef77371038af3c65f99e940740ac))
* record lanes 03/06 and the fix-exposes-downstream-bug trap ([aa3d771](https://github.com/AllenCell/biofile-segmentation/commit/aa3d7718450cf7a36ad8ea7ee7ae9a2be56fe1ea))
* record lanes 07 and 09, and that GPU timing on this box is unreliable ([4e4d547](https://github.com/AllenCell/biofile-segmentation/commit/4e4d547ea4e3497c4a06aca3e0730e7ccb1f75b5))
* update CLAUDE.md - CodeRabbit in-place comment edits and force-push re-review cost ([47d7c45](https://github.com/AllenCell/biofile-segmentation/commit/47d7c45968fdcbc585e0d0b2f6f91d92b217f353))
* **workflows:** regenerate HTML [skip ci] ([d921fcb](https://github.com/AllenCell/biofile-segmentation/commit/d921fcb8e6eec31e1351f7f34bcfb3e20503e1e6))

## [2.29.4](https://github.com/AllenCell/biofile-segmentation/compare/v2.29.3...v2.29.4) (2026-08-04)


### Fixed

* **cli:** make features/classify/postprocess runnable in headless batch mode ([#578](https://github.com/AllenCell/biofile-segmentation/issues/578)) ([a2eff9d](https://github.com/AllenCell/biofile-segmentation/commit/a2eff9d4a9018b31790f6860461471d3fbe0f4b8))
* **preprocessing:** make affine channel alignment crop every output to the same dims ([#580](https://github.com/AllenCell/biofile-segmentation/issues/580)) ([642c914](https://github.com/AllenCell/biofile-segmentation/commit/642c9141de7bd0335ea235ce7945af4c1c1e5fd6))
* **scripts:** port the Windows wrapper fixes to the Linux .sh mirror ([#581](https://github.com/AllenCell/biofile-segmentation/issues/581)) ([e5f7a16](https://github.com/AllenCell/biofile-segmentation/commit/e5f7a168e3c8e96a96488160f524a128cfb72003))
* stop parsing the plate well name as the channel index ([#587](https://github.com/AllenCell/biofile-segmentation/issues/587)) ([1272975](https://github.com/AllenCell/biofile-segmentation/commit/12729756fa58edadbb4c1fe49e1992664c8777a9))
* **visualization:** load all OME-Zarr channels and mask layers in napari ([#576](https://github.com/AllenCell/biofile-segmentation/issues/576)) ([6f3deff](https://github.com/AllenCell/biofile-segmentation/commit/6f3deff2e4695a047dbaf26e880c5bfa0e9e5b70))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([7e49162](https://github.com/AllenCell/biofile-segmentation/commit/7e49162307eca5d64e58a943a135ace49c0c26c5))


### CI/CD

* bump actions/setup-python from 6 to 7 ([779773f](https://github.com/AllenCell/biofile-segmentation/commit/779773fa91a4eec596a06a89eddf1cddedf5af1e))
* migrate to astral-sh/setup-uv and parallelize tests ([#585](https://github.com/AllenCell/biofile-segmentation/issues/585)) ([81f2532](https://github.com/AllenCell/biofile-segmentation/commit/81f25327bde3acf33a1cd29a064ba1222a1fddc5))

## [2.29.3](https://github.com/AllenCell/biofile-segmentation/compare/v2.29.2...v2.29.3) (2026-07-24)


### Fixed

* crop GPU CUDA illegal-address crash + silence bioio-ome-tiff probe warning ([#573](https://github.com/AllenCell/biofile-segmentation/issues/573)) ([02a3bd9](https://github.com/AllenCell/biofile-segmentation/commit/02a3bd96ce3254652ea1ea726f9eaf460e466600))
* **preprocessing:** run crop object-count Z-extent on CPU (Blackwell cupyx.ndimage illegal address) ([#575](https://github.com/AllenCell/biofile-segmentation/issues/575)) ([e1b7769](https://github.com/AllenCell/biofile-segmentation/commit/e1b7769f021304253d2539ffff47773a5ae9588d))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([4d7ee3c](https://github.com/AllenCell/biofile-segmentation/commit/4d7ee3c1bf31613d81cd2386fb05e30c5c4babe9))

## [2.29.2](https://github.com/AllenCell/biofile-segmentation/compare/v2.29.1...v2.29.2) (2026-07-23)


### Fixed

* **preprocessing:** skip --optimize-contrast on self-calibrated denoise configs ([#571](https://github.com/AllenCell/biofile-segmentation/issues/571)) ([09c1c63](https://github.com/AllenCell/biofile-segmentation/commit/09c1c63eafc81052772355de43471fbbf5910083))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([5b94b7c](https://github.com/AllenCell/biofile-segmentation/commit/5b94b7ccec6f1c01c0b56d03eab2d6b8417cb0df))

## [2.29.1](https://github.com/AllenCell/biofile-segmentation/compare/v2.29.0...v2.29.1) (2026-07-23)


### Fixed

* **preprocessing:** derive dynamic/selfcal raw_max mult from channel roles ([#569](https://github.com/AllenCell/biofile-segmentation/issues/569)) ([8a21b97](https://github.com/AllenCell/biofile-segmentation/commit/8a21b977f83c27de322e54e49c750308eb66c9ed))
* **preprocessing:** forward per-row const_ch so per-position denoise applies (blown-out fix) ([#568](https://github.com/AllenCell/biofile-segmentation/issues/568)) ([45ba8e6](https://github.com/AllenCell/biofile-segmentation/commit/45ba8e6c1355fea2d14ff060e7c72edbdda6ce46))
* **scripts:** escape &lt; and &gt; in Windows bat echo help text ([#570](https://github.com/AllenCell/biofile-segmentation/issues/570)) ([484ac0b](https://github.com/AllenCell/biofile-segmentation/commit/484ac0b9279a5be90360522000b630f012d5c0a5))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([065c335](https://github.com/AllenCell/biofile-segmentation/commit/065c3350960084ee5a9600733518a8fa48380b54))

## [2.29.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.28.0...v2.29.0) (2026-07-23)


### Added

* **cli:** add stage selection + classifier wiring to label-free batch scripts ([#565](https://github.com/AllenCell/biofile-segmentation/issues/565)) ([5bdc298](https://github.com/AllenCell/biofile-segmentation/commit/5bdc298262c02cece32280c15342207a602b90be))
* **cli:** label-free .bat/CLI feature parity + canonical defaults + CNR cross-source crops ([#556](https://github.com/AllenCell/biofile-segmentation/issues/556)) ([ba0f960](https://github.com/AllenCell/biofile-segmentation/commit/ba0f960e8a4787a75f585c3162be475b96956c8e))
* **preprocessing:** per-position optimize-contrast (scope=plate|position) via filelist const_ch ([#562](https://github.com/AllenCell/biofile-segmentation/issues/562)) ([78b1f34](https://github.com/AllenCell/biofile-segmentation/commit/78b1f346b1dd4b6686377b70105f3f86a6c533a8))
* **training:** recipe defaults (early-stop/snapshot/CNR) + runtime report + per-candidate loss sweep ([#561](https://github.com/AllenCell/biofile-segmentation/issues/561)) ([77b08d4](https://github.com/AllenCell/biofile-segmentation/commit/77b08d4f49a18802861f7a5cd52aaf59a350ca08))


### Fixed

* **ci:** fail AllenCell batch sync/pull when PRs do not land ([#555](https://github.com/AllenCell/biofile-segmentation/issues/555)) ([494beee](https://github.com/AllenCell/biofile-segmentation/commit/494beee49b036887a393654844d0b586577ae409))
* **ci:** fetch LFS objects in AllenCell push sync ([#553](https://github.com/AllenCell/biofile-segmentation/issues/553)) ([5e60c77](https://github.com/AllenCell/biofile-segmentation/commit/5e60c775f30f623e39094212cc02e05ba4f3b74a))
* **preprocessing:** unify denoise contrast stretching across all bat/sh scripts ([#557](https://github.com/AllenCell/biofile-segmentation/issues/557)) ([ef74736](https://github.com/AllenCell/biofile-segmentation/commit/ef74736258f38acc27291ceec8d178bd0afc170d))


### Changed

* **preprocessing:** shared denoise-contrast recast in bfs2/, GUI matches headless ([#558](https://github.com/AllenCell/biofile-segmentation/issues/558)) ([9715486](https://github.com/AllenCell/biofile-segmentation/commit/97154869835a9ee77931e4e567ace90f36dd1fcb))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([ed32de8](https://github.com/AllenCell/biofile-segmentation/commit/ed32de88729eb78b005d67ab433e0589f6c3376f))

## [2.28.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.27.0...v2.28.0) (2026-07-20)


### Added

* **training:** add low-CNR crop rejection gate for label-free training ([#551](https://github.com/AllenCell/biofile-segmentation/issues/551)) ([a7d522c](https://github.com/AllenCell/biofile-segmentation/commit/a7d522c1e6caddaac9eda8b814b24797cac7e857))
* **training:** aggregate fine-grained mitotic phases into a rolled-up "mitotic" recall ([#547](https://github.com/AllenCell/biofile-segmentation/issues/547)) ([61a70bf](https://github.com/AllenCell/biofile-segmentation/commit/61a70bf0c5a4d293833cca9007059cdb1f53a6f2))
* **training:** eval-every-N-epochs knob + drop partial batches so torch.compile stays warm ([#550](https://github.com/AllenCell/biofile-segmentation/issues/550)) ([e089f65](https://github.com/AllenCell/biofile-segmentation/commit/e089f65ebd1cd9157e10c9ee0299b1c4e2586af0))


### Fixed

* **ui:** pin BFS2_MODELS_DIR so bundled models survive a launch from any CWD ([#549](https://github.com/AllenCell/biofile-segmentation/issues/549)) ([ccdf3e0](https://github.com/AllenCell/biofile-segmentation/commit/ccdf3e0359889c8dbb84060029dd3d88b1da6718))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([08c86f9](https://github.com/AllenCell/biofile-segmentation/commit/08c86f93c6c53115b0f6b1847b3076bc3a0b1fc5))

## [2.27.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.26.1...v2.27.0) (2026-07-18)


### Added

* capture input+output denoise float-stats; batch-norm reads sidecars (robust recast) ([ab3b4a6](https://github.com/AllenCell/biofile-segmentation/commit/ab3b4a618bb5c7c22f4627baa439c0594dd5803d))
* **preprocessing:** bead channel-alignment integration + trust object-count crop Z-extent in z-attenuation ([ae1bb77](https://github.com/AllenCell/biofile-segmentation/commit/ae1bb772b61f9958f375c0f8e8fbbee584090be4))
* **preprocessing:** bead_path filelist column + in-app bead-alignment matrix generation ([8d86dc8](https://github.com/AllenCell/biofile-segmentation/commit/8d86dc8d3728f47005447ccdb0819ac6d445a8cc))
* **preprocessing:** debris-robust raw_max (per-slice-p99-median) + dynamic method + robust 3D-bbox crop z-extent; z-atten occupancy fixes ([81fa677](https://github.com/AllenCell/biofile-segmentation/commit/81fa677470cf36e0897bc231561c3bdd6ef1577b))
* **preprocessing:** MIP+Otsu XY-crop detection robust to granular scatter ([#540](https://github.com/AllenCell/biofile-segmentation/issues/540)) ([6ae046f](https://github.com/AllenCell/biofile-segmentation/commit/6ae046fa8da651b413c494a0685daf604c41db2d))
* **preprocessing:** object-count 3D-bbox Z-extent (robust to autofluorescence) ([245b8a4](https://github.com/AllenCell/biofile-segmentation/commit/245b8a409d533c7f0674bd7ef5de3a94fdd33cf1))
* **preprocessing:** occupancy z_fit_end + boundary taper for z-atten; approved denoise recast algorithm ([5fbc5de](https://github.com/AllenCell/biofile-segmentation/commit/5fbc5ded90cfb0e522723ff28dcae4550485388c))
* **preprocessing:** overlay pre-mask delta_z in z-atten QC so masking is visible ([76f9522](https://github.com/AllenCell/biofile-segmentation/commit/76f95221926e790cef75f51ed30449e65732de1e))
* **preprocessing:** propagate bead-aligned edge-crop to sibling preprocessing crop dirs ([8b2e1b8](https://github.com/AllenCell/biofile-segmentation/commit/8b2e1b8175e41c3fc86c89a61f5ba6c6f62029f8))
* **tools:** --optimize-contrast 2-pass in process_and_train (shared by scripts 3 & 5) ([c552069](https://github.com/AllenCell/biofile-segmentation/commit/c552069950ace3c88c9336e28f2f141154bb6de5))
* **tools:** add train_5_good.sh — label-free train on the 5 completed barcodes ([4a91e12](https://github.com/AllenCell/biofile-segmentation/commit/4a91e1230d677c580865dacf820636d8a9918e5f))
* **tools:** base-params guardrail, GPU-aware training, token cleanup ([c7fb111](https://github.com/AllenCell/biofile-segmentation/commit/c7fb1116d3f0488f27f7a508e095c91b76d70487))
* **tools:** batch_norm --nuclei-low-pct for role-specific out_min floor ([04c721a](https://github.com/AllenCell/biofile-segmentation/commit/04c721a98de89556a988ac1b940bd8e4d1fa3880))
* **tools:** batch_norm --out-max-percentile (preserve bright at the output recast) ([7e040da](https://github.com/AllenCell/biofile-segmentation/commit/7e040daf6bae5903d7793d44a7ea8716d40c240c))
* **tools:** batch_norm --out-min-black-point for a uniform uint16 out_min black point ([04a5126](https://github.com/AllenCell/biofile-segmentation/commit/04a51265a74e62ff7b41799bc79a1f6ef3b93dc9))
* **tools:** batch_norm keeps no_batch_norm + batch_norm config copies ([471dd16](https://github.com/AllenCell/biofile-segmentation/commit/471dd16031985b44f0001b9d2fd2a1f98e088f54))
* **tools:** batch_norm raw_max = configurable percentile, full-Z (A+C) ([5d2bff1](https://github.com/AllenCell/biofile-segmentation/commit/5d2bff18fa02ecd97deffe0856043beb291922fb))
* **tools:** bead-alignment QC — detection overlay, projection montage, napari z-stacks ([5609da4](https://github.com/AllenCell/biofile-segmentation/commit/5609da482c09858c98216fa05a3fe774d53919b6))
* **tools:** bead-alignment single-file scoring, comment-scanning, imaging deps ([ec1a642](https://github.com/AllenCell/biofile-segmentation/commit/ec1a642ba25e56475ab5d79b2bb01b9ad6e2fe3f))
* **tools:** build BFS-GUI-canonical project layout (configs/ + paths_csv/) ([56467fd](https://github.com/AllenCell/biofile-segmentation/commit/56467fd2e2fa376659a542704d2eb6d8ce908379))
* **tools:** camera/channel alignment from bead calibration image ([31ac47f](https://github.com/AllenCell/biofile-segmentation/commit/31ac47f1b9ff74f2b69d8d0134643938c3cd9df2))
* **tools:** channels-scope + stacks prompts, batch-process + process-and-train bats ([6b839a9](https://github.com/AllenCell/biofile-segmentation/commit/6b839a95c09b46c69e807b97da7c829e70e772c4))
* **tools:** clickable Windows .bat launchers + issues→filelists driver ([b09d989](https://github.com/AllenCell/biofile-segmentation/commit/b09d98999c9b57e12347c00803e136f7062abb5c))
* **tools:** configurable raw_max percentile for batch-norm (histogram-derived) ([273d936](https://github.com/AllenCell/biofile-segmentation/commit/273d936b94e5d504d7c809882ba0264161d34be5))
* **tools:** cross-batch CNR/intensity QC report + batch-norm assessment ([4c33d99](https://github.com/AllenCell/biofile-segmentation/commit/4c33d996751b965717eaf6486e3b472dbb1ade97))
* **tools:** dump GitHub issue texts alongside the alignment inspection report ([2c42db9](https://github.com/AllenCell/biofile-segmentation/commit/2c42db9d9aa3edc9371f273daa553f9bce2d2cce))
* **tools:** GUI-vs-headless compare tool, Beaker processing target, unified routes ([2dc9b69](https://github.com/AllenCell/biofile-segmentation/commit/2dc9b697feb1b8366eeede399fe442bb0ac6de7c))
* **tools:** guided cross-channel bead matching, robust fit, per-bead zoom + 2ch TIFs ([0e86762](https://github.com/AllenCell/biofile-segmentation/commit/0e867628f537bbc8fc9091d9ffa082668b14f1f0))
* **tools:** offer to persist GITHUB_TOKEN to the Windows user env ([7e06821](https://github.com/AllenCell/biofile-segmentation/commit/7e06821957992f299070a372faa94d4e98295db0))
* **tools:** params-variant prompt in 3/4/5; batch_norm requires &gt;=2 barcodes ([b1dd250](https://github.com/AllenCell/biofile-segmentation/commit/b1dd250382e048e21c36bc4307105bbe2956cac1))
* **tools:** per-barcode channel_map.csv + Linux .sh scripts ([47f8587](https://github.com/AllenCell/biofile-segmentation/commit/47f8587b20f135a2b1b564e0e0561682e304bf56))
* **tools:** per-plate denoise batch normalization (7_batch_norm) ([e3db351](https://github.com/AllenCell/biofile-segmentation/commit/e3db351f84ddd54fdc92d0a6432650d52f01043c))
* **tools:** phase-correlation pre-alignment + inspect-from-issues for channel alignment ([da5cf00](https://github.com/AllenCell/biofile-segmentation/commit/da5cf002c41c4193581ba570ffb3270ac0acd46f))
* **tools:** prompt for output paths in bats 2-5 ([e253352](https://github.com/AllenCell/biofile-segmentation/commit/e2533527617c3ec70802dc97ec23bb13ee258e0e))
* **tools:** redenoise_biliverdin.sh — role-specific out_min re-denoise ([14ad772](https://github.com/AllenCell/biofile-segmentation/commit/14ad77237238b09ad33b965f1658c9a7547019fe))
* **tools:** replace full-FOV montage with 4 Z-binned per-bead zoom montages ([b98f376](https://github.com/AllenCell/biofile-segmentation/commit/b98f376072f7442d3a98d6d5b537c8caf107e682))
* **tools:** run FMS-needing scripts under an external (Windows/pyenv) Python from WSL2 ([b3b6bdb](https://github.com/AllenCell/biofile-segmentation/commit/b3b6bdb42f981b7ea69e895e293879be4996ba8d))
* **tools:** run-type output layout so runs don't overwrite (no_batch_norm/batch_norm) ([0270fb6](https://github.com/AllenCell/biofile-segmentation/commit/0270fb6d2921e50fdf1022ab7806aa38ce5caba1))
* **training:** composable edge losses, deep supervision, throughput wins for label-free ([#539](https://github.com/AllenCell/biofile-segmentation/issues/539)) ([1fa6557](https://github.com/AllenCell/biofile-segmentation/commit/1fa6557858a5f489b70e3bd91fd55d5e4a0a7534))
* **training:** composite cell seg-eval + per-pair gold resolution for pooled runs ([#545](https://github.com/AllenCell/biofile-segmentation/issues/545)) ([29285a8](https://github.com/AllenCell/biofile-segmentation/commit/29285a8f3389415e03a7d7b3ccdcd735ed36a882))
* **training:** label-free data-scaling learning curve + fixed-holdout split + Tversky default ([#543](https://github.com/AllenCell/biofile-segmentation/issues/543)) ([4353ee3](https://github.com/AllenCell/biofile-segmentation/commit/4353ee374cc28a0c504c38783c77d25684ea191b))
* **training:** phenotype-aware label-free seg-eval (mitotic recall + per-class curves) ([#542](https://github.com/AllenCell/biofile-segmentation/issues/542)) ([8c274c0](https://github.com/AllenCell/biofile-segmentation/commit/8c274c08cb006fab60faeac09518073c737d02f8))


### Fixed

* address CodeRabbit review on PR [#533](https://github.com/AllenCell/biofile-segmentation/issues/533) (docs + scripts) ([348b847](https://github.com/AllenCell/biofile-segmentation/commit/348b84705f55984053176426a0e9c721951d627f))
* **classification:** classify stage used BatchClassifier.load (does not exist) ([#544](https://github.com/AllenCell/biofile-segmentation/issues/544)) ([77ae79c](https://github.com/AllenCell/biofile-segmentation/commit/77ae79c8e1f1f77c12f90882515dd125335d30b3))
* **cli:** exclude pre-installed fork wheels from cp314t installer resolve ([#534](https://github.com/AllenCell/biofile-segmentation/issues/534)) ([66e0bc5](https://github.com/AllenCell/biofile-segmentation/commit/66e0bc5df7724b09b2c236160bd7ec5a2223b7c8))
* **preprocessing:** exclude apoptotic/mitotic debris from the z-attenuation gain fit ([da06342](https://github.com/AllenCell/biofile-segmentation/commit/da06342608369a49eacbe2b8e007e85416b8643c))
* **preprocessing:** finalize label-free recast — out_min=mode (both channels), occ_floor=1% ([d8cf2a4](https://github.com/AllenCell/biofile-segmentation/commit/d8cf2a4cc043fafddd6fec4641535059e2ab0c3c))
* **preprocessing:** flip dynamic out_min_pct default 65-&gt;0 in denoise_parallel too ([5f60b68](https://github.com/AllenCell/biofile-segmentation/commit/5f60b68451ca144321578600ed1e37034fba3260))
* **preprocessing:** keep crop z-extra volumes paired with their channel IDs ([f3192cd](https://github.com/AllenCell/biofile-segmentation/commit/f3192cd452c6d4de407add3c2b51f3f76dc28559))
* **preprocessing:** mask compact apoptotic/mitotic objects from z-atten fit signal ([7ba8695](https://github.com/AllenCell/biofile-segmentation/commit/7ba8695cc1900e8ab61964959a53d3d3ca41640c))
* **preprocessing:** retry XY crop with robust threshold when it collapses to full frame ([ebd937f](https://github.com/AllenCell/biofile-segmentation/commit/ebd937fef3f31b4760e178fafe17360bb9979952))
* **preprocessing:** serialize concurrent align + correct converge_resume config paths ([3ff0cc3](https://github.com/AllenCell/biofile-segmentation/commit/3ff0cc36a17beaa8bb00e7b946e7224260851d96))
* **preprocessing:** stop 3D-bbox Z-crop drifting + persist crop box to source filelist ([e6013fa](https://github.com/AllenCell/biofile-segmentation/commit/e6013fa23e60149a9b56a0b1589f37239db032d8))
* **preprocessing:** thread real per-scene crop coords to black-ref on re-runs (BR/raw mismatch) ([5ceecf6](https://github.com/AllenCell/biofile-segmentation/commit/5ceecf6002f7dd89c08fbf6d5f24aa09149926d0))
* **preprocessing:** unify crop on shared multi-channel BR-subtracted path (GUI == headless) ([54dcb2e](https://github.com/AllenCell/biofile-segmentation/commit/54dcb2e779ccbc6eeaaf392ff2432dc5f15428ab))
* **preprocessing:** use raw_path_stem for crop diag tag (ruff F821 on get_path_stem) ([abaa13e](https://github.com/AllenCell/biofile-segmentation/commit/abaa13e2e8cf3d6c87f0e2aebe18ab282ba10dda))
* prevent silent model substitution when cpdino dependencies missing ([#535](https://github.com/AllenCell/biofile-segmentation/issues/535)) ([736be30](https://github.com/AllenCell/biofile-segmentation/commit/736be30e8486d6a8309277d32ad4759660478d0f))
* **tools:** accept plate folder as project root; remember build location ([8362b6d](https://github.com/AllenCell/biofile-segmentation/commit/8362b6d6c1dae516195d06ed9f8b5f1231e65fb0))
* **tools:** add corrected converge_resume.sh (was dropped by a bad git add) ([3b010ff](https://github.com/AllenCell/biofile-segmentation/commit/3b010ff1dc490fd7334030ebc1cc731f957348b7))
* **tools:** batch_norm --out-max-percentile default 99 -&gt; 99.99 ([7b2d9db](https://github.com/AllenCell/biofile-segmentation/commit/7b2d9dbb35d59bb00308ffb01d08d1d9e01a82ad))
* **tools:** batch-norm writes out_min/out_max in CP3-float scale (was uint16, broke contrast) ([31861a0](https://github.com/AllenCell/biofile-segmentation/commit/31861a0f1d6784fe28a32ba1766cd0acb70dadea))
* **tools:** correct converge-resume against actual project layout ([59cb2be](https://github.com/AllenCell/biofile-segmentation/commit/59cb2bee785c50aa854ed4d427cf4086f9ec203e))
* **tools:** force FL correction channels; auto-detect CP3 denoise env; single-line bat commands ([4c32230](https://github.com/AllenCell/biofile-segmentation/commit/4c32230e92fc0d4b9d469b23132f7193ca06ebd8))
* **tools:** gate converge_resume on editable-source bfs2 (not stale pinned copy) ([014d180](https://github.com/AllenCell/biofile-segmentation/commit/014d180f8f039be6dae56c9520d70739fe922dd6))
* **tools:** group batch-norm z-score verification by role, not channel index ([84630b7](https://github.com/AllenCell/biofile-segmentation/commit/84630b7941ea3ba4c393f6e4ebd0717bc2536e32))
* **tools:** guarantee run folders are self-contained (filelist + params) ([f3827c6](https://github.com/AllenCell/biofile-segmentation/commit/f3827c67aede95b7471b020dc499c59bdb1581f8))
* **tools:** non-destructive stack limit + FL preprocess channels ([caff909](https://github.com/AllenCell/biofile-segmentation/commit/caff909d49e2b2bbcf887b9fc29462e294421584))
* **tools:** per-barcode channel assignment + issue-scope prompt ([704b6b2](https://github.com/AllenCell/biofile-segmentation/commit/704b6b2e83c5108c17ff7b001ea1cd57c70e5e91))
* **tools:** prompt for BFS + aicsfiles paths in install bat ([617f505](https://github.com/AllenCell/biofile-segmentation/commit/617f505b667123708a0f0d2ca96836e7e08250b6))
* **tools:** propagate batch_norm const_ch to configs/, not root (denoise read defaults) ([15f692f](https://github.com/AllenCell/biofile-segmentation/commit/15f692fce8497c1b655417436c980e038d0450e9))
* **tools:** read old recast from pristine *_no_batch_norm snapshot for back-conversion ([d143fd7](https://github.com/AllenCell/biofile-segmentation/commit/d143fd7542fd2f08d3bd86f1df08e27691169819))
* **tools:** redenoise_biliverdin now 2-pass (raw_max coupling) + configs propagation ([fa8282d](https://github.com/AllenCell/biofile-segmentation/commit/fa8282d9a1d4e33c3da732a972135820f48b7dc3))
* **tools:** refresh channel_name_map per barcode in the remapped params CSV ([7d11ef7](https://github.com/AllenCell/biofile-segmentation/commit/7d11ef78bc04bf4a975fc3a46b76bf7d55928867))
* **tools:** resolve bfs CLI path in process_and_train (works when run directly) ([1bad93c](https://github.com/AllenCell/biofile-segmentation/commit/1bad93cf854e1095ed625f1ded37df3b88f8c327))
* **training:** share the label-free z-score cache across models under one output dir ([#541](https://github.com/AllenCell/biofile-segmentation/issues/541)) ([383ba34](https://github.com/AllenCell/biofile-segmentation/commit/383ba346993414c5333107889b889b2d7469c063))


### Performance

* **preprocessing:** keep GPU slots fed for small-batch denoise (2-GPU underuse) ([c8932ef](https://github.com/AllenCell/biofile-segmentation/commit/c8932ef984943da70366d950a2c309bdbbb99d16))
* **preprocessing:** use cpu_workers parallelism for black-ref/z-atten (match GUI walltime) ([86028d3](https://github.com/AllenCell/biofile-segmentation/commit/86028d385cf03f5c838a8841e0438a1272af012d))
* **tools:** GPU-accelerate bead alignment (CuPy + CPU fallback), cut RAM ~10x ([e6500dc](https://github.com/AllenCell/biofile-segmentation/commit/e6500dc8ccc766468b88b42cbf85adc3dea94638))


### Documentation

* add label-free-from-issues runbook + Windows 5-stack quickstart ([e0ce7d1](https://github.com/AllenCell/biofile-segmentation/commit/e0ce7d18754530072912cd2eb96a830bb7628a99))
* label-free-from-issues runbook + Windows 5-stack quickstart ([4a2487b](https://github.com/AllenCell/biofile-segmentation/commit/4a2487bacb0985658f4a8b4029b995b97c26d04f))
* **tools:** add converge_resume README (playbook + SRC/BFS editable gotcha) ([3d8ebf1](https://github.com/AllenCell/biofile-segmentation/commit/3d8ebf1b825d543cdfd1b6c41872aa7a03cd616f))
* **workflows:** regenerate HTML [skip ci] ([6196b2b](https://github.com/AllenCell/biofile-segmentation/commit/6196b2bfd19193c77b02a0cafa0523385f01c593))


### Testing

* **preprocessing:** disable object-count Z override in crop-logic tests ([9429566](https://github.com/AllenCell/biofile-segmentation/commit/94295660312ddd70248ad9906cb7d0579efb977f))
* **preprocessing:** mark TRT thread-safety forward test gpu + run on real CUDA ([75fe32c](https://github.com/AllenCell/biofile-segmentation/commit/75fe32ceaa00f4ad0f9403cf95b8ed814b33d237))
* **tools:** make beaker-submit argv test OS-agnostic (Windows path separators) ([2cd2e40](https://github.com/AllenCell/biofile-segmentation/commit/2cd2e40599f8ff6c696c86f773ab56a64b2f7803))

## [2.26.1](https://github.com/AllenCell/biofile-segmentation/compare/v2.26.0...v2.26.1) (2026-07-10)


### Fixed

* **cli:** verify TLS for frozen installer fork-wheel downloads ([#531](https://github.com/AllenCell/biofile-segmentation/issues/531)) ([3e1ecb5](https://github.com/AllenCell/biofile-segmentation/commit/3e1ecb5e206f694a0c4e7d9fa4736c63a7fe989d))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([a087c80](https://github.com/AllenCell/biofile-segmentation/commit/a087c80a4c8e878fe335c1086b877840625288a4))

## [2.26.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.25.1...v2.26.0) (2026-07-10)


### Added

* CLI/GUI parameter parity + tracking z_scale/tuning fixes ([#523](https://github.com/AllenCell/biofile-segmentation/issues/523)) ([cbd02a0](https://github.com/AllenCell/biofile-segmentation/commit/cbd02a00b39661ec73123fbba66542c62c7f7304))


### Fixed

* **install:** hold torch at 2.12.1 for TensorRT + add CuPy CTK headers on Windows ([#525](https://github.com/AllenCell/biofile-segmentation/issues/525)) ([ee0a484](https://github.com/AllenCell/biofile-segmentation/commit/ee0a484b3e25d3728ba47c460f59034091a38406))
* **segmentation:** honor ROI detection channel and max projection ([#527](https://github.com/AllenCell/biofile-segmentation/issues/527)) ([9c1e675](https://github.com/AllenCell/biofile-segmentation/commit/9c1e6758bdbcd3adb866aaf80333e00d77bc6c9d))
* **tracking:** register track_min_volume_um3 + remove vestigial pre-2.0 cost params ([#528](https://github.com/AllenCell/biofile-segmentation/issues/528)) ([19d068f](https://github.com/AllenCell/biofile-segmentation/commit/19d068f50e048d0185268196dd47b7e829709d25))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([6307caa](https://github.com/AllenCell/biofile-segmentation/commit/6307caa5b7d10b5feee77bf190bdec2d0f3ff1f1))

## [2.25.1](https://github.com/AllenCell/biofile-segmentation/compare/v2.25.0...v2.25.1) (2026-07-09)


### Fixed

* **preprocessing:** denoise multi-channel 'all', write-rate slowdown, and multi-GPU defaults ([#520](https://github.com/AllenCell/biofile-segmentation/issues/520)) ([4f5e7df](https://github.com/AllenCell/biofile-segmentation/commit/4f5e7df5380ef1ef69ab42c858af6d29c9cc3d9b))
* prevent window wedging when frame linking fails ([#521](https://github.com/AllenCell/biofile-segmentation/issues/521)) ([27e7c27](https://github.com/AllenCell/biofile-segmentation/commit/27e7c27d1a60a1af88fcb14148ddfff89da98c83))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([e7fdeb8](https://github.com/AllenCell/biofile-segmentation/commit/e7fdeb836ce4e59b4682cd75a43a1f7ba9945315))

## [2.25.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.24.0...v2.25.0) (2026-07-08)


### Added

* **workflow:** Claude Code productivity automation — subagents, /loop commands, verify hook, headless process-datasets, Beaker training ([#515](https://github.com/AllenCell/biofile-segmentation/issues/515)) ([741ca41](https://github.com/AllenCell/biofile-segmentation/commit/741ca418c8fbfa252ae8ec5e45e01142619872ce))


### Fixed

* **ci:** rebuild-and-retry workflow-HTML push to survive concurrent main pushes ([#513](https://github.com/AllenCell/biofile-segmentation/issues/513)) ([6561a0f](https://github.com/AllenCell/biofile-segmentation/commit/6561a0f95f1c7ebed6a069f2072ee5a649e04dfe))
* **tools:** remap *_channel_indices lists and preview_channel per plate layout ([#517](https://github.com/AllenCell/biofile-segmentation/issues/517)) ([1dc501b](https://github.com/AllenCell/biofile-segmentation/commit/1dc501b97cc73228cb9d8da9d2b63f1fd77ff0bd))
* **ui:** debug-mode console logging + concurrent filelist metadata reads ([#516](https://github.com/AllenCell/biofile-segmentation/issues/516)) ([9b25de8](https://github.com/AllenCell/biofile-segmentation/commit/9b25de8f04bd37ad3ba1d6213bfeea2d6ea1d81d))
* **ui:** persist preview channel selection and sync ROI crop dims on auto-save ([#518](https://github.com/AllenCell/biofile-segmentation/issues/518)) ([c3dc362](https://github.com/AllenCell/biofile-segmentation/commit/c3dc36248f6d5bef9e2a0e5afd05f6f817e2b7bb))


### Documentation

* update CLAUDE.md - Load Data debug console level & concurrent metadata reads (PR [#516](https://github.com/AllenCell/biofile-segmentation/issues/516)) ([5462fe4](https://github.com/AllenCell/biofile-segmentation/commit/5462fe41e59927c2f9b9fb1a3c4023855148bff2))
* **workflows:** regenerate HTML [skip ci] ([e2083b1](https://github.com/AllenCell/biofile-segmentation/commit/e2083b19aface596cc0f67a06fad3a8eebac71c6))

## [2.24.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.23.0...v2.24.0) (2026-07-08)


### Added

* **analytics:** phenotype validation of divisions in lineage QC (WS1 Tier 2) ([#511](https://github.com/AllenCell/biofile-segmentation/issues/511)) ([848b444](https://github.com/AllenCell/biofile-segmentation/commit/848b44445309962f87eaa2e862280e4d5d10b5f3))
* **cli:** CellProfiler flags + GPU-slot parity for `bfs features` ([#508](https://github.com/AllenCell/biofile-segmentation/issues/508)) ([75bfc49](https://github.com/AllenCell/biofile-segmentation/commit/75bfc4912397ccbcb34e6012840c65e2f219cfa3))
* **docs:** add demo-gui skill + narrated-video tooling ([#499](https://github.com/AllenCell/biofile-segmentation/issues/499)) ([afebf39](https://github.com/AllenCell/biofile-segmentation/commit/afebf391cef6de0cca3c3fa256ed520ff0a46528))
* **plugins:** add ABP-on-sphere migration null model ([#505](https://github.com/AllenCell/biofile-segmentation/issues/505)) ([fc9f66a](https://github.com/AllenCell/biofile-segmentation/commit/fc9f66a7ecc0244f04803d960804f89c0de5f694))
* process-datasets skill — FMS barcode issues → filelists + params → bfs batch ([#509](https://github.com/AllenCell/biofile-segmentation/issues/509)) ([4199bf1](https://github.com/AllenCell/biofile-segmentation/commit/4199bf1ee778878b5b5bc42853172e3a5df421b0))
* **segmentation:** tracker-driven merge re-segmentation (WS3) ([#504](https://github.com/AllenCell/biofile-segmentation/issues/504)) ([c6f77b9](https://github.com/AllenCell/biofile-segmentation/commit/c6f77b9fac87b6860d4cd76ff7c8b2cdb1f4fd53))
* **tracking:** continuation-relabel merge post-pass ([#507](https://github.com/AllenCell/biofile-segmentation/issues/507)) ([e8f6816](https://github.com/AllenCell/biofile-segmentation/commit/e8f6816688b379a5d781d3b98bc27ebfb6d4b14d))
* **tracking:** phenotype-modulated mitosis gates (WS1 Tier 1) ([#500](https://github.com/AllenCell/biofile-segmentation/issues/500)) ([afee384](https://github.com/AllenCell/biofile-segmentation/commit/afee38424652f79b1d815c53428e8c3e4d622f5c))
* **tracking:** tracked-mask output toggle + geff export on by default ([#501](https://github.com/AllenCell/biofile-segmentation/issues/501)) ([b3d73f6](https://github.com/AllenCell/biofile-segmentation/commit/b3d73f615a35510e5bae6006451da4b4da297801))
* **tracking:** tune lattice defaults (r80), expose mitosis params, add track-accounting QC ([#496](https://github.com/AllenCell/biofile-segmentation/issues/496)) ([389062c](https://github.com/AllenCell/biofile-segmentation/commit/389062c3ddb2ac3ec8c454af5f2d45b79c807f38))
* **utils:** shared async + compressed TIFF writer ([#502](https://github.com/AllenCell/biofile-segmentation/issues/502)) ([3c3daf1](https://github.com/AllenCell/biofile-segmentation/commit/3c3daf151353144c6940d6f71d1aa8bb650db2bf))


### Fixed

* **ci:** run Tests on main so the README badge reflects real status ([#492](https://github.com/AllenCell/biofile-segmentation/issues/492)) ([dd7e6fc](https://github.com/AllenCell/biofile-segmentation/commit/dd7e6fc45f17f9c64cde3b05bad06d4bfe8a8a53))
* **cli:** four bfs batch bugs surfaced by a full training-recipe run ([#506](https://github.com/AllenCell/biofile-segmentation/issues/506)) ([c753630](https://github.com/AllenCell/biofile-segmentation/commit/c75363097d6a3cce1b40c6c985ce20b7b3137dd4))
* **preprocessing:** save BR SensorQC per position, not just per scene index ([8ade0e1](https://github.com/AllenCell/biofile-segmentation/commit/8ade0e1df0cc4134e6416714a457fc0b3e0a9429))
* **preprocessing:** save BR SensorQC per position, not just per scene index ([9e1318d](https://github.com/AllenCell/biofile-segmentation/commit/9e1318d60380be680e16809b9e74b28674c6d114))
* **ui:** discover zarr stores in single-path directory scan ([#497](https://github.com/AllenCell/biofile-segmentation/issues/497)) ([8148859](https://github.com/AllenCell/biofile-segmentation/commit/814885999383ba4d28843910d22f1570f39d9608))
* **ui:** show progress indicator during lineage QC export ([#493](https://github.com/AllenCell/biofile-segmentation/issues/493)) ([aa0091a](https://github.com/AllenCell/biofile-segmentation/commit/aa0091a13d4f5d87041be10afe7d881a981af3a1))


### Performance

* **analytics:** build per-timepoint candidate index once, not per instance ([#494](https://github.com/AllenCell/biofile-segmentation/issues/494)) ([81c5724](https://github.com/AllenCell/biofile-segmentation/commit/81c572417d946ae4e9cae032645f5d07b60cdef2))
* **tracking:** write per-timepoint masks via AsyncTiffWriter (zstd, overlapped) ([#503](https://github.com/AllenCell/biofile-segmentation/issues/503)) ([32751b1](https://github.com/AllenCell/biofile-segmentation/commit/32751b108bc63d50e9573ec32894febe854b70bb))


### Documentation

* update CLAUDE.md - importorskip heavy/optional deps in CI tests ([77c97cd](https://github.com/AllenCell/biofile-segmentation/commit/77c97cdb2435ae84a1e893b49df6d017b7aaf50c))
* **workflows:** regenerate HTML [skip ci] ([7c7aed4](https://github.com/AllenCell/biofile-segmentation/commit/7c7aed4c2fd869c90b0c7328aecc28726cab3b91))

## [2.23.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.22.3...v2.23.0) (2026-07-01)


### Added

* add Beaker hello-world connectivity smoke test ([#461](https://github.com/AllenCell/biofile-segmentation/issues/461)) ([c51adb4](https://github.com/AllenCell/biofile-segmentation/commit/c51adb48953a7d47ad733b9d1bbb61fda1544f4e))
* add interactive Data Viewer (Dash app with napari integration) ([#467](https://github.com/AllenCell/biofile-segmentation/issues/467)) ([bd3ae11](https://github.com/AllenCell/biofile-segmentation/commit/bd3ae112fc26dd243d394ef476d284e783476f76))
* **cli:** --from-scratch flag — scratch weights with an existing model's architecture ([94e5b05](https://github.com/AllenCell/biofile-segmentation/commit/94e5b05944c8247d19791a136ac8efa7f98a993e))
* **cli:** expose label-free training commands; recipe record + seg-eval wiring ([118d127](https://github.com/AllenCell/biofile-segmentation/commit/118d1270abf9291f47c31481062b85ceda313a66))
* Export tracking lineage graphs to geff format ([#489](https://github.com/AllenCell/biofile-segmentation/issues/489)) ([4980322](https://github.com/AllenCell/biofile-segmentation/commit/498032236e0204a32f1e0b7fa087159c511cbf68))
* **install:** wire triton-windows for torch.compile across Windows py3.13/3.14/3.14t ([#482](https://github.com/AllenCell/biofile-segmentation/issues/482)) ([e7f9835](https://github.com/AllenCell/biofile-segmentation/commit/e7f9835fc9de1bc74164bbe5b0b43541c83b388b))
* numeric table sorting, annotation coloring, and Track ID LUT discovery ([#463](https://github.com/AllenCell/biofile-segmentation/issues/463)) ([3ca15f4](https://github.com/AllenCell/biofile-segmentation/commit/3ca15f4b0d473686fcb971b89755704d6433aa58))
* pre-cache cellpose built-in models at build time ([#469](https://github.com/AllenCell/biofile-segmentation/issues/469)) ([8d2b517](https://github.com/AllenCell/biofile-segmentation/commit/8d2b517f889170b761a8be414b9f072b2ea51d00))
* **preprocessing:** label-free eval metrics, model selection, recipe export, docs ([697fa6f](https://github.com/AllenCell/biofile-segmentation/commit/697fa6f7be6bec243003be1bae0a49d6559e9d44))
* **preprocessing:** label-free model fine-tuning CLI (bfs train_labelfree) ([abd61d7](https://github.com/AllenCell/biofile-segmentation/commit/abd61d74aba75eb5e1b191341271e96e2592e4b0))
* **preprocessing:** label-free model fine-tuning CLI (bfs train_labelfree) ([cc1af9f](https://github.com/AllenCell/biofile-segmentation/commit/cc1af9f218c6d1725f39310056deb3887b258065))
* **preprocessing:** label-free training project autodiscovery + scratch init ([43d3b89](https://github.com/AllenCell/biofile-segmentation/commit/43d3b899f8dfb379396ba3d0a5925e2f6f2424da))
* **segmentation:** bfs train — fine-tune Cellpose from BFS 3D masks ([#470](https://github.com/AllenCell/biofile-segmentation/issues/470)) ([737f3a7](https://github.com/AllenCell/biofile-segmentation/commit/737f3a72cfa3de8b6f0d36b30e5ff180481705fc))
* **training:** architecture-agnostic training forward (DynUNet + ViT/MAE) ([87322af](https://github.com/AllenCell/biofile-segmentation/commit/87322af330fe1f397e777d0c7a27f9e9e1d7f893))
* **training:** boundary-weighted L1 loss from FL instance masks (l1_boundary) ([52260ee](https://github.com/AllenCell/biofile-segmentation/commit/52260ee418ab58b5cf0affd77ae3a9811e1d2fde))
* **training:** calibrated l1_msssim + new l1_grad edge-aware losses ([8db3821](https://github.com/AllenCell/biofile-segmentation/commit/8db382103f16e91b8a617977a3155a4a502cfbf2))
* **training:** channel filtering + bfs train hardening (CLI, staging, GPU/cuBLAS fixes) ([#473](https://github.com/AllenCell/biofile-segmentation/issues/473)) ([4dd0c81](https://github.com/AllenCell/biofile-segmentation/commit/4dd0c815db32f8f405fd993b5c6197c452978e60))
* **training:** GPU-resident tiled label-free fine-tuning ([e0307e1](https://github.com/AllenCell/biofile-segmentation/commit/e0307e1b3441972ea55e89a69a360b8af15d6b13))
* **training:** intra-epoch step heartbeat logging for label-free fine-tune ([44d106c](https://github.com/AllenCell/biofile-segmentation/commit/44d106cc0b1ad5f24f03255fbfe5e1111087eb72))
* **training:** mitotic oversampling, run report, snapshots, optional early-stop ([777c141](https://github.com/AllenCell/biofile-segmentation/commit/777c14149d367555a8cdcb26949a95cda08725cb))
* **training:** multi-GPU (DataParallel) label-free fine-tuning ([2326612](https://github.com/AllenCell/biofile-segmentation/commit/2326612a461cf21d3a07282f3e663409306c2093))
* **training:** optional gradient clipping (--grad-clip-norm) for loss stability ([49bc6ee](https://github.com/AllenCell/biofile-segmentation/commit/49bc6ee05880943fc9ea42860f7ef98d8153fe2f))
* **training:** save Cellpose instance masks in label-free seg-eval ([cf9fc18](https://github.com/AllenCell/biofile-segmentation/commit/cf9fc18664124f4d7c934860bc401ad7f09a2b8b))
* **training:** segmentation-based label-free eval (accuracy vs IoU/CNR/z) ([3b0cdbb](https://github.com/AllenCell/biofile-segmentation/commit/3b0cdbb5360f0bba5a7cc7263206329e7a011a0c))
* **training:** SSIM-weight warmup (--msssim-warmup-epochs) for l1_msssim ([6783d2e](https://github.com/AllenCell/biofile-segmentation/commit/6783d2e089c28654dd2d46f099c4dbca98a60993))
* **ui:** data-viewer polish + LLM-grade lineage/tracking QC diagnostics export ([#471](https://github.com/AllenCell/biofile-segmentation/issues/471)) ([2690f7f](https://github.com/AllenCell/biofile-segmentation/commit/2690f7f778604536410c955c00949badd6f2fea5))
* **ui:** per-object contact-sheet export for annotations and predictions ([#465](https://github.com/AllenCell/biofile-segmentation/issues/465)) ([5deb897](https://github.com/AllenCell/biofile-segmentation/commit/5deb897116e7a3b2d15986c17fccd1be5a542d91))


### Fixed

* **cli:** address CodeRabbit findings on label-free train CLI ([fc6f800](https://github.com/AllenCell/biofile-segmentation/commit/fc6f80003b9f89d46c6adbbaeb43ed290b83e5d3))
* **features:** restore vectorized 3D GPU euler_number in size/shape path ([#446](https://github.com/AllenCell/biofile-segmentation/issues/446)) ([dbd93ee](https://github.com/AllenCell/biofile-segmentation/commit/dbd93ee1a71c86e66a2017f5fc90ea7ae6cb30ca))
* **install:** pin CP3 conda env to Python 3.12 to avoid numpy source build ([#443](https://github.com/AllenCell/biofile-segmentation/issues/443)) ([74ea93a](https://github.com/AllenCell/biofile-segmentation/commit/74ea93a9411e3e9edaa4a206332a07f5eb4c07a4))
* **io:** top up short ND2 chunk reads when chunkmap size under-reports ([#478](https://github.com/AllenCell/biofile-segmentation/issues/478)) ([f991af7](https://github.com/AllenCell/biofile-segmentation/commit/f991af72e75d88eb60920dfc0d9d04b4024eaf49))
* **preprocessing:** accept an env directory for cp3_python (conda or venv) ([#453](https://github.com/AllenCell/biofile-segmentation/issues/453)) ([5f1d7dc](https://github.com/AllenCell/biofile-segmentation/commit/5f1d7dc8ff11fd5b0c7756b1ae422a5aa8baf3e6))
* **preprocessing:** address CodeRabbit findings on label-free training ([439aa6b](https://github.com/AllenCell/biofile-segmentation/commit/439aa6be7bcdf9467b2746223d9cd6e4c5f0c75e))
* **preprocessing:** address CodeRabbit PR review findings ([9080c21](https://github.com/AllenCell/biofile-segmentation/commit/9080c21289532e0f73a0c0833c2efbbfbb9b0457))
* **preprocessing:** denoise jobs complete on large 3D volumes (stall watchdog + host-RAM working set) ([#448](https://github.com/AllenCell/biofile-segmentation/issues/448)) ([4103a42](https://github.com/AllenCell/biofile-segmentation/commit/4103a42bac2a1bd6599c775d5765051630b0f192))
* **preprocessing:** drop denoise black-offset subtraction; gate zatt skip-if-exists ([#479](https://github.com/AllenCell/biofile-segmentation/issues/479)) ([3e0484b](https://github.com/AllenCell/biofile-segmentation/commit/3e0484b0a31d613d3fe920839c508198c216b84e))
* **preprocessing:** label-free model selector + Generate Float Stats raw path ([#483](https://github.com/AllenCell/biofile-segmentation/issues/483)) ([d6dd693](https://github.com/AllenCell/biofile-segmentation/commit/d6dd693972e861128601701a51fc469fbe2f778e))
* **preprocessing:** pin sharded denoise subprocesses to one GPU via CUDA_VISIBLE_DEVICES ([#460](https://github.com/AllenCell/biofile-segmentation/issues/460)) ([7297337](https://github.com/AllenCell/biofile-segmentation/commit/7297337fb9a938a97c849e8ad355c298cf43f512))
* **preprocessing:** respect cp3_env_type=conda and fix bf16 hook crash on Windows ([#452](https://github.com/AllenCell/biofile-segmentation/issues/452)) ([a52f733](https://github.com/AllenCell/biofile-segmentation/commit/a52f7335755472d13a7ce7e064c398afe8dd6d30))
* **preprocessing:** use VRAM autotuner for denoise slots, not a hard 3D cap ([#450](https://github.com/AllenCell/biofile-segmentation/issues/450)) ([593b1fb](https://github.com/AllenCell/biofile-segmentation/commit/593b1fbfbc71de8caa38f7b56a16444b7ca5b05e))
* **segmentation:** carry Cellpose net config attrs (nout) onto TRTEngineModule ([#459](https://github.com/AllenCell/biofile-segmentation/issues/459)) ([f37c50a](https://github.com/AllenCell/biofile-segmentation/commit/f37c50aa34d36bf32571398afb2c8fe27078e526))
* **segmentation:** drop removed EXPLICIT_BATCH flag for TensorRT 10+ ([#456](https://github.com/AllenCell/biofile-segmentation/issues/456)) ([ff755b3](https://github.com/AllenCell/biofile-segmentation/commit/ff755b3d17b3b2aadaba7b42ac4de5325fec0b83))
* **segmentation:** make Cellpose make_style ONNX-exportable for TensorRT ([#454](https://github.com/AllenCell/biofile-segmentation/issues/454)) ([4d3b378](https://github.com/AllenCell/biofile-segmentation/commit/4d3b378ed5a0921dfbb9fa648a306cfbbcd028bf))
* **segmentation:** make TensorRT precision flags optional (binding lacks FP16/BF16) ([#458](https://github.com/AllenCell/biofile-segmentation/issues/458)) ([a39489e](https://github.com/AllenCell/biofile-segmentation/commit/a39489e66b54b09e711dd60b36486ba9fc6eb79b))
* **segmentation:** nuclei_by_cell harmonize no longer deletes nuclei ([#484](https://github.com/AllenCell/biofile-segmentation/issues/484)) ([249cecf](https://github.com/AllenCell/biofile-segmentation/commit/249cecfe59b65c53b3dc90e70ab4aae9ed44caf2))
* **segmentation:** override make_style submodule forward (not attribute) for export ([#455](https://github.com/AllenCell/biofile-segmentation/issues/455)) ([c19b861](https://github.com/AllenCell/biofile-segmentation/commit/c19b861367bf630867c594f71a5c0f7b05d1f236))
* **segmentation:** tolerate TensorRT bindings without BuilderFlag.BF16 ([#457](https://github.com/AllenCell/biofile-segmentation/issues/457)) ([64a494f](https://github.com/AllenCell/biofile-segmentation/commit/64a494fc24586321bde23152274a521d331942d0))
* **tracking:** surface geff export failures instead of swallowing them ([7e317e9](https://github.com/AllenCell/biofile-segmentation/commit/7e317e9dc8c3d8fbb8a84af1aae59bb0f91022b1))
* **tracking:** surface geff export failures instead of swallowing them ([7f5e727](https://github.com/AllenCell/biofile-segmentation/commit/7f5e72777c6d5a965f7f38a0f9c213f2cf58ed91))
* **training:** clarify label-free recipe (tile vs inference overlap; drop unused patches_per_volume) ([4f8e870](https://github.com/AllenCell/biofile-segmentation/commit/4f8e870ff29ff5afdcf6f0a4478c9608b6e82ec4))
* **training:** harden l1_msssim normalization (detach stats, floor scale) ([3b3b0bc](https://github.com/AllenCell/biofile-segmentation/commit/3b3b0bc5af48730dd731fb879b2b39b82bdedb5f))
* **training:** torch-only GPU bind in labelfree selection (no CuPy) ([bcdb8a9](https://github.com/AllenCell/biofile-segmentation/commit/bcdb8a951f797defe9a503a906076b4f3b808dd7))
* **training:** write model_selection.csv with LF endings (Windows CRLF) ([6ee231d](https://github.com/AllenCell/biofile-segmentation/commit/6ee231d66650055f62f9b30c1b7dbd8077d899a6))
* widget↔param-CSV sync remediation (phases 1-3 + deferred items) ([#447](https://github.com/AllenCell/biofile-segmentation/issues/447)) ([a79c299](https://github.com/AllenCell/biofile-segmentation/commit/a79c29983cbe244490bd00777a729e601c62407f))


### Performance

* **preprocessing:** deepen denoise prefetch so the GPU never idles on imread ([#451](https://github.com/AllenCell/biofile-segmentation/issues/451)) ([115eeb3](https://github.com/AllenCell/biofile-segmentation/commit/115eeb36ac9e8cbdce7d902cbcecdd95a020908a))
* **training:** memory-light object_centroids for oversample-flag building ([dc97057](https://github.com/AllenCell/biofile-segmentation/commit/dc97057621ca064c07c4f4d3fab365cadf215138))


### Changed

* **training:** bound label-free trainer RAM via one-pass patch pool ([2215d25](https://github.com/AllenCell/biofile-segmentation/commit/2215d2524ea8fe0524c6ebcbaf19945f32b2b816))


### Documentation

* add Cursor Cloud environment setup notes (AGENTS.md) ([#449](https://github.com/AllenCell/biofile-segmentation/issues/449)) ([22e2b1d](https://github.com/AllenCell/biofile-segmentation/commit/22e2b1d0b00aebc1b02cb46ae0817699f65922d2))
* labelfree-finetune-vs-cytodl.md (cyto-dl contrast) + the implementation spec. ([777c141](https://github.com/AllenCell/biofile-segmentation/commit/777c14149d367555a8cdcb26949a95cda08725cb))
* **training:** commit rebuilt board/cell/tune HTML to match build (--check green) ([f3d823b](https://github.com/AllenCell/biofile-segmentation/commit/f3d823ba5c7a3e99e00c96906577fa901f02cb93))
* **training:** exhaustive label-free cell fine-tune recipe + lessons (match nuclei) ([f7aac55](https://github.com/AllenCell/biofile-segmentation/commit/f7aac557179adeb5bd6b0f7bebb5d8ffa3d68870))
* **training:** exhaustive label-free nuclei fine-tune recipe + lessons learned ([11fbe35](https://github.com/AllenCell/biofile-segmentation/commit/11fbe3523a6136820ca2237e1322522ccdb1d8c3))
* **training:** record measured edge-loss results in nuclei recipe ([8ee8917](https://github.com/AllenCell/biofile-segmentation/commit/8ee8917120e3f9f91317273cdc27d4c39c57e3ab))
* **tune:** add grid-search training recipe + surface pipeline-tuning in nav ([#488](https://github.com/AllenCell/biofile-segmentation/issues/488)) ([668df7e](https://github.com/AllenCell/biofile-segmentation/commit/668df7e567e0bb879edf4dc16d72ff15f6ea4e58))
* **workflows:** regenerate HTML [skip ci] ([c10dfce](https://github.com/AllenCell/biofile-segmentation/commit/c10dfcea5449044386211dab5b863c007823fbb1))
* **workflows:** regenerate HTML [skip ci] ([dfe46e6](https://github.com/AllenCell/biofile-segmentation/commit/dfe46e6a8ea75e367f73e799865daefb469cae33))


### Testing

* **preprocessing:** make label-free result path assertion OS-agnostic ([2bd3481](https://github.com/AllenCell/biofile-segmentation/commit/2bd34819ee43cfb9ff099400e2b7474ccd77fc2f))
* **preprocessing:** skip torch-dependent label-free arch tests when torch is absent ([79658e9](https://github.com/AllenCell/biofile-segmentation/commit/79658e9f0b63f284a7f6cb449e27214fa75cbb58))
* **tracking:** importorskip geff in success-path test ([478a181](https://github.com/AllenCell/biofile-segmentation/commit/478a181f95b2b924ad06a47e27d78119d2650ef9))
* **training:** make read_training_csv path assertion platform-agnostic ([ccdb68a](https://github.com/AllenCell/biofile-segmentation/commit/ccdb68a8eae8ebd060402bf474b8fc099642b5c1))
* **training:** quote recipe init path in assertion (Windows _q quoting) ([dc4b9a8](https://github.com/AllenCell/biofile-segmentation/commit/dc4b9a8d45a2a4eb8ad767f57c748b03c87a1ba4))
* **training:** skip unknown-loss test when torch is absent (CI has no torch) ([7a933b9](https://github.com/AllenCell/biofile-segmentation/commit/7a933b98e7e264b8d05edc4a9e03d5d2eeae5743))


### CI/CD

* bump actions/cache from 5 to 6 ([#486](https://github.com/AllenCell/biofile-segmentation/issues/486)) ([da4950e](https://github.com/AllenCell/biofile-segmentation/commit/da4950e25ac9f0fed1ff3858fa9811e30e964b4b))
* bump actions/checkout from 6 to 7 ([#474](https://github.com/AllenCell/biofile-segmentation/issues/474)) ([a9f866d](https://github.com/AllenCell/biofile-segmentation/commit/a9f866d7d7716d117886ff5519965fe13bae0e7a))
* bump actions/checkout from 6 to 7 ([#485](https://github.com/AllenCell/biofile-segmentation/issues/485)) ([6ee2ce2](https://github.com/AllenCell/biofile-segmentation/commit/6ee2ce2aecc07cb8132c224ba5363fbf9ed27041))
* **deps:** auto-sync derived dependency files on Dependabot PRs ([#480](https://github.com/AllenCell/biofile-segmentation/issues/480)) ([3d445f9](https://github.com/AllenCell/biofile-segmentation/commit/3d445f9ceb8cdecf27d482c53328f35a34315d04))
* **docs:** keep workflow HTML synced with release-please version bumps ([#481](https://github.com/AllenCell/biofile-segmentation/issues/481)) ([daa7cd1](https://github.com/AllenCell/biofile-segmentation/commit/daa7cd1840d76e55ebbd9fea1e2e3a6c816428a3))

## [2.22.3](https://github.com/AllenCell/biofile-segmentation/compare/v2.22.2...v2.22.3) (2026-06-11)


### Fixed

* code review remediation (Phases 1-4) - correctness, dead paths, OOM/throughput, IO leaks & UI perf ([#442](https://github.com/AllenCell/biofile-segmentation/issues/442)) ([c4f8b38](https://github.com/AllenCell/biofile-segmentation/commit/c4f8b38d9f380403473c3f9144520a928fb051d3))
* correct z-attenuation gain calculation and photobleach baseline anchoring ([#441](https://github.com/AllenCell/biofile-segmentation/issues/441)) ([908e5d5](https://github.com/AllenCell/biofile-segmentation/commit/908e5d564030a6f14af720bdc475e95ee20960b1))


### CI/CD

* **sync:** keep vX.Y.Z as Latest on AllenCell + auto-mirror release assets ([41f9640](https://github.com/AllenCell/biofile-segmentation/commit/41f96401aefc97bfbb8958837b0e1ac81354f94c))

## [2.22.2](https://github.com/AllenCell/biofile-segmentation/compare/v2.22.1...v2.22.2) (2026-06-09)


### Fixed

* pin CP3 env to Python 3.12 for cellpose numpy compatibility ([#435](https://github.com/AllenCell/biofile-segmentation/issues/435)) ([e50fd8f](https://github.com/AllenCell/biofile-segmentation/commit/e50fd8fca98b4a7ad5d5c84518c12e6e9fbe7721))

## [2.22.1](https://github.com/AllenCell/biofile-segmentation/compare/v2.22.0...v2.22.1) (2026-06-09)


### Documentation

* **beaker:** add full-image tester quick-start (public EMT example) + normalize image tags ([c61b25e](https://github.com/AllenCell/biofile-segmentation/commit/c61b25e106bf3d56fc5e8e1e51c96b20894b28ac))


### CI/CD

* **docs:** remove dead PDF step referencing nonexistent build_docs.py ([deec55e](https://github.com/AllenCell/biofile-segmentation/commit/deec55ec60208ae09ce5e792aa87ff15963e44d5))

## [2.22.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.21.0...v2.22.0) (2026-06-09)


### Added

* **segmentation:** fail-fast static config validation before per-timepoint loop (AllenCell [#241](https://github.com/AllenCell/biofile-segmentation/issues/241)) ([#431](https://github.com/AllenCell/biofile-segmentation/issues/431)) ([c166448](https://github.com/AllenCell/biofile-segmentation/commit/c16644896c5ec598f1b99f91b4805a7644777cd6))


### Fixed

* **installer:** add nvidia cu13 runtime wheels to GPU extras + CuPy self-check (AllenCell [#236](https://github.com/AllenCell/biofile-segmentation/issues/236)) ([#428](https://github.com/AllenCell/biofile-segmentation/issues/428)) ([e03dac5](https://github.com/AllenCell/biofile-segmentation/commit/e03dac554d1cc425c4d09ad79f624f856d20219c))
* **preprocessing:** accept single OME-TIFF/TIFF in standalone preprocess ([#8](https://github.com/AllenCell/biofile-segmentation/issues/8)) ([#423](https://github.com/AllenCell/biofile-segmentation/issues/423)) ([7bd8043](https://github.com/AllenCell/biofile-segmentation/commit/7bd8043b3a1d89566fdd614ba5184dd38714d47e))
* **preprocessing:** fail loudly on empty label-free model pool (AllenCell [#237](https://github.com/AllenCell/biofile-segmentation/issues/237)) ([#424](https://github.com/AllenCell/biofile-segmentation/issues/424)) ([36f9e0d](https://github.com/AllenCell/biofile-segmentation/commit/36f9e0ddb3c751dc12fdd9f46da7caf92587bb3b))
* **preprocessing:** wire label_free_model_dir into UI request + honest batch success (AllenCell [#234](https://github.com/AllenCell/biofile-segmentation/issues/234)) ([#426](https://github.com/AllenCell/biofile-segmentation/issues/426)) ([df0335a](https://github.com/AllenCell/biofile-segmentation/commit/df0335a3e7fd9c005e4ae9aa80306aa348e2be7d))
* **segmentation:** CPU fallback on CuPy runtime errors in upsample/overlap (AllenCell [#235](https://github.com/AllenCell/biofile-segmentation/issues/235)) ([#427](https://github.com/AllenCell/biofile-segmentation/issues/427)) ([805f622](https://github.com/AllenCell/biofile-segmentation/commit/805f622bc4d520c0385198566b17e754a7941f86))
* **segmentation:** empty seg model falls back to built-in cpsam (AllenCell [#238](https://github.com/AllenCell/biofile-segmentation/issues/238)) ([#429](https://github.com/AllenCell/biofile-segmentation/issues/429)) ([c9b8f4b](https://github.com/AllenCell/biofile-segmentation/commit/c9b8f4b623d7ae5e3cb5632a5f563d0ad2eec1c6))
* **segmentation:** parse channel index from channel arg ([#430](https://github.com/AllenCell/biofile-segmentation/issues/430)) ([6c5fbca](https://github.com/AllenCell/biofile-segmentation/commit/6c5fbca65aebd6333dd1009f8b1f9efe7d616668))
* **segmentation:** robustly normalize Label-Free source matching ([#245](https://github.com/AllenCell/biofile-segmentation/issues/245)) ([#425](https://github.com/AllenCell/biofile-segmentation/issues/425)) ([482f5f7](https://github.com/AllenCell/biofile-segmentation/commit/482f5f759ca1dd4a3cbc563211a2ad96e7fd69ca))
* **ui:** stop control for preprocessing + launcher process-tree teardown (AllenCell [#242](https://github.com/AllenCell/biofile-segmentation/issues/242)) ([#432](https://github.com/AllenCell/biofile-segmentation/issues/432)) ([bfe1cef](https://github.com/AllenCell/biofile-segmentation/commit/bfe1cefddc6ebd6dd9e64b9dfd9b0179a6dfafdd))


### Documentation

* AllenCell issue audit + per-issue validation reports; add CodeRabbit-CLI pre-push policy ([2cfbe86](https://github.com/AllenCell/biofile-segmentation/commit/2cfbe8685cbcf00f89f2d24c61f7c1771669b40c))
* CLAUDE.md — close (never merge) stray Dependabot/release-please PRs on the AllenCell mirror ([f565bb6](https://github.com/AllenCell/biofile-segmentation/commit/f565bb6c3cfc901e975fcb7a50f7730bb21f1af3))

## [2.21.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.20.0...v2.21.0) (2026-06-08)


### Added

* add NGFF label image support for mask datasets ([#405](https://github.com/AllenCell/biofile-segmentation/issues/405)) ([0ac9be3](https://github.com/AllenCell/biofile-segmentation/commit/0ac9be3fcb2a097b9f669f5b0a62ea15d9786041))
* **api:** list output-type subfolders in OME-Zarr convert picker ([#418](https://github.com/AllenCell/biofile-segmentation/issues/418)) ([06386e8](https://github.com/AllenCell/biofile-segmentation/commit/06386e85d4178e79d58a0a3c403464f0d02913c6))
* **segmentation:** MegaSeg structure segmentation with per-compartment features ([#414](https://github.com/AllenCell/biofile-segmentation/issues/414)) ([d39a988](https://github.com/AllenCell/biofile-segmentation/commit/d39a988bdb65ec1ddc63e5ad2e1e096a26e55d12))
* **skill:** /tune-pipeline conversational setup/tune/batch/analyze ([#408](https://github.com/AllenCell/biofile-segmentation/issues/408)) ([ebea85f](https://github.com/AllenCell/biofile-segmentation/commit/ebea85f6b7124cbac3d8ab7cef2070fd35fbaa55))
* **skill:** add /run-pipeline for running tuned configs on new data + README/docs ([#411](https://github.com/AllenCell/biofile-segmentation/issues/411)) ([3133a9d](https://github.com/AllenCell/biofile-segmentation/commit/3133a9de96821790205d9d7639dbc90953c6541e))
* **tune:** bfs tune analyze — flag missing-required / mismatched params ([#407](https://github.com/AllenCell/biofile-segmentation/issues/407)) ([9665761](https://github.com/AllenCell/biofile-segmentation/commit/9665761e3a5bd3ab812761b437a5f1b940091ad2))
* **tune:** bfs tune grid — grid-search any param across a stage (PR1 of tuning plan) ([#406](https://github.com/AllenCell/biofile-segmentation/issues/406)) ([84ee3da](https://github.com/AllenCell/biofile-segmentation/commit/84ee3da1ff4e461c568ada8c1fde6017f470b8c9))


### Fixed

* **cli:** match OME-Zarr scene-dir stem in batch segment/features ([#404](https://github.com/AllenCell/biofile-segmentation/issues/404)) ([6a1f614](https://github.com/AllenCell/biofile-segmentation/commit/6a1f61404d12d08f6700c59b9f77041dbe6357aa))
* **docker:** add packaging to CP3 venv so cellpose denoise imports ([#403](https://github.com/AllenCell/biofile-segmentation/issues/403)) ([8e7d88c](https://github.com/AllenCell/biofile-segmentation/commit/8e7d88cc5677457d57622030d9e522cf25fc62d0))
* **features:** inject channel token into label-free plugin output TIFFs (thickness + fluidization) ([#420](https://github.com/AllenCell/biofile-segmentation/issues/420)) ([999ce5c](https://github.com/AllenCell/biofile-segmentation/commit/999ce5cdabf77ba7da0d5c60347db54afe627102))
* **installer:** bundle mahotas wheels + point wheel downloads at public AllenCell host ([#401](https://github.com/AllenCell/biofile-segmentation/issues/401)) ([b5dd0c2](https://github.com/AllenCell/biofile-segmentation/commit/b5dd0c2dc59de3db36f43c8b126d315b896ac1e8))
* **tune:** analyze handles tuple --stages and or-fallback required params ([#412](https://github.com/AllenCell/biofile-segmentation/issues/412)) ([dbae435](https://github.com/AllenCell/biofile-segmentation/commit/dbae4354517d4251e52bc22705c579441e6bee55))
* **ui:** address CodeRabbit findings from [#415](https://github.com/AllenCell/biofile-segmentation/issues/415)/[#416](https://github.com/AllenCell/biofile-segmentation/issues/416) ([#417](https://github.com/AllenCell/biofile-segmentation/issues/417)) ([6f284ea](https://github.com/AllenCell/biofile-segmentation/commit/6f284ea2b6f06f54f7260baa4cf38eb0a95bc940))
* **ui:** lazy-load plugin overlays + per-kind sources in Visualize tab ([#415](https://github.com/AllenCell/biofile-segmentation/issues/415)) ([2121af3](https://github.com/AllenCell/biofile-segmentation/commit/2121af3fec5fd588963a83e708840f41966d3fbd))
* **ui:** postprocess folder picker — one entry per folder, Clear all sticks ([#416](https://github.com/AllenCell/biofile-segmentation/issues/416)) ([9337297](https://github.com/AllenCell/biofile-segmentation/commit/933729717931b0b9898443a963250f30c000aa5a))
* **ui:** stop napari thumbnail crash on 4D Dask layers in 3D view ([#419](https://github.com/AllenCell/biofile-segmentation/issues/419)) ([f00f102](https://github.com/AllenCell/biofile-segmentation/commit/f00f1021d14abcb5406c453b984e6f44ca413f4b))


### Changed

* auto-discover tracking JSON, masks, predictions, and GPU devices ([#422](https://github.com/AllenCell/biofile-segmentation/issues/422)) ([ad178cd](https://github.com/AllenCell/biofile-segmentation/commit/ad178cdf9cdc6a42cedf7218714a3f32de7910b0))


### Documentation

* CLAUDE.md — napari lazy-loading + postprocess folder-picker gotchas ([#421](https://github.com/AllenCell/biofile-segmentation/issues/421)) ([6cc3369](https://github.com/AllenCell/biofile-segmentation/commit/6cc33699d53c3037120d00b3f7575306457a9dd5))
* CLAUDE.md — run CodeRabbit CLI as first-pass review before GitHub (rate limits) ([#410](https://github.com/AllenCell/biofile-segmentation/issues/410)) ([c2d635c](https://github.com/AllenCell/biofile-segmentation/commit/c2d635c4fcf117a7e8d5fbeccb5ba259b5f92c65))
* **tune:** analyze/guided-workflow/GUI sections + EMT-S3 worked example (PR4) ([#409](https://github.com/AllenCell/biofile-segmentation/issues/409)) ([45a64e3](https://github.com/AllenCell/biofile-segmentation/commit/45a64e370b66dc9f7ad3717801e4cbc3d0cc7e12))


### CI/CD

* bump codecov/codecov-action from 6 to 7 ([#413](https://github.com/AllenCell/biofile-segmentation/issues/413)) ([b27a7d0](https://github.com/AllenCell/biofile-segmentation/commit/b27a7d0a8c50cc3bb60144cc5831d7f5afa3e218))

## [2.20.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.19.0...v2.20.0) (2026-06-05)


### Added

* Add TensorRT acceleration for Cellpose 3 denoise net ([#399](https://github.com/AllenCell/biofile-segmentation/issues/399)) ([07e60f2](https://github.com/AllenCell/biofile-segmentation/commit/07e60f2e556049917eecfdbeb19e3c01cc282000))
* add animations and data-driven report interpretation for spheroid fluidization ([#382](https://github.com/AllenCell/biofile-segmentation/issues/382)) ([08b476f](https://github.com/AllenCell/biofile-segmentation/commit/08b476fa2446b16467fdb62054a01cee71e46475))
* **beaker:** add --beaker-image for Beaker-hosted images (no registry pull) ([#393](https://github.com/AllenCell/biofile-segmentation/issues/393)) ([0e2d10e](https://github.com/AllenCell/biofile-segmentation/commit/0e2d10e9cc9c0e69d73cc7108ef585d4641d6808))
* colour-encoded flow overlays with physical speed magnitude ([#387](https://github.com/AllenCell/biofile-segmentation/issues/387)) ([d308841](https://github.com/AllenCell/biofile-segmentation/commit/d30884172c5a14ba7ad4063efbb2e1637fafb226))
* **deps:** declare fsspec as an explicit dependency ([#385](https://github.com/AllenCell/biofile-segmentation/issues/385)) ([bcf2337](https://github.com/AllenCell/biofile-segmentation/commit/bcf2337596e3c6fc2f856c4757c915a85deb8df6))
* **features:** spheroid fluidization viz — diameter, count diagnostics, tunable/robust streamlines, 3D overlay TIFs ([#383](https://github.com/AllenCell/biofile-segmentation/issues/383)) ([efdc055](https://github.com/AllenCell/biofile-segmentation/commit/efdc0559e03ea3aa89541bd2879e35e1750a8782))


### Fixed

* add console handler and idempotent logging setup for Streamlit ([#384](https://github.com/AllenCell/biofile-segmentation/issues/384)) ([fac37e1](https://github.com/AllenCell/biofile-segmentation/commit/fac37e1d74be65c96402980d165eee9a560c4989))
* auto-tune extraction concurrency to prevent OOM in batch mode ([#389](https://github.com/AllenCell/biofile-segmentation/issues/389)) ([24be839](https://github.com/AllenCell/biofile-segmentation/commit/24be839c92046b4ef0e50bfedeb1921ad3760536))
* **beaker:** coerce stages tuple, safe_dump YAML, add S3 secret-env support ([#390](https://github.com/AllenCell/biofile-segmentation/issues/390)) ([70a4a59](https://github.com/AllenCell/biofile-segmentation/commit/70a4a595b6fa1bd716c5a4ace0c6a45c20725f35))
* **cli:** preserve cloud URLs in batch preprocess input (don't Path-mangle) ([#397](https://github.com/AllenCell/biofile-segmentation/issues/397)) ([cfc8005](https://github.com/AllenCell/biofile-segmentation/commit/cfc8005d87668f8567698ed01471be5eec29d36d))
* continue batch processing when individual files fail ([#398](https://github.com/AllenCell/biofile-segmentation/issues/398)) ([824fcb4](https://github.com/AllenCell/biofile-segmentation/commit/824fcb417f1783613aaa9037a658382c651a9970))
* **docker:** keep testing/ submodules (fix import xarray) + install torch from cu132 index ([#391](https://github.com/AllenCell/biofile-segmentation/issues/391)) ([ec1c30c](https://github.com/AllenCell/biofile-segmentation/commit/ec1c30ce23bc5cd6d825c3d7feec69c621d10b83))
* **features:** stop CP-phase GPU OOM by sharing CuPy's default memory pool ([#379](https://github.com/AllenCell/biofile-segmentation/issues/379)) ([7273282](https://github.com/AllenCell/biofile-segmentation/commit/727328284218961a6ca3f232d390d0c77db86016))
* **preprocessing:** reconcile denoise scenes against on-disk folders + surface dropped scenes ([#377](https://github.com/AllenCell/biofile-segmentation/issues/377)) ([77f0d94](https://github.com/AllenCell/biofile-segmentation/commit/77f0d94715a345f41ee394200e0ed25a31695e7f))
* **segment:** finish cellpose→segmentation_models rename + add models image build script ([#386](https://github.com/AllenCell/biofile-segmentation/issues/386)) ([d6a6117](https://github.com/AllenCell/biofile-segmentation/commit/d6a61171b919d33c54ce2970ee5c7adb33b2356d))
* **sync:** mirror prebuilt wheel releases to AllenCell ([#388](https://github.com/AllenCell/biofile-segmentation/issues/388)) ([7d73c82](https://github.com/AllenCell/biofile-segmentation/commit/7d73c82583cf300607423a1363ad7de0e906bb14))
* **sync:** mirror release binary assets to AllenCell ([#378](https://github.com/AllenCell/biofile-segmentation/issues/378)) ([8a06dd1](https://github.com/AllenCell/biofile-segmentation/commit/8a06dd1620f543db6afe26d1736a12b02b33a19f))
* **ui:** match OME-Zarr scene folders in selection filtering ([#400](https://github.com/AllenCell/biofile-segmentation/issues/400)) ([ccc50f1](https://github.com/AllenCell/biofile-segmentation/commit/ccc50f114b95d63ceddb5c51ae7f7a6f24e694d4))


### Documentation

* add CuPy memory-pool GPU-OOM gotcha to CLAUDE.md ([#381](https://github.com/AllenCell/biofile-segmentation/issues/381)) ([925e9ec](https://github.com/AllenCell/biofile-segmentation/commit/925e9ecb82740689fde5af17fef2a95da68c0f3e))
* **beaker:** document private-image pull secret + Beaker-upload paths ([#395](https://github.com/AllenCell/biofile-segmentation/issues/395)) ([79c7af5](https://github.com/AllenCell/biofile-segmentation/commit/79c7af599071e639ffa9ecc8945274ab2ffd34b2))
* **beaker:** expand Option A into end-to-end Beaker image-upload walkthrough ([#396](https://github.com/AllenCell/biofile-segmentation/issues/396)) ([dc6b6f3](https://github.com/AllenCell/biofile-segmentation/commit/dc6b6f3aa4d41b8b8d62bd7122216e41d6a15439))
* **sync:** route release-please PRs through batch sync so AllenCell gets release assets ([#392](https://github.com/AllenCell/biofile-segmentation/issues/392)) ([0c441ab](https://github.com/AllenCell/biofile-segmentation/commit/0c441ab54d080e9fff03cf7312694b508b55dd8d))
* update CLAUDE.md — Docker testing-dir + torch cu132 build gotchas ([#394](https://github.com/AllenCell/biofile-segmentation/issues/394)) ([f6e0be2](https://github.com/AllenCell/biofile-segmentation/commit/f6e0be22ec553f0760a6a68fb4dbb4626ba5702f))

## [2.19.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.18.0...v2.19.0) (2026-06-02)


### Added

* add TensorRT stack support for Python 3.14/3.14t ([#335](https://github.com/AllenCell/biofile-segmentation/issues/335)) ([26e92ee](https://github.com/AllenCell/biofile-segmentation/commit/26e92eec88f2f59f98f948307a4dd8ae9201b255))
* **ci:** add Linux cp314t opencv-python-headless wheel build ([#346](https://github.com/AllenCell/biofile-segmentation/issues/346)) ([174068c](https://github.com/AllenCell/biofile-segmentation/commit/174068c429596c3d9714da8569f6a2e29bd0bef4))
* **installer:** always install the headless bundle (analytics/features/logging) ([#345](https://github.com/AllenCell/biofile-segmentation/issues/345)) ([ca6358c](https://github.com/AllenCell/biofile-segmentation/commit/ca6358cc871e6a0d95e3483a1507ea52dd020e41))
* **installer:** pin 7 of 8 cp314t freethreaded wheels (re-build digests) ([#362](https://github.com/AllenCell/biofile-segmentation/issues/362)) ([20e0352](https://github.com/AllenCell/biofile-segmentation/commit/20e035201ac9bf111940610ee746d853200d4a12))
* **installer:** pin published cp314t wheel SHAs + per-package linux tag ([#359](https://github.com/AllenCell/biofile-segmentation/issues/359)) ([ffdd819](https://github.com/AllenCell/biofile-segmentation/commit/ffdd8194d7c12e6773c08c3cab66a356f407d8ca))
* **installer:** pin tensorrt cp314t wheel SHA256s ([#357](https://github.com/AllenCell/biofile-segmentation/issues/357)) ([b5743e6](https://github.com/AllenCell/biofile-segmentation/commit/b5743e6a03c6875a4c4908395193201fa97276e2))
* **installer:** pin torch-tensorrt 3.14 wheel SHA256s + match published filenames ([#356](https://github.com/AllenCell/biofile-segmentation/issues/356)) ([dd74568](https://github.com/AllenCell/biofile-segmentation/commit/dd7456833fe274df2f4531bbc143beebb484257b))
* **installer:** prebuilt cp314t wheels for zstandard/duckdb/numcodecs/centrosome ([#358](https://github.com/AllenCell/biofile-segmentation/issues/358)) ([7c6d534](https://github.com/AllenCell/biofile-segmentation/commit/7c6d53454c004feabb195f7820baa2586c58ea5c))
* pre-install mahotas wheel on Windows Python 3.13/3.14 ([#333](https://github.com/AllenCell/biofile-segmentation/issues/333)) ([82d72b8](https://github.com/AllenCell/biofile-segmentation/commit/82d72b8011452c7e4b9dbfa96771b7fcf02988ac))
* **ui:** tracking-profile dropdown surfaces lattice/spinning_disk presets ([#373](https://github.com/AllenCell/biofile-segmentation/issues/373)) ([d898576](https://github.com/AllenCell/biofile-segmentation/commit/d89857627f90bed9086b0c275045266f324c6e54))


### Fixed

* **ci:** align torch-tensorrt build to cu132 (drop bogus release/ channel) ([#343](https://github.com/AllenCell/biofile-segmentation/issues/343)) ([a366d33](https://github.com/AllenCell/biofile-segmentation/commit/a366d3320a9ca44afc2383d79444444ede95caef))
* **ci:** duckdb win cp314t — copy python314.lib into the venv's real lib dirs ([#363](https://github.com/AllenCell/biofile-segmentation/issues/363)) ([09cad78](https://github.com/AllenCell/biofile-segmentation/commit/09cad78cb08ccfc1736d8fc419ddf69ea23e6021))
* **ci:** duckdb win cp314t — inject /LIBPATH via LINK env (MSBuild ignores LIB) ([#365](https://github.com/AllenCell/biofile-segmentation/issues/365)) ([9ef6ba1](https://github.com/AllenCell/biofile-segmentation/commit/9ef6ba113df3d1fbee8ac62ba1de38af744bff79))
* **ci:** duckdb windows cp314t import segfault — compile with Py_GIL_DISABLED ([#376](https://github.com/AllenCell/biofile-segmentation/issues/376)) ([d386207](https://github.com/AllenCell/biofile-segmentation/commit/d3862079c1c87f3bc035db6613d4d308e2412b98))
* **ci:** freethreaded windows — copy python314t.lib -&gt; python314.lib (LNK1104) ([#360](https://github.com/AllenCell/biofile-segmentation/issues/360)) ([5deaf29](https://github.com/AllenCell/biofile-segmentation/commit/5deaf29b3e2b92d786400eea0590b6d38f80167c))
* **ci:** freethreaded windows — pass python314t.lib to CMake via CMAKE_ARGS ([#361](https://github.com/AllenCell/biofile-segmentation/issues/361)) ([4ee7400](https://github.com/AllenCell/biofile-segmentation/commit/4ee7400f36dd87c2a905c941f720d69ca5973b9a))
* **ci:** make the TensorRT wheel-build workflows actually build ([#336](https://github.com/AllenCell/biofile-segmentation/issues/336)) ([98170cb](https://github.com/AllenCell/biofile-segmentation/commit/98170cb7539ce21e97eaee61739bfcce36fde1f8))
* **ci:** publish wheels even if one OS leg fails (if: always) ([#342](https://github.com/AllenCell/biofile-segmentation/issues/342)) ([3c46cf2](https://github.com/AllenCell/biofile-segmentation/commit/3c46cf27fdfd053b660fc232ad48dd01d877a0d8))
* **ci:** tensorrt Linux pyconfig.h staging (self-include recursion) ([#341](https://github.com/AllenCell/biofile-segmentation/issues/341)) ([15c6fa6](https://github.com/AllenCell/biofile-segmentation/commit/15c6fa636b1df2521995e1935bf5cccfeeaa8160))
* **ci:** TensorRT wheel-build first-run blockers (disk + Windows CUDA) ([#337](https://github.com/AllenCell/biofile-segmentation/issues/337)) ([429e0b2](https://github.com/AllenCell/biofile-segmentation/commit/429e0b24cb04bf4ec50f2af23bcb9adb2ad4679f))
* **ci:** tensorrt Windows packaging — find tensorrt.dll + use make_wheel.ps1 ([#339](https://github.com/AllenCell/biofile-segmentation/issues/339)) ([2161af3](https://github.com/AllenCell/biofile-segmentation/commit/2161af36fd1368d4f2ff9c1af2e0072eba3ad183))
* **ci:** torch-tensorrt Linux — drop dangling $TMPDIR from diagnostic echo ([#353](https://github.com/AllenCell/biofile-segmentation/issues/353)) ([ad2079a](https://github.com/AllenCell/biofile-segmentation/commit/ad2079a7ce4360eae72d9c6ced1c5d60b06a8ca9))
* **ci:** torch-tensorrt Linux — free host disk, drop bogus /mnt assumption ([#352](https://github.com/AllenCell/biofile-segmentation/issues/352)) ([c30ccf9](https://github.com/AllenCell/biofile-segmentation/commit/c30ccf91de8a96c4f21ea00eccb5541a2341a984))
* **ci:** torch-tensorrt Linux — install python3 for rules_pkg build_tar ([#355](https://github.com/AllenCell/biofile-segmentation/issues/355)) ([79a1025](https://github.com/AllenCell/biofile-segmentation/commit/79a1025093f65b336f226110c9b80d24c638d2cf))
* **ci:** torch-tensorrt Linux — keep uv cache off the root disk ([#349](https://github.com/AllenCell/biofile-segmentation/issues/349)) ([6b56812](https://github.com/AllenCell/biofile-segmentation/commit/6b56812c45317f9eff9fd74b8e484f458c050287))
* **ci:** torch-tensorrt Linux — move uv TMPDIR to /mnt + add disk diagnostics ([#351](https://github.com/AllenCell/biofile-segmentation/issues/351)) ([b571c98](https://github.com/AllenCell/biofile-segmentation/commit/b571c989ca45ed67e9d7a7379196fadcfb8920a9))
* **ci:** torch-tensorrt Linux — put Bazel/uv/venv on /mnt (disk space) ([#348](https://github.com/AllenCell/biofile-segmentation/issues/348)) ([e7f474a](https://github.com/AllenCell/biofile-segmentation/commit/e7f474af8ee825d3380ec4cd1dc982a086d5cb70))
* **ci:** torch-tensorrt Linux — re-export UV_CACHE_DIR after setup-uv ([#350](https://github.com/AllenCell/biofile-segmentation/issues/350)) ([10d2575](https://github.com/AllenCell/biofile-segmentation/commit/10d25752b818bfe54981396f28942e68ac27974f))
* **ci:** torch-tensorrt Linux — rewrite hardcoded CUDA path in MODULE.bazel ([#354](https://github.com/AllenCell/biofile-segmentation/issues/354)) ([a20e4a1](https://github.com/AllenCell/biofile-segmentation/commit/a20e4a1e3dce1ecfe846d324da6137f6d9d1ce5f))
* **ci:** torch-tensorrt Linux build in smaller CUDA image (fix disk exhaustion) ([#344](https://github.com/AllenCell/biofile-segmentation/issues/344)) ([3f84580](https://github.com/AllenCell/biofile-segmentation/commit/3f84580d84d1fd4d42ecd73c5c1b8bf4ff565eba))
* **ci:** torch-tensorrt Linux steps use sh-compatible 'set -eux' ([#347](https://github.com/AllenCell/biofile-segmentation/issues/347)) ([e9908ea](https://github.com/AllenCell/biofile-segmentation/commit/e9908ea01568de964eacee41334bd36c127fc066))
* **ci:** torch-tensorrt Windows GA URL 404 (win10 → amd64) ([#338](https://github.com/AllenCell/biofile-segmentation/issues/338)) ([5e65603](https://github.com/AllenCell/biofile-segmentation/commit/5e65603132a06af9297899d67bfcd194a7c72d65))
* **ci:** wheel-build round — tensorrt disk(.a)/win packaging, torchtrt win Bazel platform ([#340](https://github.com/AllenCell/biofile-segmentation/issues/340)) ([8a64fd6](https://github.com/AllenCell/biofile-segmentation/commit/8a64fd6587ea479f52d8d18746f2e4cbdd00a75c))
* **features:** make spheroid fluidization plugin usable on real data ([#368](https://github.com/AllenCell/biofile-segmentation/issues/368)) ([7cb47a3](https://github.com/AllenCell/biofile-segmentation/commit/7cb47a33521c68b55c9752a11fe670177cc8ea91))


### CI/CD

* bump astral-sh/setup-uv from 4 to 7 ([#369](https://github.com/AllenCell/biofile-segmentation/issues/369)) ([a7af378](https://github.com/AllenCell/biofile-segmentation/commit/a7af378cb74173e8d16370ea20f1df93fb1dabc4))
* diagnose duckdb win cp314t import segfault (faulthandler + GIL-on probe) ([#371](https://github.com/AllenCell/biofile-segmentation/issues/371)) ([2a7159d](https://github.com/AllenCell/biofile-segmentation/commit/2a7159d7c30ef5fa26712118b888d968be03f4d0))

## [2.18.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.17.0...v2.18.0) (2026-05-29)


### Added

* **preprocessing:** LLS-aware z-attenuation + decay-only time fit ([#329](https://github.com/AllenCell/biofile-segmentation/issues/329)) ([8a08ab4](https://github.com/AllenCell/biofile-segmentation/commit/8a08ab44a81b06225639b826c565ec89a24f9a40))


### Documentation

* add update-training-recipe command documentation ([#330](https://github.com/AllenCell/biofile-segmentation/issues/330)) ([537973f](https://github.com/AllenCell/biofile-segmentation/commit/537973f2ff85dfd6db20b7de174c084a227140e4))
* flag under-resolution screenshots in update-training-recipe ([#332](https://github.com/AllenCell/biofile-segmentation/issues/332)) ([9bd9044](https://github.com/AllenCell/biofile-segmentation/commit/9bd9044c003095b1d29f8eb60694bd239f7da3f3))
* restore uncompressed PNG screenshots for 3d-spheroid-thickness-pipeline ([e9d13a1](https://github.com/AllenCell/biofile-segmentation/commit/e9d13a1719cb22fa4ae6f3165502fd6a200098fa))
* **workflows:** regenerate HTML [skip ci] ([533cbc8](https://github.com/AllenCell/biofile-segmentation/commit/533cbc87e69aa66c3695f76c5d37cfb17e315647))

## [2.17.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.16.2...v2.17.0) (2026-05-28)


### Added

* parallel merge-fragments with GPU device pinning and Rule C ([#324](https://github.com/AllenCell/biofile-segmentation/issues/324)) ([731b9ab](https://github.com/AllenCell/biofile-segmentation/commit/731b9aba0114eafa317e46784746e1bbf3f56c24))
* sync track selection from Visualize page labels layers ([#327](https://github.com/AllenCell/biofile-segmentation/issues/327)) ([5bf10db](https://github.com/AllenCell/biofile-segmentation/commit/5bf10dbb093cc3fbf0477cee0204ff215012d607))
* **scripts:** add merge-audit timelapse analysis tool ([3c2416e](https://github.com/AllenCell/biofile-segmentation/commit/3c2416efa74dd77ead5be1b9ccc697fa8d4eec56))
* **scripts:** add filter-volume diagnostic to merge-audit analyser ([d8e4e94](https://github.com/AllenCell/biofile-segmentation/commit/d8e4e947c207c810beee1300a1c8009237c80a52))
* **tracking:** add lattice and spinning_disk profiles + tighten lattice defaults ([4630668](https://github.com/AllenCell/biofile-segmentation/commit/46306684fd444a9a06aee51001948c11c3719495))
* **ui:** expose global_window, split_on_outlier_step, outlier_k_sigma widgets ([7ec19e4](https://github.com/AllenCell/biofile-segmentation/commit/7ec19e4886f76a0760d7c965535c2db172f4d72f))


### Fixed

* **installer:** pin Python ABI variant to prevent silent 3.14 → 3.14t substitution ([#323](https://github.com/AllenCell/biofile-segmentation/issues/323)) ([7728cb1](https://github.com/AllenCell/biofile-segmentation/commit/7728cb1cf1ba5f1d613a09670352b38ac4224ba8))
* Redirect uv's Python/cache/temp dirs to avoid AppData group-policy blocks ([#326](https://github.com/AllenCell/biofile-segmentation/issues/326)) ([df0eef4](https://github.com/AllenCell/biofile-segmentation/commit/df0eef4abca10cea7a7445086d685b2a97863c08))
* **config:** sync _default_params.py with processing_parameters.csv ([d50f2cd](https://github.com/AllenCell/biofile-segmentation/commit/d50f2cd7d3b59a9d6332ae34415b9b77c23436af))

## [2.16.2](https://github.com/AllenCell/biofile-segmentation/compare/v2.16.1...v2.16.2) (2026-05-27)


### Fixed

* **deps:** split tach into [dev-graph] extras for installer compatibility ([#321](https://github.com/AllenCell/biofile-segmentation/issues/321)) ([f30d912](https://github.com/AllenCell/biofile-segmentation/commit/f30d91290733a0f16d501be021d1d9098048343f))

## [2.16.1](https://github.com/AllenCell/biofile-segmentation/compare/v2.16.0...v2.16.1) (2026-05-27)


### Fixed

* **ci:** install uv in build-installer + accept tag_name on dispatch ([#320](https://github.com/AllenCell/biofile-segmentation/issues/320)) ([d54fed0](https://github.com/AllenCell/biofile-segmentation/commit/d54fed085b47ed08b005d8b8cb3aa24eac07877e))
* **ci:** make sync-deps workflow functional (install uv + unsafe-best-match) ([#317](https://github.com/AllenCell/biofile-segmentation/issues/317)) ([7bc9bf7](https://github.com/AllenCell/biofile-segmentation/commit/7bc9bf7e4f1874afe68087194c1cd0f4b98c39b6))
* **ui,api:** silence csv_crop_tp widget warning and misleading "Found N images" log ([#319](https://github.com/AllenCell/biofile-segmentation/issues/319)) ([ba711de](https://github.com/AllenCell/biofile-segmentation/commit/ba711de7a75eb03806cc61b084483c98103d0256))

## [2.16.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.15.1...v2.16.0) (2026-05-27)


### Added

* **deps:** auto-generate platform/python lockfiles via uv pip compile ([#314](https://github.com/AllenCell/biofile-segmentation/issues/314)) ([9340f41](https://github.com/AllenCell/biofile-segmentation/commit/9340f41b7209be76c567e64203702623e8ad5794))
* **installer:** use upstream cupy 14.1.0 cp314t wheel on Linux ([#312](https://github.com/AllenCell/biofile-segmentation/issues/312)) ([d8516dd](https://github.com/AllenCell/biofile-segmentation/commit/d8516dd5bb7572c62dad5d3c2e0389263547d2a6))
* **segmentation:** add nuclei-only fragment-merge CLI ([#315](https://github.com/AllenCell/biofile-segmentation/issues/315)) ([c355ec9](https://github.com/AllenCell/biofile-segmentation/commit/c355ec9b00554a71158ef9447ff141a2d6727787))


### Fixed

* **ci:** defensive token wiring for release-please downstream jobs ([#306](https://github.com/AllenCell/biofile-segmentation/issues/306)) ([cf93ef0](https://github.com/AllenCell/biofile-segmentation/commit/cf93ef0dc842fe2edeac0592e4c6489932ff6107))
* **deps:** bump pytorch group to torch 2.12 / torchvision 0.27 ([#310](https://github.com/AllenCell/biofile-segmentation/issues/310)) ([ccffc2a](https://github.com/AllenCell/biofile-segmentation/commit/ccffc2a042eeeb7f347c0e6c334a274853128500))
* handle sparse missing timepoints in denoise parallel processing ([#316](https://github.com/AllenCell/biofile-segmentation/issues/316)) ([1a76f71](https://github.com/AllenCell/biofile-segmentation/commit/1a76f71b06f4dbaec63240c1312fc6899b279a08))


### Performance

* GPU-accelerated per-file stats and histogram computation ([#302](https://github.com/AllenCell/biofile-segmentation/issues/302)) ([8881ae0](https://github.com/AllenCell/biofile-segmentation/commit/8881ae0d5c3263be41f938cb0ce2db527118bb0b))


### CI/CD

* bump mamba-org/setup-micromamba from 2 to 3 ([#309](https://github.com/AllenCell/biofile-segmentation/issues/309)) ([04e176e](https://github.com/AllenCell/biofile-segmentation/commit/04e176e7844769668b8035d1995038fd7309a991))

## [2.15.1](https://github.com/AllenCell/biofile-segmentation/compare/v2.15.0...v2.15.1) (2026-05-24)


### Fixed

* **install:** validate venv Python before pre-install steps ([#307](https://github.com/AllenCell/biofile-segmentation/issues/307)) ([ba87d40](https://github.com/AllenCell/biofile-segmentation/commit/ba87d40023d038652706620c2d6077d80bf1c60e))

## [2.15.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.14.2...v2.15.0) (2026-05-23)


### Added

* **installer:** Python 3.14t install path via fork wheel pre-installs ([#304](https://github.com/AllenCell/biofile-segmentation/issues/304)) ([fae354d](https://github.com/AllenCell/biofile-segmentation/commit/fae354d2e69fe45add9ce9033be6afa91e8e5fec))


### Fixed

* **preprocessing:** denoise throughput regression + diagnostic telemetry ([#303](https://github.com/AllenCell/biofile-segmentation/issues/303)) ([dc70e98](https://github.com/AllenCell/biofile-segmentation/commit/dc70e9892ec87a25fc0843f80e5d6bc461e59c10))

## [2.14.2](https://github.com/AllenCell/biofile-segmentation/compare/v2.14.1...v2.14.2) (2026-05-22)


### Fixed

* route BFS2 file I/O through win_safe_path for Windows long-path support ([#300](https://github.com/AllenCell/biofile-segmentation/issues/300)) ([4895a68](https://github.com/AllenCell/biofile-segmentation/commit/4895a680e5255c7ffa7ac2117d03b60313e8cf0c))

## [2.14.1](https://github.com/AllenCell/biofile-segmentation/compare/v2.14.0...v2.14.1) (2026-05-20)


### Fixed

* **ci:** serialize gh-pages pushes between docs.yml and build-versioned-docs ([#294](https://github.com/AllenCell/biofile-segmentation/issues/294)) ([0e3a221](https://github.com/AllenCell/biofile-segmentation/commit/0e3a2215c90c05b33f93390caa739d85513487a1))
* **features:** validate pre-set CUPY_CACHE_DIR before honoring it ([#298](https://github.com/AllenCell/biofile-segmentation/issues/298)) ([3efc20e](https://github.com/AllenCell/biofile-segmentation/commit/3efc20ebfcc521dee10f4ab162d1d68335663136))
* improve path entry field UX with better layout and scrolling ([#296](https://github.com/AllenCell/biofile-segmentation/issues/296)) ([4ddd23d](https://github.com/AllenCell/biofile-segmentation/commit/4ddd23df66305c606337c6cb6274c35490ac3238))


### Changed

* extract Windows long-path helper to path_utils module ([#299](https://github.com/AllenCell/biofile-segmentation/issues/299)) ([45c2d46](https://github.com/AllenCell/biofile-segmentation/commit/45c2d467aa66b2fc0ead58862b816366ddc57178))


### Documentation

* add plugins index, unpin latest alias from dev, fix versioned-docs install ([#297](https://github.com/AllenCell/biofile-segmentation/issues/297)) ([0627818](https://github.com/AllenCell/biofile-segmentation/commit/06278187bda1f6d38277f9026116676e89e43077))
* add plugins stage to canonical pipeline enumerations ([#292](https://github.com/AllenCell/biofile-segmentation/issues/292)) ([d613ec5](https://github.com/AllenCell/biofile-segmentation/commit/d613ec5ecd0841144c474071623db55930cc5f3e))
* render LaTeX math via MathJax and widen content column ([#295](https://github.com/AllenCell/biofile-segmentation/issues/295)) ([a2ba8c1](https://github.com/AllenCell/biofile-segmentation/commit/a2ba8c16ca0fe38f27b6d83afb3c4c4f58699a8b))
* **workflows:** regenerate HTML [skip ci] ([7eaf5ca](https://github.com/AllenCell/biofile-segmentation/commit/7eaf5caa10b7322402193c5918a266c46e4ab523))

## [2.14.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.13.0...v2.14.0) (2026-05-19)


### Added

* add folder-of-TIFs input support with layout detection and voxel-size discovery ([#282](https://github.com/AllenCell/biofile-segmentation/issues/282)) ([0845bef](https://github.com/AllenCell/biofile-segmentation/commit/0845bef10c1cbe0b7b5bcc1eaca9c298a81b54cd))
* add pipeline_run_plugins parameter to enable custom analyses ([#281](https://github.com/AllenCell/biofile-segmentation/issues/281)) ([ac89f92](https://github.com/AllenCell/biofile-segmentation/commit/ac89f92857048a2e318b5480bb94007a95e56cf7))
* **install:** add aicspylibczi cp314 fork wheel pre-install for Python 3.14 ([#280](https://github.com/AllenCell/biofile-segmentation/issues/280)) ([563486f](https://github.com/AllenCell/biofile-segmentation/commit/563486f36d7c53610477c4ad8a73d9d777d03370))
* **install:** migrate pylibCZIrw to v6.0.1+py314 release and add cp314t pre-install ([51767da](https://github.com/AllenCell/biofile-segmentation/commit/51767da5030d44a5190a9f146b6d69162a535838))
* **install:** pre-install aicspylibczi cp314t free-threaded wheels ([#286](https://github.com/AllenCell/biofile-segmentation/issues/286)) ([8c5ce17](https://github.com/AllenCell/biofile-segmentation/commit/8c5ce1797e7075c3aacfccb4e3b844d697f96c59))


### Fixed

* **features:** fall back to tempdir when home path is unusable for CuPy cache ([#284](https://github.com/AllenCell/biofile-segmentation/issues/284)) ([e3ba1d2](https://github.com/AllenCell/biofile-segmentation/commit/e3ba1d2205f6724582362bde9f2dcd3f7b2e7f75))
* **features:** point CuPy kernel cache at writable per-user path ([#272](https://github.com/AllenCell/biofile-segmentation/issues/272)) ([8b08316](https://github.com/AllenCell/biofile-segmentation/commit/8b08316f41f2c20d8566af290d5c9eb3782c8898))
* **install:** gate Windows fork-wheel install on venv interpreter arch ([32c6d1f](https://github.com/AllenCell/biofile-segmentation/commit/32c6d1ff4a21b0915d0e5ad482c794115758cdd3))
* **install:** install pytorch via pip inside conda env; add cu130 fallback YAML ([#278](https://github.com/AllenCell/biofile-segmentation/issues/278)) ([1213b06](https://github.com/AllenCell/biofile-segmentation/commit/1213b0663c597bf034d9a445806adcc3ecfaee74))
* **preprocessing:** default crop_percentage to 115 for new projects ([#288](https://github.com/AllenCell/biofile-segmentation/issues/288)) ([8c600c0](https://github.com/AllenCell/biofile-segmentation/commit/8c600c00a043e9d031a751d2151a03536ec2a0b3))
* **sync:** order batch syncs by merged-at, not PR number ([#285](https://github.com/AllenCell/biofile-segmentation/issues/285)) ([603acd4](https://github.com/AllenCell/biofile-segmentation/commit/603acd4cf9db1c0ef56bc14d3aba9d50ca9f4fa4))
* **ui:** expand multi-scene files into per-scene rows in CSV-of-paths mode ([#283](https://github.com/AllenCell/biofile-segmentation/issues/283)) ([f29e1a3](https://github.com/AllenCell/biofile-segmentation/commit/f29e1a3015b8294c87d6e969bb3a2135f1cd510c))


### Performance

* **features:** fix multi-minute stall in neighbors at large 'Expand by pixels' distance ([#276](https://github.com/AllenCell/biofile-segmentation/issues/276)) ([90bfa4a](https://github.com/AllenCell/biofile-segmentation/commit/90bfa4a4121c5770f0ae0b82fa0ee279d2dc3017))


### Documentation

* **workflows:** regenerate HTML [skip ci] ([d56f9ba](https://github.com/AllenCell/biofile-segmentation/commit/d56f9ba8d7a81ec3d6ec694a3e26f4dac2047799))
* **workflows:** regenerate HTML [skip ci] ([321d0aa](https://github.com/AllenCell/biofile-segmentation/commit/321d0aad0b0a78cc63a76ad7f12286b148114d1c))
* **workflows:** regenerate HTML [skip ci] ([de367b9](https://github.com/AllenCell/biofile-segmentation/commit/de367b9fb810f22dc2d086a1971dbc0d94f74e01))
* **workflows:** restructure 3D spheroid guide + add lightbox image viewer ([#290](https://github.com/AllenCell/biofile-segmentation/issues/290)) ([722105c](https://github.com/AllenCell/biofile-segmentation/commit/722105cbb4e5fcf07a322dc212c6a6d071facd3d))
* **workflows:** spheroid recipe walkthrough + 4K-fluid layout ([#289](https://github.com/AllenCell/biofile-segmentation/issues/289)) ([19d0ab3](https://github.com/AllenCell/biofile-segmentation/commit/19d0ab374340e128581f24f1e69b12d225349d14))


### Maintenance

* **deps:** drop CUDA 12 and Python 3.12 from supported matrix; CUDA 13.x / R570+ driver required going forward ([#275](https://github.com/AllenCell/biofile-segmentation/issues/275)) ([136b9fc](https://github.com/AllenCell/biofile-segmentation/commit/136b9fcce97e5ed38b81b5f9271331a0ee2f65f4))
* **deps,config:** bump Python min to 3.13, fill in 9 missing segment param descriptions, add `scripts/gen_param_docs.py` + pre-commit drift guard ([#279](https://github.com/AllenCell/biofile-segmentation/issues/279)) ([9befe52](https://github.com/AllenCell/biofile-segmentation/commit/9befe52a34e392d44479cbdeaf13462f24b77487))

## [2.13.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.12.0...v2.13.0) (2026-05-15)


### Added

* **batch-sync:** mirror release-please tags + GitHub Releases to AllenCell ([#269](https://github.com/AllenCell/biofile-segmentation/issues/269)) ([e5e7426](https://github.com/AllenCell/biofile-segmentation/commit/e5e742686698caf6d47a1e994abd6bdf559c5547))
* **installer:** enable Python 3.14 on Windows via fork pylibCZIrw wheel ([#261](https://github.com/AllenCell/biofile-segmentation/issues/261)) ([a527eee](https://github.com/AllenCell/biofile-segmentation/commit/a527eeee64ea4dee66c1f5c6ad6338d8aae14455))
* **mirror:** add reverse-sync workflows (AllenCell -&gt; personal) ([#273](https://github.com/AllenCell/biofile-segmentation/issues/273)) ([736c5da](https://github.com/AllenCell/biofile-segmentation/commit/736c5da9cc0b74ae2ffcb2706072d65d703d8d7a))
* **mirror:** disable AllenCell-side automation, prep reverse-sync namespace ([#271](https://github.com/AllenCell/biofile-segmentation/issues/271)) ([13dbc4c](https://github.com/AllenCell/biofile-segmentation/commit/13dbc4c00d8d8cf2227b5f920fc9c772077bf556))
* **release:** allow workflow_dispatch to rebuild versioned docs for an existing tag ([#270](https://github.com/AllenCell/biofile-segmentation/issues/270)) ([d79e789](https://github.com/AllenCell/biofile-segmentation/commit/d79e7898a8ae7739ef9f1abd4d8619e1831ee542))
* **sync:** full-history bootstrap + lossless comment preservation ([#266](https://github.com/AllenCell/biofile-segmentation/issues/266)) ([18658c3](https://github.com/AllenCell/biofile-segmentation/commit/18658c36ffb660bf9493d5034d79649cb0deb691))


### Fixed

* **batch-sync:** full-history sync — tree-replacement, auto-merge, LFS bypass, RUNNER_TEMP scratch ([#268](https://github.com/AllenCell/biofile-segmentation/issues/268)) ([dea089c](https://github.com/AllenCell/biofile-segmentation/commit/dea089ceea7e45fff534dfb5cd326a74e1c8930a))
* **batch-sync:** skip PRs not merged to main + graceful SHA-missing handling ([#267](https://github.com/AllenCell/biofile-segmentation/issues/267)) ([102bff0](https://github.com/AllenCell/biofile-segmentation/commit/102bff00c6da6a38894f4967570a89a7895a2113))
* **sync:** cache rewriter script + truncate long PR bodies for AllenCell sync ([#265](https://github.com/AllenCell/biofile-segmentation/issues/265)) ([0afafa7](https://github.com/AllenCell/biofile-segmentation/commit/0afafa7eae8c1bcfd6751e412072849d6ab90cba))
* **workflows:** drop GITHUB_TOKEN extraheader before AllenCell git ops ([#263](https://github.com/AllenCell/biofile-segmentation/issues/263)) ([8693124](https://github.com/AllenCell/biofile-segmentation/commit/8693124e00e45cc29e5662c79655e6a861df01a9))
* **workflows:** set persist-credentials:false on AllenCell checkouts ([#264](https://github.com/AllenCell/biofile-segmentation/issues/264)) ([8d7b52f](https://github.com/AllenCell/biofile-segmentation/commit/8d7b52faeccfd7d86976a86a6f1685a1bc28822e))


### Documentation

* bidirectional AllenCell sync rules in CLAUDE.md ([#274](https://github.com/AllenCell/biofile-segmentation/issues/274)) ([8298d3e](https://github.com/AllenCell/biofile-segmentation/commit/8298d3e83380655f43d11f9a9ffed0db9fb90f03))

## [2.12.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.11.0...v2.12.0) (2026-05-15)


### Added

* **sync:** add bootstrap-allencell workflow + /sync-allencell bootstrap ([#257](https://github.com/AllenCell/biofile-segmentation/issues/257)) ([d509811](https://github.com/AllenCell/biofile-segmentation/commit/d5098118274fb1700911cfaba8fac88e82c19c00))


### Fixed

* **bootstrap:** strip never-sync paths before squashing ([#258](https://github.com/AllenCell/biofile-segmentation/issues/258)) ([43c0301](https://github.com/AllenCell/biofile-segmentation/commit/43c0301f9ebc403d6f2e79f1c04ee693eb6aa477))
* **ci:** gate docker push on inputs.tag_name, add tag_name to dispatch ([#255](https://github.com/AllenCell/biofile-segmentation/issues/255)) ([2e60c80](https://github.com/AllenCell/biofile-segmentation/commit/2e60c80406cd4ea0d6fb5dc5ac7207a2834d7157))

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

## [2.10.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.9.0...v2.10.0) (2026-05-07)


### Added

* **cli,io:** add `bfs run` headless filelist generation + pipeline ([#223](https://github.com/AllenCell/biofile-segmentation/issues/223)) ([93760bc](https://github.com/AllenCell/biofile-segmentation/commit/93760bcf5019c6797ca1a3b2285c14eac34d03f2))


### Fixed

* **cli,io:** address CodeRabbit feedback from PR [#223](https://github.com/AllenCell/biofile-segmentation/issues/223) ([#224](https://github.com/AllenCell/biofile-segmentation/issues/224)) ([c4ddc3d](https://github.com/AllenCell/biofile-segmentation/commit/c4ddc3d080c5f5442c5103ed0cfc89ad48f008fa))
* **preprocessing,segmentation:** serialize concurrent TRT engine builds ([#216](https://github.com/AllenCell/biofile-segmentation/issues/216)) ([f975465](https://github.com/AllenCell/biofile-segmentation/commit/f9754650fa61c937a7f543fa3db78ae09c2346dc))
* TRT engine thread-safe inference + Nuclei FL Channel allows None ([#219](https://github.com/AllenCell/biofile-segmentation/issues/219)) ([a7a7760](https://github.com/AllenCell/biofile-segmentation/commit/a7a7760f7e1e5756f673ba20e11aa06a118d9eae))
* **ui,api,orchestrators:** honor filelist `selected` column in segment/track/features ([#221](https://github.com/AllenCell/biofile-segmentation/issues/221)) ([26436bd](https://github.com/AllenCell/biofile-segmentation/commit/26436bd9ddf9fc28ab0faeb59b7add9eb1d8948b))
* **ui,tests:** address CodeRabbit follow-ups for PRs [#216](https://github.com/AllenCell/biofile-segmentation/issues/216), [#218](https://github.com/AllenCell/biofile-segmentation/issues/218), [#219](https://github.com/AllenCell/biofile-segmentation/issues/219) ([#220](https://github.com/AllenCell/biofile-segmentation/issues/220)) ([fbcddf5](https://github.com/AllenCell/biofile-segmentation/commit/fbcddf53dfd585d5572477f4447c0dca086265ac))
* **ui:** stop CSV reload from overwriting user edits via widget cache desync ([#218](https://github.com/AllenCell/biofile-segmentation/issues/218)) ([bb88643](https://github.com/AllenCell/biofile-segmentation/commit/bb88643e7e5c42f7f147ed76202a939326bd899d))
* **utils:** scene_selection handles Windows backslash paths on Linux ([#222](https://github.com/AllenCell/biofile-segmentation/issues/222)) ([9a0cab1](https://github.com/AllenCell/biofile-segmentation/commit/9a0cab14cc0f5dcf47bb3442cb3b62d99e64bde9))

## [2.9.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.8.6...v2.9.0) (2026-05-05)


### Added

* **cli:** add argument-driven standalone parity mode ([#210](https://github.com/AllenCell/biofile-segmentation/issues/210)) ([ffb3daf](https://github.com/AllenCell/biofile-segmentation/commit/ffb3daf7e24eb11e74f4b5ea2084f387ddd8285c))


### Fixed

* **config:** normalize legacy boolean migration values ([#208](https://github.com/AllenCell/biofile-segmentation/issues/208)) ([a560af6](https://github.com/AllenCell/biofile-segmentation/commit/a560af66cff5b16e244c37de08656889f0b6640f))
* **plugins:** vectorize fluidization metrics and fix correctness bugs ([#212](https://github.com/AllenCell/biofile-segmentation/issues/212)) ([ab94eeb](https://github.com/AllenCell/biofile-segmentation/commit/ab94eeb0069bb51cad7ad77a983398a12e414526))


### Maintenance

* **features:** remove unused cp_measure_gpu backwards-compat aliases ([#215](https://github.com/AllenCell/biofile-segmentation/issues/215)) ([827d10d](https://github.com/AllenCell/biofile-segmentation/commit/827d10db0a826d5d9b73cf5f19aed0ed14138e2f))

## [2.8.6](https://github.com/AllenCell/biofile-segmentation/compare/v2.8.5...v2.8.6) (2026-04-23)


### Maintenance

* release 2.8.6 ([#205](https://github.com/AllenCell/biofile-segmentation/issues/205)) ([dfb4abe](https://github.com/AllenCell/biofile-segmentation/commit/dfb4abef29ef525b3d56f64138552c0636d358dc))

## [2.8.5](https://github.com/AllenCell/biofile-segmentation/compare/v2.8.4...v2.8.5) (2026-04-21)


### Fixed

* **features:** avoid redundant full-volume GPU copies in CP measurements ([8932c1a](https://github.com/AllenCell/biofile-segmentation/commit/8932c1a647bf637e7dcf2ac3ee4d4637f46f491c))
* **features:** avoid redundant full-volume GPU copies in CP measurements ([365f1b5](https://github.com/AllenCell/biofile-segmentation/commit/365f1b5f32de69de990d2b3c4ecb0153f547308f))
* **features:** chunk intensity bincounts to eliminate 10GB transients ([#195](https://github.com/AllenCell/biofile-segmentation/issues/195)) ([65074fc](https://github.com/AllenCell/biofile-segmentation/commit/65074fca27f16639908072ecf25f6afdc56a5be7))
* **features:** fail fast on fatal CUDA errors instead of silently cascading ([#197](https://github.com/AllenCell/biofile-segmentation/issues/197)) ([187ce85](https://github.com/AllenCell/biofile-segmentation/commit/187ce85ff9c4460dc6bd7318dd415edd7538bddf))
* **features:** use int64 indices in CUDA kernels to prevent overflow OOB ([#198](https://github.com/AllenCell/biofile-segmentation/issues/198)) ([b2a416e](https://github.com/AllenCell/biofile-segmentation/commit/b2a416e599004e8c7c9d6f173d38278d85adc0bc))
* **features:** fix CP neighbor OOM, preserve Zernike rows, and widen self-exclusion ([#199](https://github.com/AllenCell/biofile-segmentation/issues/199)) ([d7ec557](https://github.com/AllenCell/biofile-segmentation/commit/d7ec557))
* **features:** fix CP physical unit exports from params ([#201](https://github.com/AllenCell/biofile-segmentation/issues/201)) ([e40541a](https://github.com/AllenCell/biofile-segmentation/commit/e40541a))
* **segmentation:** honor multi-GPU scheduler in percentile stretch ([#202](https://github.com/AllenCell/biofile-segmentation/issues/202)) ([f519033](https://github.com/AllenCell/biofile-segmentation/commit/f519033))
* **plugins:** resolve spheroid thickness dual-GPU hang on large colonies ([#203](https://github.com/AllenCell/biofile-segmentation/issues/203)) ([1dae0fb](https://github.com/AllenCell/biofile-segmentation/commit/1dae0fb5f46eaebeef88aa03ff25929a6ad8b5f0))


### Testing

* check actual buffer allocation, not astype invocation ([68dc7ef](https://github.com/AllenCell/biofile-segmentation/commit/68dc7efb26f3d31835d928be87418ac1a461b2cb))

## [2.8.4](https://github.com/AllenCell/biofile-segmentation/compare/v2.8.3...v2.8.4) (2026-04-19)


### Fixed

* **ui:** point cellpose discovery at models/segmentation_models ([3ae616b](https://github.com/AllenCell/biofile-segmentation/commit/3ae616b2f973573cef8f6af5d3383e6ed4abe126))
* **ui:** point cellpose discovery at models/segmentation_models ([62d0ec3](https://github.com/AllenCell/biofile-segmentation/commit/62d0ec303f852b70e70c262a5bcc461455cd2502))

## [2.8.3](https://github.com/AllenCell/biofile-segmentation/compare/v2.8.2...v2.8.3) (2026-04-19)


### Fixed

* **installer:** cd into bfs_dir in UI launchers so model discovery works ([0617344](https://github.com/AllenCell/biofile-segmentation/commit/0617344741927a3c5341506514bbeed0918afa34))
* **installer:** cd into bfs_dir in UI launchers so model discovery works ([2dc379c](https://github.com/AllenCell/biofile-segmentation/commit/2dc379c05f894d276b9194564ffcc3f131f7ebf6))
* resolve CodeRabbit and Codecov issues from PR [#190](https://github.com/AllenCell/biofile-segmentation/issues/190) ([b502265](https://github.com/AllenCell/biofile-segmentation/commit/b502265f30992b05ad6871b91b3562cd2b957b79))
* **segmentation:** unify flow_threshold defaults to 0.0 across all layers ([a0be136](https://github.com/AllenCell/biofile-segmentation/commit/a0be13672191883433fd0c25703c424b277586de))
* **segment:** default to cpsam, 3d_flows, flow_threshold 0.0 ([31d024a](https://github.com/AllenCell/biofile-segmentation/commit/31d024adf3c0bd5260ae8ec906353a367e8122ca))

## [2.8.2](https://github.com/AllenCell/biofile-segmentation/compare/v2.8.1...v2.8.2) (2026-04-19)


### Fixed

* **segmentation:** address CodeRabbit review — unambiguous model resolution and per-model TRT cache ([4660268](https://github.com/AllenCell/biofile-segmentation/commit/4660268719338f407067e33f9874f2a25c6da2fb))
* **segmentation:** clarify Cellpose model labels and store resolved weights path ([045fbaa](https://github.com/AllenCell/biofile-segmentation/commit/045fbaae4aa987173b61a8d1b6b87c180a5b3958))


### Testing

* **segmentation:** fix Windows-incompatible absolute-path test ([b7d9be5](https://github.com/AllenCell/biofile-segmentation/commit/b7d9be583edb4855f520235940482330074ae4b8))

## [2.8.1](https://github.com/AllenCell/biofile-segmentation/compare/v2.8.0...v2.8.1) (2026-04-19)


### Fixed

* **logging:** keep Quick Edit enabled by default so users can copy tracebacks ([f6cffec](https://github.com/AllenCell/biofile-segmentation/commit/f6cffec26fde047c8298a10867acddea0d63b75c))

## [2.8.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.7.6...v2.8.0) (2026-04-18)


### Added

* **docker,ci:** wire end-to-end bfs2-gpu-full image (slim + baked models) ([e2da70e](https://github.com/AllenCell/biofile-segmentation/commit/e2da70e65e7b2433e75729bf1e61815f6e67c94d))
* **installer,ui:** bundle models folder via installer, replace model-path text inputs with selectors ([e6890f9](https://github.com/AllenCell/biofile-segmentation/commit/e6890f949abe4653b652300602b87750ef87dbd9))
* **models,docker,beaker:** variant-grouped cellpose discovery, classification bundle, docker bake-or-mount, beaker models source ([4ea7daf](https://github.com/AllenCell/biofile-segmentation/commit/4ea7daf8c38cda44062eb1da087fbff9308863ad))
* **models,installer,docker:** bundle models, variant discovery, bake-or-mount ([5e2740a](https://github.com/AllenCell/biofile-segmentation/commit/5e2740a814012a60cf2a2aa4b0056597a01e3af5))


### Fixed

* address CodeRabbit review issues and improve test coverage ([cc99cc1](https://github.com/AllenCell/biofile-segmentation/commit/cc99cc1048909c2f2d96b61f0b5a6967ff45a871))
* **docs,installer,models:** unblock Docs Build and address CodeRabbit PR [#184](https://github.com/AllenCell/biofile-segmentation/issues/184) ([8bd4df6](https://github.com/AllenCell/biofile-segmentation/commit/8bd4df6242126cabd9dffd3121178e470c0b9944))
* resolve remaining CodeRabbit review issues ([888e29a](https://github.com/AllenCell/biofile-segmentation/commit/888e29a030f510d3e1df9eeff724fe046723fd0c))
* **segmentation:** warm up cuBLAS-Lt before first Cellpose eval ([819fa58](https://github.com/AllenCell/biofile-segmentation/commit/819fa588b5483b430a4370cb01772a43c63f25d8))
* **segmentation:** warm up cuBLAS-Lt before first Cellpose eval ([bd44d61](https://github.com/AllenCell/biofile-segmentation/commit/bd44d61528c1e3d133962d825e4873dc746a4a6c))


### Documentation

* **docker:** explain how to bake models when CI builds the image ([813c95a](https://github.com/AllenCell/biofile-segmentation/commit/813c95ab9116f342608ef4812d148e314c08d00a))


### Testing

* **segmentation:** cover warmup_torch_device calls in preload_segmentation_models ([68f9f28](https://github.com/AllenCell/biofile-segmentation/commit/68f9f28182958dd1e0ce0ba43dfd98934e07d96e))
* **segmentation:** rename warmup tests to follow test_&lt;function&gt;_&lt;scenario&gt;_&lt;outcome&gt; convention ([19ab9bb](https://github.com/AllenCell/biofile-segmentation/commit/19ab9bb6f7212ffb37e98ca5dce8e4aa4ba66aff))

## [2.7.6](https://github.com/AllenCell/biofile-segmentation/compare/v2.7.5...v2.7.6) (2026-04-17)


### Fixed

* **logging:** prevent Windows console Quick Edit stalls ([b7a2c21](https://github.com/AllenCell/biofile-segmentation/commit/b7a2c21b6c423a2c82302b45519262fcb20a367d))
* **logging:** prevent Windows console Quick Edit stalls ([94b54e1](https://github.com/AllenCell/biofile-segmentation/commit/94b54e1a7620a359f9f866d1c8f2cb8fc2c1aadf))

## [2.7.5](https://github.com/AllenCell/biofile-segmentation/compare/v2.7.4...v2.7.5) (2026-04-17)


### Fixed

* **denoise:** unblock CP3 shutdown, verify on timeout, and restore GPU slots ([e8e5e68](https://github.com/AllenCell/biofile-segmentation/commit/e8e5e68873585182e801f92871c4975341284f61))
* **denoise:** unblock CP3 shutdown, verify on timeout, and restore GPU slots ([b90eac1](https://github.com/AllenCell/biofile-segmentation/commit/b90eac12ba0152df19f417add1ecfe5b55b41bd2))

## [2.7.4](https://github.com/AllenCell/biofile-segmentation/compare/v2.7.3...v2.7.4) (2026-04-17)


### Fixed

* **preprocessing:** address CodeRabbit feedback from PR [#175](https://github.com/AllenCell/biofile-segmentation/issues/175) and PR [#176](https://github.com/AllenCell/biofile-segmentation/issues/176) ([5c9b2b0](https://github.com/AllenCell/biofile-segmentation/commit/5c9b2b085f17beff3aff44badd5ff880c93d6975))
* **preprocessing:** address CodeRabbit feedback from PR [#175](https://github.com/AllenCell/biofile-segmentation/issues/175) and PR [#176](https://github.com/AllenCell/biofile-segmentation/issues/176) ([523e839](https://github.com/AllenCell/biofile-segmentation/commit/523e839fe58ec0aef0eb4f2ba6da99443ed5d8eb))
* **preprocessing:** honor zatt_input_source/denoise_input_source in single-stage path ([f0de2fd](https://github.com/AllenCell/biofile-segmentation/commit/f0de2fd08c1a2446ac0e167a79338cbb032d5ce8))
* **preprocessing:** honor zatt_input_source/denoise_input_source in single-stage path ([2bfaadf](https://github.com/AllenCell/biofile-segmentation/commit/2bfaadfaa818d75058538b5c0e0e07f6f78c6812))
* **preprocessing:** resolve CP3 venv by env_name in pip-installed layouts ([afbf5ee](https://github.com/AllenCell/biofile-segmentation/commit/afbf5eebeb7392c3732451ae4ef83673001cc585))

## [2.7.3](https://github.com/AllenCell/biofile-segmentation/compare/v2.7.2...v2.7.3) (2026-04-16)


### Fixed

* **preprocessing:** address CodeRabbit review issues and improve coverage ([5eacc82](https://github.com/AllenCell/biofile-segmentation/commit/5eacc8202da839696f9554429783a20d62219737))
* **preprocessing:** address PR [#172](https://github.com/AllenCell/biofile-segmentation/issues/172) CI failure and CodeRabbit review ([da00058](https://github.com/AllenCell/biofile-segmentation/commit/da0005828d9e4c66c0937ae87f078d2dda2e20e1))
* **preprocessing:** enforce absolute output_dir and check skip before worker setup ([ec420af](https://github.com/AllenCell/biofile-segmentation/commit/ec420aff1991b6268cdf50935a25e7b98c7b71b3))
* **preprocessing:** enforce absolute output_dir and skip-check before worker setup ([84a6c70](https://github.com/AllenCell/biofile-segmentation/commit/84a6c7098c4f0ffafcca9573cca5e5143794b7e8))
* **preprocessing:** guard feat_result KeyError and improve patch coverage ([7c02f20](https://github.com/AllenCell/biofile-segmentation/commit/7c02f20ecae3aed13a2b9e25efad956ac4a15519))
* **preprocessing:** guard stale session-state paths and fix test naming ([e42361a](https://github.com/AllenCell/biofile-segmentation/commit/e42361ae4c748ff27c7a84fa5e319ab4e8b8111b))
* **preprocessing:** pin inner z-attenuation scheduler to outer-assigned GPU ([df50caf](https://github.com/AllenCell/biofile-segmentation/commit/df50cafba01634213c05ed8dddcd89047e3f6fd4))
* **preprocessing:** pin z-atten inner scheduler to outer-assigned GPU ([5b1b3b7](https://github.com/AllenCell/biofile-segmentation/commit/5b1b3b791029239574d68d7a02f8dcb197a66607))
* **test:** use samefile() for Windows short-path comparison in z_attenuation test ([2aae823](https://github.com/AllenCell/biofile-segmentation/commit/2aae823b33f3ac1fdf53ce2e50b6876a26e7c135))

## [2.7.2](https://github.com/AllenCell/biofile-segmentation/compare/v2.7.1...v2.7.2) (2026-04-16)


### Fixed

* **preprocessing:** extend skip-if-exists fix to single-path and deno… ([7cf46be](https://github.com/AllenCell/biofile-segmentation/commit/7cf46be49834e797a3d80758d797bb52b21653e1))
* **preprocessing:** extend skip-if-exists fix to single-path and denoise stages ([e53981e](https://github.com/AllenCell/biofile-segmentation/commit/e53981e3aaccaefd8dc6c08cf94cb5d667ef5b44))
* **preprocessing:** make skip-if-exists detect partial channel outputs and log decisions ([1ba43e6](https://github.com/AllenCell/biofile-segmentation/commit/1ba43e68842b7c7acdfd5105bef1a6536666a31e))
* **preprocessing:** resolve CodeRabbit review issues on PR [#171](https://github.com/AllenCell/biofile-segmentation/issues/171) ([bf39c65](https://github.com/AllenCell/biofile-segmentation/commit/bf39c65f29dd2f26daa5ccdfef4efb17630ff08c))
* **preprocessing:** resolve remaining CodeRabbit findings on PR [#171](https://github.com/AllenCell/biofile-segmentation/issues/171) ([c2890ad](https://github.com/AllenCell/biofile-segmentation/commit/c2890adfa882162f3dfd8810085184421ace069c))
* **preprocessing:** wire z-attenuation to multi-GPU scheduler and resolve output paths ([3eb6291](https://github.com/AllenCell/biofile-segmentation/commit/3eb6291decbb8d56d91382a0db1a1c79e3fad73e))
* **ui:** also sync project dir on Browse Directory "Select This" ([fdb35a8](https://github.com/AllenCell/biofile-segmentation/commit/fdb35a83013ff3f07519be42f5b60edb91dc7d66))
* **ui:** auto-sync project_root and file_list_csv on changes ([b89511d](https://github.com/AllenCell/biofile-segmentation/commit/b89511d1c1e22af0f21e7c3adc454b39f28a38e5))


### Testing

* **preprocessing:** cover new z-attenuation dispatch + cleanup helpers ([e7347a6](https://github.com/AllenCell/biofile-segmentation/commit/e7347a6d22f41cf00913498a4af42da6dff102ee))

## [2.7.1](https://github.com/AllenCell/biofile-segmentation/compare/v2.7.0...v2.7.1) (2026-04-16)


### Fixed

* **installer,segmentation:** include label-free extras in standalone installer; harden LF-only segmentation path ([f3101a9](https://github.com/AllenCell/biofile-segmentation/commit/f3101a998267a4f11f8321c4cd341366f71a7d48))
* **installer,segmentation:** include label-free extras in standalone installer; harden LF-only segmentation path ([44ad278](https://github.com/AllenCell/biofile-segmentation/commit/44ad2789ab4c15212ca5091365965b0d93eadc19))
* **ui:** close napari launch log handle and add uninstaller ([98cea44](https://github.com/AllenCell/biofile-segmentation/commit/98cea44bca5c52338c1c740a4a6ee13d1393c360))

## [2.7.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.6.1...v2.7.0) (2026-04-15)


### Added

* **classification:** add balanced class weights and annotation reuse ([c8f2a30](https://github.com/AllenCell/biofile-segmentation/commit/c8f2a30e6b387aadf14ff54dd25ed1e142b745dd))
* **features:** run feature extraction across multiple preprocessing sources ([14ed27b](https://github.com/AllenCell/biofile-segmentation/commit/14ed27bb550d8218a79a8e28d2b4ee8397d3a9f7))
* **napari:** scene-aware annotations, filters, and predictions independence ([3887e85](https://github.com/AllenCell/biofile-segmentation/commit/3887e8552de0cafa5357e9cf3b9cec82748e349a))
* **plugins:** add mitotic fraction from classifier predictions ([777985e](https://github.com/AllenCell/biofile-segmentation/commit/777985ee5dbf53c61bd27dc4e8fec9390a46949f))
* **plugins:** add morphological cleanup for colony masks ([b19a9b9](https://github.com/AllenCell/biofile-segmentation/commit/b19a9b9319e43e53869619e9dbee3b804b5b68da))
* **plugins:** multiselect widget + plugin_output discoverability across napari/Streamlit ([3de590b](https://github.com/AllenCell/biofile-segmentation/commit/3de590b1e2efbd9dc6fb10de4052c13d364599b1))


### Fixed

* **installer,labelfree,ui:** add label-free deps to all installers; fix CR issues ([1c23456](https://github.com/AllenCell/biofile-segmentation/commit/1c2345669a057eacfc4ed9ca219a95b0927e1088))
* **lint:** sort __init__.py TYPE_CHECKING imports (ruff I001) ([a5af4a0](https://github.com/AllenCell/biofile-segmentation/commit/a5af4a0886fefac4fdbb5b7736e7b26d39453c39))
* **napari+classification:** CI lint + CodeRabbit scene-aware merge/import bugs ([8c6ea8e](https://github.com/AllenCell/biofile-segmentation/commit/8c6ea8e7d47648f431a61456927c74b6e8bda515))
* **plugins:** auto-detect channel and recursive glob for spheroid plugin ([06ece35](https://github.com/AllenCell/biofile-segmentation/commit/06ece353ddb48e79f2a95c7fba966fb7b9868adf))
* **plugins:** auto-detect channel/settings and recursive glob for spheroid plugin ([161a5b2](https://github.com/AllenCell/biofile-segmentation/commit/161a5b283ae809221eda39b5faa41fff5d193d45))
* **plugins:** fill inter-cell gaps before lumen detection to fix thickness underestimate ([06c20f8](https://github.com/AllenCell/biofile-segmentation/commit/06c20f8a63df078f9b80f48c5a3ca34ec476e994))
* **plugins:** make spheroid thickness heatmaps dense over all angles ([af83c70](https://github.com/AllenCell/biofile-segmentation/commit/af83c70112e5855716e61855a40659516ad97a43))
* **plugins:** max_gap_area in µm² units; compute N_cells/mean_vol from cell mask ([6355dd0](https://github.com/AllenCell/biofile-segmentation/commit/6355dd057d053723992525ea35d2a20f96404d53))
* **plugins:** resolve ruff F841, scene-filter logic, lumen voxel filter, and CuPy-safe cell check ([5e73af6](https://github.com/AllenCell/biofile-segmentation/commit/5e73af6c1412fe2abea82524ee994d6863accf25))
* resolve all CodeRabbit issues and CI lint failures ([1213a91](https://github.com/AllenCell/biofile-segmentation/commit/1213a910de5482cb202f9a3cf4b47bbafd7d9cc9))
* **roi:** validate user percentile and forward config to CPU fallbacks ([d1995af](https://github.com/AllenCell/biofile-segmentation/commit/d1995afe9d9158e4fc59a0ad52b20d203117f381))
* **scene-key:** only None collapses to "" — preserve falsey scene_ids ([889c9dd](https://github.com/AllenCell/biofile-segmentation/commit/889c9ddd75f6da132d2ae07e1c92c898081d370a))
* **segmentation:** honor roi_percentile_value + viz correct ROI channel ([75a558d](https://github.com/AllenCell/biofile-segmentation/commit/75a558d4c428de1982c3a6e06f5caa6288fb1c3d))
* **spheroid_thickness:** match predictions by scene digit, repair lumen after apoptotic exclusion, cap half-spheroid Z face ([d7c5599](https://github.com/AllenCell/biofile-segmentation/commit/d7c559983aae5ba6a106483304ab70b234efef32))
* **ui:** harden OSError handling and fix test conventions per CodeRabbit review ([d512af9](https://github.com/AllenCell/biofile-segmentation/commit/d512af99f1f55b3cead01bf902740ebb74310d7a))
* **ui:** OME-Zarr autodiscovery for container directory layouts ([cd60a27](https://github.com/AllenCell/biofile-segmentation/commit/cd60a2747a7f2452e5cbe19be985f4cce3642885))
* **ui:** OME-Zarr autodiscovery for container directory layouts ([32ead1e](https://github.com/AllenCell/biofile-segmentation/commit/32ead1ec5e7283d666dfee6dbab4d4851f02d0d0))
* **ui:** replace deprecated use_container_width with width="stretch" ([9fcf28d](https://github.com/AllenCell/biofile-segmentation/commit/9fcf28d57471ad236fb6013a94a8dcd1e7b3fd46))
* **ui:** Streamlit deprecation fix and napari dock widget floating ([0c0bd77](https://github.com/AllenCell/biofile-segmentation/commit/0c0bd77ab915d231b17d8e3779587e085741eac0))
* **visualization:** napari dock float, OME-Zarr classify, multi-source zarr ([dddaf23](https://github.com/AllenCell/biofile-segmentation/commit/dddaf2356c2b3f7e8418180ce9767c6d72c8318f))
* **visualization:** napari dock float, OME-Zarr classify, multi-source zarr ([1d2fd4d](https://github.com/AllenCell/biofile-segmentation/commit/1d2fd4db2ada532d0d0d8307ebc5e35cdcfefb39))
* **visualization:** re-enable floating/movable on napari dock widgets ([77a3c94](https://github.com/AllenCell/biofile-segmentation/commit/77a3c94ce61c2be710af9a8535842cb485bc6b91))
* **visualization:** remove size constraints on dock widget container ([0c3431c](https://github.com/AllenCell/biofile-segmentation/commit/0c3431cc5dd022b4b83957193e6cab057c068e52))
* **visualization:** remove unused new_layer variables (ruff F841) ([2ce1868](https://github.com/AllenCell/biofile-segmentation/commit/2ce186860af2b00dd0b135dd29c99b5a64bddada))


### Performance

* **plugins:** dense heatmaps, colony cleanup, multi-GPU, dtype optimization ([856b64a](https://github.com/AllenCell/biofile-segmentation/commit/856b64a227fa4e6c342bd238cffc218beea5dfe3))
* **plugins:** multi-GPU scheduling, volume pre-filter, GPU-native cleanup ([7ba032c](https://github.com/AllenCell/biofile-segmentation/commit/7ba032ca473634e548744a0142fbe04b9ef1c111))
* **plugins:** optimize spheroid thickness dtypes and batch parallelism ([0cd89ce](https://github.com/AllenCell/biofile-segmentation/commit/0cd89ce5ba63fb78dd0ac83938d3a90ec1b3e43b))


### Documentation

* **plugins:** add metric definitions for spheroid thickness plugin ([f6a9786](https://github.com/AllenCell/biofile-segmentation/commit/f6a978693a7ff63daa15d3cd6942ead179e4e135))
* **plugins:** add metric definitions for spheroid thickness plugin ([56065f0](https://github.com/AllenCell/biofile-segmentation/commit/56065f00f176f8c6b79e4bc9f1e422bc92581609))


### Testing

* **features:** fix dtype assertions for pandas 3.0 StringDtype compatibility ([5bf7966](https://github.com/AllenCell/biofile-segmentation/commit/5bf7966ec4352fd64385612dd7ca7a80b360bc3d))

## [2.6.1](https://github.com/AllenCell/biofile-segmentation/compare/v2.6.0...v2.6.1) (2026-04-12)


### Fixed

* **docker:** use cache mode=min to prevent disk exhaustion on GHA runner ([#150](https://github.com/AllenCell/biofile-segmentation/pull/150), [c672480](https://github.com/AllenCell/biofile-segmentation/commit/c672480793ab47e021a770380429562d644f6091))
* **install:** patch BFS2_BRANCH in installer build, add version-aware source reuse ([#151](https://github.com/AllenCell/biofile-segmentation/pull/151), [6f92d0c](https://github.com/AllenCell/biofile-segmentation/commit/6f92d0cc0bb02d16ed8069eb3a3b5aef4c11552e))
* **plugins:** fix spheroid thickness auto-discovery to find *_cp_masks.tif ([#152](https://github.com/AllenCell/biofile-segmentation/pull/152), [73f65eb](https://github.com/AllenCell/biofile-segmentation/commit/73f65eb29aca3f1b917ae462b55c16c5f9a02c9b))
* **plugins:** resolve CodeRabbit review issues ([#152](https://github.com/AllenCell/biofile-segmentation/pull/152), [6cbe31f](https://github.com/AllenCell/biofile-segmentation/commit/6cbe31fc7bb1995eb0cc899b03d5bd9d997504e7))
* **plugins:** resolve second round of CodeRabbit review issues ([#152](https://github.com/AllenCell/biofile-segmentation/pull/152), [3d922a4](https://github.com/AllenCell/biofile-segmentation/commit/3d922a4af17238d22d678dfdd1ae7f5150727a41))
* **plugins:** use source-specific globs and add explicit path overrides ([#152](https://github.com/AllenCell/biofile-segmentation/pull/152), [1ccfb2f](https://github.com/AllenCell/biofile-segmentation/commit/1ccfb2fae415d321867ffdec32558adc19096ae5))
* **review:** resolve all CodeRabbit issues from PR [#151](https://github.com/AllenCell/biofile-segmentation/pull/151) ([d9c45b4](https://github.com/AllenCell/biofile-segmentation/commit/d9c45b4659eb48dcc95673235dbc462d59edd6da))
* **review:** use tomllib for version parsing instead of fragile regex ([#151](https://github.com/AllenCell/biofile-segmentation/pull/151), [79435ea](https://github.com/AllenCell/biofile-segmentation/commit/79435eaaa69090e7e5946d3f924c128754be2bc9))

## [2.6.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.5.0...v2.6.0) (2026-04-11)


### Added

* **io:** add rich ND2 provenance — per-channel metadata extraction for OME-Zarr ([#148](https://github.com/AllenCell/biofile-segmentation/pull/148), [3a042d0](https://github.com/AllenCell/biofile-segmentation/commit/3a042d0509c7a8b257f75a20248364149821ea9d))
* **postprocessing:** emit fully NGFF 0.5 compliant OME-Zarr metadata + resolution widget ([#148](https://github.com/AllenCell/biofile-segmentation/pull/148), [3019188](https://github.com/AllenCell/biofile-segmentation/commit/301918834ab4e51b5e978ae1139f178a9bc1ecf1))
* **postprocessing:** NGFF 0.5 compliant OME-Zarr metadata + napari resolution widget ([#148](https://github.com/AllenCell/biofile-segmentation/pull/148), [09bd360](https://github.com/AllenCell/biofile-segmentation/commit/09bd360e8bc134cca4efc8ce34e5e558546559e3))


### Fixed

* **docker:** add test -d guards and remove || true from venv cleanup ([#147](https://github.com/AllenCell/biofile-segmentation/pull/147), [5fdaf0a](https://github.com/AllenCell/biofile-segmentation/commit/5fdaf0a0b9478c2528836847fd851272c2369bd1))
* **docker:** repair broken Cellpose venv layout + pin CuPy + driver compat ([#147](https://github.com/AllenCell/biofile-segmentation/pull/147), [373667d](https://github.com/AllenCell/biofile-segmentation/commit/373667d2ebf15cd7593035c83214ed6ea4089b63))
* **docker:** resolve "no space left on device" during image export ([#147](https://github.com/AllenCell/biofile-segmentation/pull/147), [1ce920b](https://github.com/AllenCell/biofile-segmentation/commit/1ce920b37709f8a10c02ae1af68a474ab38bc5cb))
* **io:** sort TYPE_CHECKING imports alphabetically in bfs2/io/__init__.py ([#148](https://github.com/AllenCell/biofile-segmentation/pull/148), [2554cf5](https://github.com/AllenCell/biofile-segmentation/commit/2554cf5e69453f70aec7e56353139abc8d5a6dba))


### CI

* upgrade GitHub Actions to Node.js 24 versions ([#148](https://github.com/AllenCell/biofile-segmentation/pull/148), [f5c5122](https://github.com/AllenCell/biofile-segmentation/commit/f5c51225b8cea46fcc48514504c38b608de3ac9a))

## [2.5.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.4.0...v2.5.0) (2026-04-10)


### Added

* **plugins:** per-plot toggles, classification TIFF, multi-plugin runs ([#144](https://github.com/AllenCell/biofile-segmentation/pull/144), [eb4a811](https://github.com/AllenCell/biofile-segmentation/commit/eb4a81140d98d417426eb356676f187bc10e498e))
* **preprocessing:** add dual nuclei channel support for H2B sorting experiments ([#143](https://github.com/AllenCell/biofile-segmentation/pull/143), [c7eca27](https://github.com/AllenCell/biofile-segmentation/commit/c7eca2745dbe7de14cdc9c5637aa994cfd1b64cd))
* **spheroid_thickness:** per-cell multilayering classification ([#144](https://github.com/AllenCell/biofile-segmentation/pull/144), [51f2b1e](https://github.com/AllenCell/biofile-segmentation/commit/51f2b1e32d6982a89ca44421a6773f1232afaf20))


### Fixed

* **deps:** pin cupy-cuda13x and cupy-cuda12x to ==14.0.1 ([#145](https://github.com/AllenCell/biofile-segmentation/pull/145), [6132646](https://github.com/AllenCell/biofile-segmentation/commit/61326467da0ca2269fe75e2404b0b0efb0585312))
* **docker:** CRITICAL - install Cellpose 4 to main venv and CP3 to .venv-cp3 ([#145](https://github.com/AllenCell/biofile-segmentation/pull/145), [e7839a0](https://github.com/AllenCell/biofile-segmentation/commit/e7839a0b16eaaa56a4453a5388396f5d048e4d83))
* **docker:** override NVIDIA_REQUIRE_CUDA for driver compat ([#145](https://github.com/AllenCell/biofile-segmentation/pull/145), [c0da5e8](https://github.com/AllenCell/biofile-segmentation/commit/c0da5e8321c78d48e3d1d2226da4d9f646cbce2f))
* **plugins:** connected-components labeling + defensive numeric coercion ([#144](https://github.com/AllenCell/biofile-segmentation/pull/144), [423dd54](https://github.com/AllenCell/biofile-segmentation/commit/423dd542d76dc382f2a7b61c216ffc5c5fdca52b))
* **plugins:** consistent numeric types across all built-in plugins ([#144](https://github.com/AllenCell/biofile-segmentation/pull/144), [5b8efe9](https://github.com/AllenCell/biofile-segmentation/commit/5b8efe9ca0aa4847aed9230616ce69317d982573))
* **plugins:** prevent mixed-numeric crash and auto-detect spacing/labels ([#144](https://github.com/AllenCell/biofile-segmentation/pull/144), [4452a35](https://github.com/AllenCell/biofile-segmentation/commit/4452a359cb310fb1ac04d0d6900d331b34a5f6f1))
* **plugins:** unbreak plugin tab + spheroid thickness rewrite (multilayering, GPU) ([#144](https://github.com/AllenCell/biofile-segmentation/pull/144), [4815e2d](https://github.com/AllenCell/biofile-segmentation/commit/4815e2de47124212ff9eb91108c055411f27918a))
* **preprocessing:** address all CodeRabbit review issues ([#143](https://github.com/AllenCell/biofile-segmentation/pull/143), [2a6c5ba](https://github.com/AllenCell/biofile-segmentation/commit/2a6c5ba196f99751eacfc4bd121168b17cf9497c))
* **preprocessing:** atomically persist merged-channel metadata in single CSV write ([#143](https://github.com/AllenCell/biofile-segmentation/pull/143), [3fbadc8](https://github.com/AllenCell/biofile-segmentation/commit/3fbadc807d04addc846cde443734eb7a0d1b22ee))
* **spheroid_thickness:** surface-normal thickness via distance transform ([#144](https://github.com/AllenCell/biofile-segmentation/pull/144), [4be367e](https://github.com/AllenCell/biofile-segmentation/commit/4be367eb4511303557c27aa94b15d4a6437886ad))
* **ui:** normalize nuclei_merge_enabled to bool in preprocessing banner ([#143](https://github.com/AllenCell/biofile-segmentation/pull/143), [f1526be](https://github.com/AllenCell/biofile-segmentation/commit/f1526bed1612bde25d9678e36771683dd4fc7d87))


### Performance

* **spheroid_thickness:** GPU (cupy) backend via get_array_module ([#144](https://github.com/AllenCell/biofile-segmentation/pull/144), [d97540f](https://github.com/AllenCell/biofile-segmentation/commit/d97540fd8729304a85bc82a4812ebcdc49c37081))


### Documentation

* **docker:** correct driver compat table per official NVIDIA release notes ([#145](https://github.com/AllenCell/biofile-segmentation/pull/145), [3126c48](https://github.com/AllenCell/biofile-segmentation/commit/3126c48d7d693613a8b688c080478b0280e281dd))
* update docker-beaker.md to reference CUDA 13.2.0-cudnn images ([#145](https://github.com/AllenCell/biofile-segmentation/pull/145), [c4b580a](https://github.com/AllenCell/biofile-segmentation/commit/c4b580ac50e0d93451068d07604530bb1194e6b9))

## [2.4.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.3.0...v2.4.0) (2026-04-10)


### Added

* **visualization:** add OME-Zarr support to Napari viewer and annotation tools ([#141](https://github.com/AllenCell/biofile-segmentation/pull/141), [3e51ca8](https://github.com/AllenCell/biofile-segmentation/commit/3e51ca85dbddea9224027dd40e8cf5c69b2f80f6))


### Fixed

* **segment,postprocess:** address CodeRabbit review for PR [#140](https://github.com/AllenCell/biofile-segmentation/issues/140) ([fe2d05d](https://github.com/AllenCell/biofile-segmentation/commit/fe2d05d8f63f1ac23c6f52b072dc2630e8be34d3))
* **segment,postprocess:** downcast oversized mask dtypes, zarr 3.1 compat ([421ac37](https://github.com/AllenCell/biofile-segmentation/commit/421ac37b02ec8593a4ccf4d1ae6a1225ce62a573))
* **segment,postprocess:** downcast oversized mask dtypes, zarr 3.1 compat ([724ea06](https://github.com/AllenCell/biofile-segmentation/commit/724ea0648def6a2e0007d7b500bd6c03b925673b))
* **visualization:** resolve CodeRabbit findings for OME-Zarr viewer support ([#141](https://github.com/AllenCell/biofile-segmentation/pull/141), [4351545](https://github.com/AllenCell/biofile-segmentation/commit/43515456bcf9296d8df5ecfd86663c0c4da723a8))

## [2.3.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.2.0...v2.3.0) (2026-04-10)


### Added

* **postprocess,docs,ui:** add pyramid OME-Zarr, fix annotator, update docs ([5bb3e28](https://github.com/AllenCell/biofile-segmentation/commit/5bb3e2830c11d608c490c658b4aa2636ab901515))


### Fixed

* **coverage:** add pragma no cover to integration-only 2D code paths ([99a252e](https://github.com/AllenCell/biofile-segmentation/commit/99a252e14dccfef740ccce13a01f0a7b063b1413))
* **coverage:** add pragma no cover to per-scene 2D bypass branches ([0edaa34](https://github.com/AllenCell/biofile-segmentation/commit/0edaa34342f33ed030b0d6bc7d4e2f851e36d43f))
* **lint:** remove unused variable, rename loop var, drop unused import ([0335987](https://github.com/AllenCell/biofile-segmentation/commit/0335987d471ba5c9b103284b85bd9c0ec71901fc))
* **postprocessing:** preserve 2D dimensionality on empty mask early return ([42a171d](https://github.com/AllenCell/biofile-segmentation/commit/42a171d69df92309299c14b41aa28e6b3b901311))
* **postprocess:** read source TIFFs for pyramid instead of zarr level 0 ([7ae822f](https://github.com/AllenCell/biofile-segmentation/commit/7ae822f74079e354f0693dd76069c6c5e8189e7b))
* **preprocessing:** always overwrite in 2D pass-through copy ([3fce2b6](https://github.com/AllenCell/biofile-segmentation/commit/3fce2b6e61be7c719be08f9d697504d3530f7be2))
* **preprocessing:** resolve CodeRabbit review issues for PR [#137](https://github.com/AllenCell/biofile-segmentation/issues/137) ([cd7cb29](https://github.com/AllenCell/biofile-segmentation/commit/cd7cb29d41ca14ba4a3a2e67a32c89e92a51bbd4))
* **segmentation:** support 2D datasets across all processing stages ([1b21898](https://github.com/AllenCell/biofile-segmentation/commit/1b21898a8d05a9ac845679fb689003dff9a6f824))
* **review:** resolve all CodeRabbit issues from PR [#138](https://github.com/AllenCell/biofile-segmentation/issues/138) ([376b9a9](https://github.com/AllenCell/biofile-segmentation/commit/376b9a951228d7d42351574bde266ac67a981f71))
* **segmentation,preprocessing:** resolve CodeRabbit round-2 review issues ([fdb9ce7](https://github.com/AllenCell/biofile-segmentation/commit/fdb9ce742b311df4e2bc788d6a81f51f16dcd313))
* **segmentation,preprocessing:** resolve CodeRabbit round-3 review issues ([e211e54](https://github.com/AllenCell/biofile-segmentation/commit/e211e540273706b862169d796ad866f05c5aaf84))


### Testing

* **postprocess:** add coverage tests, pragma no cover for GUI-only code ([eb59c3b](https://github.com/AllenCell/biofile-segmentation/commit/eb59c3b026e5f713df6a3891c903aa3bb1e0821c))

## [2.2.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.1.5...v2.2.0) (2026-04-09)


### Added

* **batch:** add atomic checkpoint system for preemption-safe resume ([6cc7224](https://github.com/AllenCell/biofile-segmentation/commit/6cc7224ef40a57fc5fb6b7e7e51d6541765eee2a))
* **docker,beaker:** add Docker containerization and Beaker cluster support ([ead1980](https://github.com/AllenCell/biofile-segmentation/commit/ead1980303374eaebb6c625d148689dbb1dd2c40))
* **features:** add full 3D Zernike moments (Canterakis 1999) ([9ee8e41](https://github.com/AllenCell/biofile-segmentation/commit/9ee8e412540dd51051cd0ac4377049e1ce9fb8b0))
* **pipeline:** reorder headless stages to match GUI + add phenotype split support ([5901e7f](https://github.com/AllenCell/biofile-segmentation/commit/5901e7feb123b1011d613b5635e6bbc069835410))
* **pipeline:** reorder headless stages to match GUI + phenotype split support ([0b7c216](https://github.com/AllenCell/biofile-segmentation/commit/0b7c216e92d80131e80a2b840098edbaae3e3c2b))
* **ui:** add 3D Zernike mode selector and CSV parameter ([bb5a228](https://github.com/AllenCell/biofile-segmentation/commit/bb5a22877913de36dec9d672891fa98a7a5d01f2))
* **ui:** allow configuring preprocessing and segmentation without loaded data ([1fc23ab](https://github.com/AllenCell/biofile-segmentation/commit/1fc23ab0b2213d8af8f5495af75eeee44255de02))


### Fixed

* **api,tests:** validate cp_zernike_3d_mode and add missing test coverage ([33e0f31](https://github.com/AllenCell/biofile-segmentation/commit/33e0f31ab62d8b567d7c97f74b82a3028a84c140))
* **docker:** copy uv-managed Python to runtime stage ([b9790a7](https://github.com/AllenCell/biofile-segmentation/commit/b9790a764807a8e3e764baa31eda08ac3ae16a57))
* **docker:** resolve disk space exhaustion during GitHub Actions build ([89e9e41](https://github.com/AllenCell/biofile-segmentation/commit/89e9e41c55f9e28ccac8624d5c0402f88a97abaa))
* **docker:** upgrade CUDA base images to 13.2.0 ([46255a7](https://github.com/AllenCell/biofile-segmentation/commit/46255a7584f74941721b482332689b412bbba178))
* **docker:** use cuda 13.0.0 base images (13.0.1 tag does not exist) ([193b2be](https://github.com/AllenCell/biofile-segmentation/commit/193b2beab4201139ad85ac8d109a44047e2cf048))
* **docker:** use cudnn-runtime base image and fix import verification ([e5ee0ef](https://github.com/AllenCell/biofile-segmentation/commit/e5ee0efc27651658d66362cdd58acd54a54699ed))
* **docker:** use explicit venv python path for compileall ([aa7cdc2](https://github.com/AllenCell/biofile-segmentation/commit/aa7cdc284bd4559f87eea27b7543e6337abbc501))
* **features:** add pragma no cover to GPU-only debug logging paths ([42497d8](https://github.com/AllenCell/biofile-segmentation/commit/42497d8e43250f396ccda0b7573df72449984ef1))
* **features:** add tests, fix pd.to_numeric for pandas 2.3 compat ([a395e18](https://github.com/AllenCell/biofile-segmentation/commit/a395e18df6f091e3d23cd8dc3bbdff4ea6a997d1))
* **features:** add tests, fix pd.to_numeric for pandas 2.3 compat ([5414f67](https://github.com/AllenCell/biofile-segmentation/commit/5414f675ee47ac53b134fbc6b028245f8afb5d29))
* **features:** always free GPU memory pool after each CP timepoint ([fd9b729](https://github.com/AllenCell/biofile-segmentation/commit/fd9b7293b8154f41d4bbd749581efb04c29d454b))
* **features:** always free GPU memory pool after each CP timepoint ([ffb06d3](https://github.com/AllenCell/biofile-segmentation/commit/ffb06d37cb9b200ffe5f1f21692215417359ca00))
* **features:** eliminate DataFrame fragmentation warning in CP column copy ([e115380](https://github.com/AllenCell/biofile-segmentation/commit/e115380d1c42643da2f0c4a04902074d8141a778))
* **features:** forward cp_zernike_3d_mode to batch processor params ([d22d3f5](https://github.com/AllenCell/biofile-segmentation/commit/d22d3f516f6385eaf86520e6cf580ebb63311755))
* **features:** project 3D masks to 2D before zernike computation ([1916506](https://github.com/AllenCell/biofile-segmentation/commit/19165060192f909eb11dcf9cccc90c0f8a491372))
* **features:** resolve CI test failure and CodeRabbit review issues ([1a383b2](https://github.com/AllenCell/biofile-segmentation/commit/1a383b21c3cc2a752a35ea6b023bb59790d195b0))
* **features:** vectorized 3D zernike with multi-plane projections ([b667bf9](https://github.com/AllenCell/biofile-segmentation/commit/b667bf9ce2a1b6c441ca7dc4370177a3adcd88e8))
* **features:** Zernike 3D memory optimization, CP merge fixes, µm centroids ([d887b9a](https://github.com/AllenCell/biofile-segmentation/commit/d887b9a795a7cfc6608ce948049979049bdc156f))
* **features:** Zernike 3D memory optimization, CP merge fixes, µm centroids ([ce7ddb1](https://github.com/AllenCell/biofile-segmentation/commit/ce7ddb11a313142b29d991fbf7c898e506bb3d90))
* **install:** pin cuda-pathfinder>=1.5 to prevent CuPy crash on Linux ([f184389](https://github.com/AllenCell/biofile-segmentation/commit/f18438974ffe19a5365ea447994f7cdc38cb4f6a))
* **install:** redirect uv paths to install dir for group policy ([b33ff51](https://github.com/AllenCell/biofile-segmentation/commit/b33ff515a2723e74299a1363e21f8882905a92c3))
* **install:** redirect uv Python/cache dirs to install path for group policy ([3b3ab24](https://github.com/AllenCell/biofile-segmentation/commit/3b3ab24801ebee93ff2413756052da9e025ceee3))
* **install:** use uv to bootstrap pip instead of ensurepip ([0539574](https://github.com/AllenCell/biofile-segmentation/commit/05395746075e79f33472a6c59fae22f2b6cbb410))
* **install:** use uv to bootstrap pip instead of ensurepip ([483511f](https://github.com/AllenCell/biofile-segmentation/commit/483511fd16cc450c1babf6b2c351b744ee17d4b2))
* **segmentation:** support 2D datasets across all processing stages ([1b21898](https://github.com/AllenCell/biofile-segmentation/commit/1b21898a8d05a9ac845679fb689003dff9a6f824))
* **pipeline:** resolve coderabbit review issues ([3bfe887](https://github.com/AllenCell/biofile-segmentation/commit/3bfe8873bc7c4d55f72c2dc60c4f11b63910bb4e))
* **postprocess:** preserve folder hierarchy, complete artifact discovery, add manifest grouping ([e5cfcfa](https://github.com/AllenCell/biofile-segmentation/commit/e5cfcfadd37eb4502214aa22e86b608a46c23330))
* **postprocess:** preserve folder hierarchy, complete artifact discovery, add manifest grouping ([9a860bd](https://github.com/AllenCell/biofile-segmentation/commit/9a860bd152774b64a377cbff3dde43744964b185))
* **postprocess:** resolve CodeRabbit review issues for PR [#133](https://github.com/AllenCell/biofile-segmentation/issues/133) ([afc59ac](https://github.com/AllenCell/biofile-segmentation/commit/afc59acda57e2474203242b2792c8ffd8e5b69eb))
* **ui,features:** double scene load, DataFrame fragmentation, Zernike 3D mode ([5f3f660](https://github.com/AllenCell/biofile-segmentation/commit/5f3f6603ec202c04cda1d3594ea3f7cd1499b81c))
* **ui:** remove redundant cache clearing that caused double scene load ([bfd0c6f](https://github.com/AllenCell/biofile-segmentation/commit/bfd0c6f4a44220d6ff47b0a5f9728471c18cea10))
* **ui:** resolve CodeRabbit review issues for offline-config PR ([bdd17d7](https://github.com/AllenCell/biofile-segmentation/commit/bdd17d71c1627218abcce5a5b580a9016800a1cb))
* **ui:** restore widget sync logging to INFO level ([06a3e99](https://github.com/AllenCell/biofile-segmentation/commit/06a3e993f35645e939a396a5c55c0d91b03f7799))


### Documentation

* add Docker & Beaker guide, integrate Docker into release pipeline ([56c1ac7](https://github.com/AllenCell/biofile-segmentation/commit/56c1ac7456c4a33eff3256be88915299c289822c))
* add GHCR Docker image badge and link to README ([e83a54b](https://github.com/AllenCell/biofile-segmentation/commit/e83a54b1b77aa859b8c6cbc7918cf7f0e7a86f87))


### Testing

* **features:** add coverage for CuPy detection, GPU cleanup, merge keys ([4690c96](https://github.com/AllenCell/biofile-segmentation/commit/4690c9688e9d1a51ca1444d58b2e5d7223a7c480))
* **features:** add missing tests for codecov/patch coverage on PR [#135](https://github.com/AllenCell/biofile-segmentation/issues/135) ([47c3c39](https://github.com/AllenCell/biofile-segmentation/commit/47c3c394046cd3aec34e8174d9c440e9684a8376))


### CI/CD

* remove redundant push-to-main test trigger ([0e6f04b](https://github.com/AllenCell/biofile-segmentation/commit/0e6f04b14a9a89df584f78355cc22c5fca1cdb15))

## [2.1.5](https://github.com/AllenCell/biofile-segmentation/compare/v2.1.4...v2.1.5) (2026-04-08)


### Fixed

* **features,ui:** resolve CodeRabbit review issues and improve test coverage ([1266880](https://github.com/AllenCell/biofile-segmentation/commit/1266880cad83607af4e9193538865e66f4bbfd21))
* **features:** add _um2 and _unitless suffixes to CP surface area and sphericity columns ([92f45df](https://github.com/AllenCell/biofile-segmentation/commit/92f45df0ea50e7c80030826c856cebf5f09f215f))
* **features:** add _voxel suffix to CP columns that are in voxel units ([dc8e499](https://github.com/AllenCell/biofile-segmentation/commit/dc8e499fe1c2ba8befd8fdbaeb945d361562a5ae))
* **features:** add scene names to CP timing labels, fix DataFrame fragmentation ([2a784f7](https://github.com/AllenCell/biofile-segmentation/commit/2a784f7e41c369661f5b1e6cb4291dfa83b187e5))
* **features:** add scene names to CP timing labels, fix DataFrame fragmentation warnings ([a9d515c](https://github.com/AllenCell/biofile-segmentation/commit/a9d515c3d4ef871bcfa1cd338af681d8c96a4a99))
* **features:** fix lint B007 unused loop var, fix lexicographic sort on object_id ([d732541](https://github.com/AllenCell/biofile-segmentation/commit/d732541ed7c060b75bb56a9076b6e6c07507ec08))
* **io:** use distance-based scene clustering instead of rounding, add metadata cache debug logging ([8270c6f](https://github.com/AllenCell/biofile-segmentation/commit/8270c6feeabadc15efc44d0e86ba95f0952f5b8e))
* **ui:** enable widget sync logging for ALL parameters, not just segmentation ([e380790](https://github.com/AllenCell/biofile-segmentation/commit/e3807902aa0cf3d3ed71eb9d9e17c707b1241873))
* **ui:** prevent double metadata extraction on initial CSV file load ([5f6b588](https://github.com/AllenCell/biofile-segmentation/commit/5f6b588d9d4b3d7bf9949fcc9fe0054ef061fc17))
* **ui:** restore raw value in ON_CHANGE debug log, keep debug level ([c9bf961](https://github.com/AllenCell/biofile-segmentation/commit/c9bf9611a75de950fa95143192b163095bb44eb9))


### Performance

* **features:** GPU-accelerate relabel_masks and optimize zernike computation ([fdbeee2](https://github.com/AllenCell/biofile-segmentation/commit/fdbeee23fc943890e35d1d8dbc79faa48edb508b))


### Testing

* **features:** add tests to cover Codecov missing lines ([0ddfb3c](https://github.com/AllenCell/biofile-segmentation/commit/0ddfb3cb769aed3c9e9202886ec3248a13d082bb))


### CI/CD

* add -x fail-fast flag to Windows test runner ([0310a4e](https://github.com/AllenCell/biofile-segmentation/commit/0310a4ee912cca9a52f17a7fd573e9c649c8f167))

## [2.1.4](https://github.com/AllenCell/biofile-segmentation/compare/v2.1.3...v2.1.4) (2026-04-07)


### Fixed

* **features:** address CodeRabbit review issues ([b25def1](https://github.com/AllenCell/biofile-segmentation/commit/b25def196eb46e6325c15c0961cc0d951aabc491))
* **features:** fix per-channel TIFF loading and bioio warnings ([38e7718](https://github.com/AllenCell/biofile-segmentation/commit/38e77184b61be1f2ed23901f8dd05faf4f127a4c))
* **features:** fix per-channel TIFF loading in GPU feature extraction ([a5f0b48](https://github.com/AllenCell/biofile-segmentation/commit/a5f0b4807ad284117db122246b9bbddc64570d85))


### Performance

* **ui:** cache BR median images to disk and batch ND2 preview reads ([72321f7](https://github.com/AllenCell/biofile-segmentation/commit/72321f75acdb436636ee58e0451b6a9abafd9f3b))

## [2.1.3](https://github.com/AllenCell/biofile-segmentation/compare/v2.1.2...v2.1.3) (2026-04-07)


### Fixed

* **docs:** fix broken installer download links in README ([57dddaa](https://github.com/AllenCell/biofile-segmentation/commit/57dddaa8ad160a7badf33893e77d5d95e8287f26))
* **docs:** fix broken installer download links in README ([2b4cb56](https://github.com/AllenCell/biofile-segmentation/commit/2b4cb563f72a49765e10eb9b19664c8137a5248c))

## [2.1.2](https://github.com/AllenCell/biofile-segmentation/compare/v2.1.1...v2.1.2) (2026-04-07)


### Fixed

* **docs:** auto-update versioned installer download links ([7799d76](https://github.com/AllenCell/biofile-segmentation/commit/7799d7616d3091d3a1cae2de24cafc87cb7b22ff))
* **docs:** auto-update versioned installer links via release-please ([f5405be](https://github.com/AllenCell/biofile-segmentation/commit/f5405be2b3747e9510e5f1e1430b2f050e02dee2))
* **docs:** move release-please markers inside table cells ([2293256](https://github.com/AllenCell/biofile-segmentation/commit/22932560b10c6778fe54604d66e7944f72095cf1))

## [2.1.1](https://github.com/AllenCell/biofile-segmentation/compare/v2.1.0...v2.1.1) (2026-04-07)


### Fixed

* **io:** filter phantom ND2 scenes not acquired during imaging ([9a0e34a](https://github.com/AllenCell/biofile-segmentation/commit/9a0e34a89f5e1c18fe064ef71db2d4e2e4d1c2c9))
* **io:** filter phantom ND2 scenes not acquired during imaging ([79341d9](https://github.com/AllenCell/biofile-segmentation/commit/79341d9ecea41003b009f0305e4c534eae847c11))
* **io:** use continue instead of break for non-contiguous scene filtering ([9419f26](https://github.com/AllenCell/biofile-segmentation/commit/9419f2605cffcbb2ed581d6c124a4e5a8a3615fc))


### Testing

* **io:** add test for partial NaN scene chunk positions ([647e3ff](https://github.com/AllenCell/biofile-segmentation/commit/647e3ff9656ca0cf1d75742c68fb1aee95b37565))


### CI/CD

* **release:** include version in installer filenames ([0771578](https://github.com/AllenCell/biofile-segmentation/commit/0771578bfc4996e6f0b30c00c43da1b57df70c5a))
* **release:** include version in installer filenames ([0c4d745](https://github.com/AllenCell/biofile-segmentation/commit/0c4d745a0b66c071ea5378915dc23c14eb9bc501))

## [2.1.0](https://github.com/AllenCell/biofile-segmentation/compare/v2.0.0...v2.1.0) (2026-04-07)


### Added

* Add cell classification pipeline with predictions viewer and multi-scene support ([faa55e7](https://github.com/AllenCell/biofile-segmentation/commit/faa55e72edf563121bda19024fe6e1f451b8d928))
* Add Classification tab to Streamlit GUI and enhance Napari widgets ([302425f](https://github.com/AllenCell/biofile-segmentation/commit/302425f150f5752af192c00b1be18c0c06d68f6d))
* Add comprehensive GPU optimizations for real-time classification ([1aafcf9](https://github.com/AllenCell/biofile-segmentation/commit/1aafcf9ea5771c17a0d00d84fa31ca486d24c385))
* Add GPU-accelerated classification and napari annotation system ([c44d53e](https://github.com/AllenCell/biofile-segmentation/commit/c44d53e3c3322a0c1497ce4bf5317b8a70fea429))
* Add postprocess sub-options for network copy and manifest generation ([#20](https://github.com/AllenCell/biofile-segmentation/issues/20)) ([3f5e68d](https://github.com/AllenCell/biofile-segmentation/commit/3f5e68d25698e5da032d83a8cd484f9d7981eb9b))
* Add Postprocessing module with OME-Zarr conversion and manifest generation ([#18](https://github.com/AllenCell/biofile-segmentation/issues/18)) ([a56b6ec](https://github.com/AllenCell/biofile-segmentation/commit/a56b6ec6f7f4d88a85cf533a61fa635d2cca1987))
* Add Save Pipeline Settings button for CLI mode consistency ([e225a67](https://github.com/AllenCell/biofile-segmentation/commit/e225a67acc85a170aa90f19cd01bbe7f7e7656d0))
* Add support for segmentation masks in feature extraction compartments ([3c45ef1](https://github.com/AllenCell/biofile-segmentation/commit/3c45ef18e1a8179d25394b64e325b448c69e27bb))
* BFS2 pipeline overhaul - TensorRT optimization, multi-GPU scheduling, performance tracking ([#52](https://github.com/AllenCell/biofile-segmentation/issues/52)) ([2a77476](https://github.com/AllenCell/biofile-segmentation/commit/2a77476795f4197bc1ba44c389b9e1a794fae102))
* **cli:** complete CLI headless mode with postprocessing and classification support ([#76](https://github.com/AllenCell/biofile-segmentation/issues/76)) ([003292b](https://github.com/AllenCell/biofile-segmentation/commit/003292b52cf0c11f510d193d3f3d78e77054cd1e))
* Flexible masks and classification-before-track pipeline ([e198f86](https://github.com/AllenCell/biofile-segmentation/commit/e198f86691235b35f4b18476c7a251d3544eef67))
* **installer:** add standalone installer builder for Windows and Linux ([#80](https://github.com/AllenCell/biofile-segmentation/issues/80)) ([e5721ea](https://github.com/AllenCell/biofile-segmentation/commit/e5721eaadf7cd4ad880179bcb592ebec65236149))
* Integrate CellProfiler measurements and fix Napari visualization ([#15](https://github.com/AllenCell/biofile-segmentation/issues/15)) ([83f28e8](https://github.com/AllenCell/biofile-segmentation/commit/83f28e827462e594c52f3cca73c42d6369c127e3))
* Integrate GPU features, sklearn classification, and reorder pipeline ([77ca329](https://github.com/AllenCell/biofile-segmentation/commit/77ca329c9862cd303638ed88537faf4171fa692d))
* **nd2-fsspec-pr:** add file_list optimization and full metadata extraction ([aaebc62](https://github.com/AllenCell/biofile-segmentation/commit/aaebc62209281c27d978d2c96d96d369ef59a71f))
* **omezarr:** configurable GPU batch size widget with full passthrough ([787e5f3](https://github.com/AllenCell/biofile-segmentation/commit/787e5f3ad36252fc10169910a04d3a00019fd83b))
* **postprocessing:** unique napari layer names, NGFF v0.5, troubleshooting docs ([acf89b5](https://github.com/AllenCell/biofile-segmentation/commit/acf89b5881d47fe38174a9a4ebbe14b3258d092c))
* **preprocessing:** add early exit checks for skip_if_exists and increase max_gain limit ([21a4bf3](https://github.com/AllenCell/biofile-segmentation/commit/21a4bf3a1d811d48b6a29ece8d1ed38bbb24e2d8))
* **preprocessing:** add SensorQC folder, column profiles, and worker settings ([f5d739b](https://github.com/AllenCell/biofile-segmentation/commit/f5d739b55bd120d7fa77ef98924beabff9867f73))
* **preprocessing:** label-free prediction pipeline ([#85](https://github.com/AllenCell/biofile-segmentation/issues/85)) ([7b493f0](https://github.com/AllenCell/biofile-segmentation/commit/7b493f0a0e9965deeb2310637ef159811a9dc779))
* **preprocessing:** per-scene BR QC outputs and parallel_scenes slider ([6d218cd](https://github.com/AllenCell/biofile-segmentation/commit/6d218cdac2fdba96340c2d1b840a58c78c0dea1c))
* S3/CZI/ND2 metadata improvements, remote file support, and BR optimizations ([#41](https://github.com/AllenCell/biofile-segmentation/issues/41)) ([f615d70](https://github.com/AllenCell/biofile-segmentation/commit/f615d706b68998a1397cb6d04ddf6911a5417002))
* **tracking,postprocessing:** add centroid columns to tracking CSV and improve OME-Zarr/napari ([304bea6](https://github.com/AllenCell/biofile-segmentation/commit/304bea6c7e66fdab33ea0bdfc097ab0b422a984f))
* **tracking:** add volume_um3 to Nucleus, min_volume_um3 pre-tracking filter ([41fa755](https://github.com/AllenCell/biofile-segmentation/commit/41fa755db284e086c11110ca23759e414cf9bbff))
* **tracking:** merge detection threshold, debug masks, mitosis detection, performance_reports fix ([5f1a9cc](https://github.com/AllenCell/biofile-segmentation/commit/5f1a9ccf23a76ac354f1f916a409ff0f95017277))
* **tracking:** mitosis linkage error fixes — volume gates, cleanup, tighter defaults ([fa996cd](https://github.com/AllenCell/biofile-segmentation/commit/fa996cdd6b4e3131a708b24edb0ea82e844a8441))
* **visualization:** lineage tree widget, track filter improvements, arboretum fixes ([6c4e5d6](https://github.com/AllenCell/biofile-segmentation/commit/6c4e5d616cb93d5cda3b2d3a6092a19294ff92f5))


### Fixed

* Add debug logging and float32 conversion for CP measurements ([039f129](https://github.com/AllenCell/biofile-segmentation/commit/039f129361f49838fd97c053a7c8b18d691a0e70))
* Add scikit-learn as required dependency for classification module ([f338754](https://github.com/AllenCell/biofile-segmentation/commit/f33875447688e4718835d59b5001d087a4e859e7))
* Add scikit-learn to CI requirements for classification module ([c57b62f](https://github.com/AllenCell/biofile-segmentation/commit/c57b62f69630fbdbf0c991dd083d795600bfd191))
* Add stacklevel to warnings.warn calls ([f9ee972](https://github.com/AllenCell/biofile-segmentation/commit/f9ee9726390df16a9cd81356e2aedc0816cd91fd))
* Add support for segmentation masks (cp_masks) in napari viewer ([52a9fba](https://github.com/AllenCell/biofile-segmentation/commit/52a9fba7078c57c1b59d8a193e04014fe3ced5ce))
* Add voxel size metadata fallback to postprocessing defaults ([01e6b33](https://github.com/AllenCell/biofile-segmentation/commit/01e6b3333b28a6b23bba839f86241b8453be3bd3))
* Address all ruff linter errors from PR [#27](https://github.com/AllenCell/biofile-segmentation/issues/27) ([8222649](https://github.com/AllenCell/biofile-segmentation/commit/8222649f89ccab892f5913df6460b42ea6f76275))
* address CodeRabbit review issues ([5fa1be9](https://github.com/AllenCell/biofile-segmentation/commit/5fa1be965fbd61a4f7cc5511e97f1bd1c4cfe718))
* Address CodeRabbit review issues ([14f6b4f](https://github.com/AllenCell/biofile-segmentation/commit/14f6b4fadeabd1247b0c87c5685e2081a689074d))
* Address CodeRabbit review issues from PR [#36](https://github.com/AllenCell/biofile-segmentation/issues/36) ([8a63d42](https://github.com/AllenCell/biofile-segmentation/commit/8a63d426e8a514a56b032c4686200ad86f90df0b))
* Address CodeRabbit review issues in PR [#27](https://github.com/AllenCell/biofile-segmentation/issues/27) ([35f3b5b](https://github.com/AllenCell/biofile-segmentation/commit/35f3b5bd843e0e66435d874af95ab790e0b5816e))
* Address critical mypy type checking errors ([b5bd9d4](https://github.com/AllenCell/biofile-segmentation/commit/b5bd9d41cf446dc242eef4671478bacb25a041f3))
* Address linting errors (ruff) across BFS.py and napari_widgets.py ([f6eaec8](https://github.com/AllenCell/biofile-segmentation/commit/f6eaec8a35c7b29f1ec3041bf3242b1924f62740))
* Address PR review issues and consolidate metadata parameters ([cb3a1a2](https://github.com/AllenCell/biofile-segmentation/commit/cb3a1a2bdf3ffdb057bdf1789f2c02c510a40446))
* address remaining CodeRabbit PR [#41](https://github.com/AllenCell/biofile-segmentation/issues/41) review issues ([#42](https://github.com/AllenCell/biofile-segmentation/issues/42)) ([10ba424](https://github.com/AllenCell/biofile-segmentation/commit/10ba424d327e047c56aa46a14fa68ac16fdc0bca))
* Address remaining CodeRabbit review issues ([1290ae7](https://github.com/AllenCell/biofile-segmentation/commit/1290ae7d08adb71f3df20a6b021d21ad321bfa7d))
* CI improvements and dependency updates ([#32](https://github.com/AllenCell/biofile-segmentation/issues/32)) ([0774812](https://github.com/AllenCell/biofile-segmentation/commit/07748122019f82eebc7c06aa6cbe04839c9bb775))
* **ci:** add checkout step to Claude Code Action workflow ([#48](https://github.com/AllenCell/biofile-segmentation/issues/48)) ([b4aa4da](https://github.com/AllenCell/biofile-segmentation/commit/b4aa4daf6741fec16aa8cef10d332f22de2175eb))
* **ci:** add opencv-python-headless to CI dependencies ([#44](https://github.com/AllenCell/biofile-segmentation/issues/44)) ([088ba51](https://github.com/AllenCell/biofile-segmentation/commit/088ba51758bf7619142d0d231553966462d94edf))
* **ci:** restore github_token to Claude Action workflow ([#49](https://github.com/AllenCell/biofile-segmentation/issues/49)) ([3a0c7ab](https://github.com/AllenCell/biofile-segmentation/commit/3a0c7ab4a224e9fd5f3386280d16d995259df280))
* **ci:** sync environment files with pyproject.toml ([45115ce](https://github.com/AllenCell/biofile-segmentation/commit/45115ce690f5089a8d379212824811f6e952c9de))
* **ci:** update CSV default for track_max_z_step and fix unused imports ([8a92040](https://github.com/AllenCell/biofile-segmentation/commit/8a92040d5f7371f112f797bc0648b2661d9ee78f))
* **ci:** use claude_code_oauth_token instead of missing anthropic_api_key ([#50](https://github.com/AllenCell/biofile-segmentation/issues/50)) ([65fa41d](https://github.com/AllenCell/biofile-segmentation/commit/65fa41d2a434f76f042ac151c07b9c04a67393e3))
* Comprehensive test fixes for CI ([#13](https://github.com/AllenCell/biofile-segmentation/issues/13)) ([8b51a48](https://github.com/AllenCell/biofile-segmentation/commit/8b51a48a3cb9c62c8ff3f9d73bc0d663979627c3))
* **docs:** fix broken documentation links in README ([#83](https://github.com/AllenCell/biofile-segmentation/issues/83)) ([0af72bb](https://github.com/AllenCell/biofile-segmentation/commit/0af72bb1f56c3c9cfe3f4d29133aa65a1f50f365))
* **features,tracking:** convert centroid and bbox coordinates from voxel to µm units ([1b14280](https://github.com/AllenCell/biofile-segmentation/commit/1b1428011d75e574d28d6db114abb8d9be741af8))
* **features,tracking:** convert centroid and bbox from voxel to µm units ([6636726](https://github.com/AllenCell/biofile-segmentation/commit/6636726d09a89f41b984501e6c0cd86d4cdc1a5b))
* Initialize is_tracked_masks before channel processing loop ([3eff573](https://github.com/AllenCell/biofile-segmentation/commit/3eff57342f6e66a9a08ce766f2c2b9f07047d49a))
* **installer:** add group policy fallback for uv-managed Python ([#106](https://github.com/AllenCell/biofile-segmentation/issues/106)) ([a24a058](https://github.com/AllenCell/biofile-segmentation/commit/a24a05879206cda292bbd52a84bb94a332a8fd7a))
* **io:** correct ND2 eType codes for loop type detection ([ff920ad](https://github.com/AllenCell/biofile-segmentation/commit/ff920ad72fa039a05718cfbd89e1638e858a7bea))
* **io:** correct ND2 eType codes for loop type detection ([d0c5623](https://github.com/AllenCell/biofile-segmentation/commit/d0c5623ff83481b6e81f5b6b2d817916ea23cab1))
* **io:** parse ND2 timepoints/Z for single-scene files ([51cf1ed](https://github.com/AllenCell/biofile-segmentation/commit/51cf1ed2dfbcf9bbd12e9b4d6bcdcf688cd6011e))
* **io:** parse ND2 timepoints/Z for single-scene files ([c2a7d83](https://github.com/AllenCell/biofile-segmentation/commit/c2a7d83aff3f86155c691e43249a2c081bc1dcf4))
* **io:** trust XYPosLoop scene count over sequence_count validation ([eeb8d90](https://github.com/AllenCell/biofile-segmentation/commit/eeb8d9052ef461308b56f53d650bce9aaab20e0f))
* **lint:** resolve 5 ruff errors breaking CI ([80ef44d](https://github.com/AllenCell/biofile-segmentation/commit/80ef44db301f61879b8ace14769005d254d74a43))
* Normalize image and relabel mask for cp_measure compatibility ([a589c23](https://github.com/AllenCell/biofile-segmentation/commit/a589c23cd075b6c60cd5ec3baa7e2e7f99c54c54))
* normalize line endings to LF ([d5ee0ef](https://github.com/AllenCell/biofile-segmentation/commit/d5ee0ef7addbf189d8382350f1ede36be8863f1d))
* **nvcomp:** log actual error message on batch encode failure ([2838dca](https://github.com/AllenCell/biofile-segmentation/commit/2838dca3746f544effb818eb5d2271958ee61bc2))
* **omezarr:** free GPU memory before compression, reduce batch size ([0fe4d0b](https://github.com/AllenCell/biofile-segmentation/commit/0fe4d0bf56df29ff2a7bd96c577b366fb252f82a))
* **omezarr:** pass all GPU device IDs to multi-worker position converter ([1afe289](https://github.com/AllenCell/biofile-segmentation/commit/1afe289d68710c840421727ba6c40a7f41e18ba7))
* **omezarr:** streaming read-compress-write pipeline to prevent OOM ([e00ff5e](https://github.com/AllenCell/biofile-segmentation/commit/e00ff5e647efc3b0c667617cf3c4d5ee564dc5ad))
* **omezarr:** switch ProcessPoolExecutor to ThreadPoolExecutor ([f56c880](https://github.com/AllenCell/biofile-segmentation/commit/f56c8801cfc5fdce67bf75c8515ae6687b6573fb))
* Only load track layer for tracked masks, not segmentation masks ([b98b353](https://github.com/AllenCell/biofile-segmentation/commit/b98b3537145ebd36351df865d35fbdbcf4434417))
* Optimize CI to reduce disk space usage and fix caching ([#30](https://github.com/AllenCell/biofile-segmentation/issues/30)) ([e763916](https://github.com/AllenCell/biofile-segmentation/commit/e7639161c13b5050c9d4ccda7c3f5a1919f3f8f7))
* pass black_reference_path through orchestrator pipeline ([3d1fb6e](https://github.com/AllenCell/biofile-segmentation/commit/3d1fb6e3175e04c45eb3b38593bb79eeffbc23fb))
* **postprocessing:** add Zarr v3 chunk key paths and ZstdCodec for v3 compatibility ([82dd139](https://github.com/AllenCell/biofile-segmentation/commit/82dd1392859fb91e27229957d401ff95b0d923e9))
* **postprocessing:** persist all widget state to CSV and fix nvme chunk reshape ([fa7289e](https://github.com/AllenCell/biofile-segmentation/commit/fa7289e52f90ddaba08c493a605ca7243607cc48))
* **postprocessing:** revert NGFF version to 0.4 (v0.5 requires Zarr v3) ([1ea5d29](https://github.com/AllenCell/biofile-segmentation/commit/1ea5d2901f24b5833b2867d4d875076f04c7a997))
* **preprocessing:** handle BR image size mismatch by center-cropping ([5941db0](https://github.com/AllenCell/biofile-segmentation/commit/5941db0c2e00af5c73cf07b4801d75c65e746247))
* **preprocessing:** improve BR multi-channel extraction and add debug logging ([11eb765](https://github.com/AllenCell/biofile-segmentation/commit/11eb765ddf92b148bdda7250401ba832ad4c2247))
* **preprocessing:** match BR channels by name instead of index ([6eb2f0d](https://github.com/AllenCell/biofile-segmentation/commit/6eb2f0d6fb25062d288504cf9943113ffe821635))
* **preprocessing:** remove redundant get_state import causing UnboundLocalError ([1002776](https://github.com/AllenCell/biofile-segmentation/commit/10027764897d28b70423f9a37f281ed4c192aa4c))
* **preprocessing:** use BR path from Load Data page for black reference subtraction ([8ce4833](https://github.com/AllenCell/biofile-segmentation/commit/8ce4833e8ffd3ee5be52e30c2f39b9b08010137a))
* read br_path from CSV row and restore on load ([b96008e](https://github.com/AllenCell/biofile-segmentation/commit/b96008ea9fab26edbad66873040359f6be464a4e))
* Resolve all ruff linter errors and update Python target to 3.12 ([#17](https://github.com/AllenCell/biofile-segmentation/issues/17)) ([da12450](https://github.com/AllenCell/biofile-segmentation/commit/da1245078845bed2cc965dbf00ad149af6e43f77))
* Resolve linting errors and reorder GUI tabs to match pipeline execution ([88b138a](https://github.com/AllenCell/biofile-segmentation/commit/88b138a2697896ad76d08089fc1052a35e27c14e))
* Resolve ruff lint errors across codebase ([7dd2921](https://github.com/AllenCell/biofile-segmentation/commit/7dd292166a44831573e0e8375915e4dd7287201d))
* Resolve ruff linter errors in postprocessing and visualization modules ([#25](https://github.com/AllenCell/biofile-segmentation/issues/25)) ([00b41e1](https://github.com/AllenCell/biofile-segmentation/commit/00b41e1ebf64a712cbdc6710f8ca631233f4eb4a))
* **segmentation,features:** dual-GPU parallel processing, thread safety, log restructuring ([f0ccb33](https://github.com/AllenCell/biofile-segmentation/commit/f0ccb33b1ae5e831d0ad2fc5290b7e525c4237f9))
* **segmentation:** assign nuclei to primary cell in nuclei_by_cell_expand mode ([8af9ac8](https://github.com/AllenCell/biofile-segmentation/commit/8af9ac8561f242c686b7acb94da2420ee5c4b8bf))
* **segmentation:** disable filters by default, fix composite TIF corruption ([2ac49a0](https://github.com/AllenCell/biofile-segmentation/commit/2ac49a0047f283d7683fcf75e3a73a2e794ea4fd))
* Support mask files without channel suffix in napari viewer ([719cdf2](https://github.com/AllenCell/biofile-segmentation/commit/719cdf229fbd372ae934580a3a1d810dba774309))
* **test:** add show_lineage to MockWidget, fix E741 ambiguous variable in napari_viewer ([3f4ca14](https://github.com/AllenCell/biofile-segmentation/commit/3f4ca1438520e7e58e646ce8969d81d932affd11))
* **test:** correct zarr store mock to return None path instead of MagicMock repr ([a7820dd](https://github.com/AllenCell/biofile-segmentation/commit/a7820dd302f74f7c112c09ec774850d28e6f8bcc))
* **tests:** update BR batch tests to include required br_path column ([da7a087](https://github.com/AllenCell/biofile-segmentation/commit/da7a0871612f117a347730b232dfa780db8180eb))
* **tracking:** GPU solver fallback, max_z_step in µm, plausibility gate fix ([786b0c7](https://github.com/AllenCell/biofile-segmentation/commit/786b0c7e3b08ffa8b94f2334f7b549a40c4333de))
* **tracking:** GPU solver fallback, mitosis linkage, volume gates, dual-GPU features ([3802c4a](https://github.com/AllenCell/biofile-segmentation/commit/3802c4a5152e13bcb12ce61e9afd380a6f65d965))
* **tracking:** GPU solver fallback, mitosis linkage, volume gates, dual-GPU features ([#107](https://github.com/AllenCell/biofile-segmentation/issues/107)) ([3802c4a](https://github.com/AllenCell/biofile-segmentation/commit/3802c4a5152e13bcb12ce61e9afd380a6f65d965))
* **tracking:** improve debug mask generation, orchestrator logging ([fca0ec6](https://github.com/AllenCell/biofile-segmentation/commit/fca0ec662cf9634c4ff082e1966d599737b7217a))
* **tracking:** print volume in µm³ units in console logs ([8a7da78](https://github.com/AllenCell/biofile-segmentation/commit/8a7da78d9875a12a1ef0c36e5da7613d114a5e98))
* **ui:** correct CZI scene index resolution and scene naming ([08fd378](https://github.com/AllenCell/biofile-segmentation/commit/08fd378d6a8e1cff465ffbd097b44e9686fabf12))
* **ui:** normalize and clamp preview_z to [0, max_z] defensively ([1f504f2](https://github.com/AllenCell/biofile-segmentation/commit/1f504f2e430e1b536c09f3bca12eef8980b051cf))
* **ui:** prevent multiselect widgets from reverting user selections ([730b025](https://github.com/AllenCell/biofile-segmentation/commit/730b025e2d2e28cfefd70a10fff57cfdd8343dbb))
* **ui:** prevent Save & Mark Complete from clobbering input_mode in CSV mode ([26038f0](https://github.com/AllenCell/biofile-segmentation/commit/26038f075d93fc8acc0d74fc021a5d7ea25d7873))
* **ui:** prevent Z-slice widget from resetting on Enter ([22959fa](https://github.com/AllenCell/biofile-segmentation/commit/22959fa9e8d367c72c1530be632e37265d623e7f))
* **ui:** restore BR path system and state persistence ([04c484a](https://github.com/AllenCell/biofile-segmentation/commit/04c484a6ead75e7104774ff38488a91240db6777))
* **ui:** save BR path to CSV when updated ([c364a81](https://github.com/AllenCell/biofile-segmentation/commit/c364a811b42afd8c436c50bb31170aaaf29df307))
* Update cupy-cuda13x version constraint to &gt;=13.0.0 ([19c8051](https://github.com/AllenCell/biofile-segmentation/commit/19c8051da57a420514cdf7435f249986cd3b990e))
* use BR file directly when path is a file, not a directory ([5e4255b](https://github.com/AllenCell/biofile-segmentation/commit/5e4255b8d0c0e21c32a6dfc9e9347d9ff20a3209))
* Use correct layer name suffix based on mask type ([e7c3499](https://github.com/AllenCell/biofile-segmentation/commit/e7c34995ace607bec68901dbd601bffb0a26dc50))
* Use current dropdown selection for feat_input_source and detect scenes in preprocessing dirs ([219783f](https://github.com/AllenCell/biofile-segmentation/commit/219783f48e8850f010f96179f8abfcd5fc1cd505))
* Use metadata voxel size parameter names as fallback ([bd03a97](https://github.com/AllenCell/biofile-segmentation/commit/bd03a972786bda65a1c9f11542c5087d4f09e981))


### Performance

* **omezarr:** parallel writer threads to saturate NVMe write bandwidth ([18e5642](https://github.com/AllenCell/biofile-segmentation/commit/18e5642173a86933a654620bd7e7de3a2b116ea5))
* **preprocessing:** add BR image caching and reduce compression overhead ([bd2e62a](https://github.com/AllenCell/biofile-segmentation/commit/bd2e62aea291e6ac4b06f06bbc02780a9495e65b))
* **preprocessing:** merge BR cropping fix from fix/s3-czi-nd2-metadata ([ab42ef7](https://github.com/AllenCell/biofile-segmentation/commit/ab42ef7b7b0e73833b483eeb96030392cccbf84e))
* **preprocessing:** use contiguous TIFF writes for faster I/O ([6d4597f](https://github.com/AllenCell/biofile-segmentation/commit/6d4597f4f671fcade634ae883470e02479b5e94d))
* skip metadata load when outputs already exist ([1e9bf75](https://github.com/AllenCell/biofile-segmentation/commit/1e9bf750e3143c7d5c5726ef8c4c52ee9a8488cb))


### Documentation

* backfill changelog, update test counts, add release-please automation ([eb25cbb](https://github.com/AllenCell/biofile-segmentation/commit/eb25cbb851436f9f252bce9e39a0350c901d30c8))
* backfill changelog, update test counts, add release-please automation ([da744d1](https://github.com/AllenCell/biofile-segmentation/commit/da744d19c35b5e140c85131015135a20787a0dc0))
* fix broken API examples, add missing parameter sections, update outdated docs ([#103](https://github.com/AllenCell/biofile-segmentation/issues/103)) ([a71bca8](https://github.com/AllenCell/biofile-segmentation/commit/a71bca8655171194ea33abc4952d818d171bc1d0))
* **nd2-fsspec-pr:** add sample file_list.json example ([afc97ed](https://github.com/AllenCell/biofile-segmentation/commit/afc97ed38c4b3b879ee090f097028310a0810f47))
* **nd2-fsspec-pr:** update README with new features ([91df106](https://github.com/AllenCell/biofile-segmentation/commit/91df1060f7581a7839e4373788e25e9d0f3762a5))
* reconcile test category tables with actual counts ([9ccceb8](https://github.com/AllenCell/biofile-segmentation/commit/9ccceb8d483dcb09d840332d40d0c2843c2ab044))
* simplify README install section, promote standalone installer ([#92](https://github.com/AllenCell/biofile-segmentation/issues/92)) ([922ad3b](https://github.com/AllenCell/biofile-segmentation/commit/922ad3b7bc2b0f60570a8fc6d460f6cd9784b618))


### Testing

* **coverage:** add gpu_centroid_um test + exclude remote_file_utils from codecov ([e9d10cc](https://github.com/AllenCell/biofile-segmentation/commit/e9d10cc0d005bd07d03368eeb311f85c1efc6d34))
* **coverage:** add tests for hash helpers, compartment label, iou matching to push patch coverage above 50% ([d366439](https://github.com/AllenCell/biofile-segmentation/commit/d366439989ec2cede043af4d900a52c86740f5ba))
* **coverage:** add tests to push patch coverage above 50% ([9491a1d](https://github.com/AllenCell/biofile-segmentation/commit/9491a1da31b8a1d47a065ea5a106b32f4e573fca))
* **coverage:** add unit tests for run_logger, timer, cellpose_wrapper, measurement_pipeline ([139a494](https://github.com/AllenCell/biofile-segmentation/commit/139a494755ba56cab9056b45e7371877c42b6789))
* **coverage:** add unit tests to push patch coverage above 50% ([5d659af](https://github.com/AllenCell/biofile-segmentation/commit/5d659afa636434795d575421f3fc8e8f0d6864b7))
* **io:** add unit tests for _parse_loop_info_json, _parse_time_interval, _rebuild_scene_lists, _parse_multipoint_names ([3f476be](https://github.com/AllenCell/biofile-segmentation/commit/3f476bedd3610837ce1e0ab145ed8bb7bf4794e4))
* **io:** add unit tests for get_nd2_metadata_remote to improve patch coverage ([abf1de3](https://github.com/AllenCell/biofile-segmentation/commit/abf1de3518ef39c25a6ac9237764b7984f254646))
* **io:** add unit tests to improve patch coverage for ND2 metadata parsers ([37cfec0](https://github.com/AllenCell/biofile-segmentation/commit/37cfec00855a820550f78bc51bfab57c896fe5be))
* **io:** call actual _parse_experiment_loops instead of duplicating logic ([e217947](https://github.com/AllenCell/biofile-segmentation/commit/e217947a14c5a312225ac034de54c09f39cc8847))
* **omezarr:** fix zarr_format mock to be int not MagicMock ([ebf2944](https://github.com/AllenCell/biofile-segmentation/commit/ebf29449093b0fa96076c52e2c60d6cfe04d243c))


### CI/CD

* **installer:** run sync_deps.py before building installers ([285d5a9](https://github.com/AllenCell/biofile-segmentation/commit/285d5a9888ed800713d19183fe91d7033709a4d7))
* **release:** chain release-please into automated installer builds ([6fa6eb1](https://github.com/AllenCell/biofile-segmentation/commit/6fa6eb1aea30f3601ded4264a033ab704743d371))
* **release:** chain release-please into installer builds via workflow_call ([04b1f65](https://github.com/AllenCell/biofile-segmentation/commit/04b1f659c37f04087b3cd6aad45eabfce46c2f25))

## [Unreleased]

### Breaking Changes

#### Predictions CSV Column Rename: `track_id` → `object_id`

**Affected files:** `bfs2/classification/batch_classifier.py`

The `BatchClassifier.predict()` method now outputs predictions with a generic `object_id` column instead of `track_id`. This change improves consistency when working with both tracked and non-tracked data.

**Before (v2.0.0):**
```csv
scene_id,track_id,timepoint,predicted_class,confidence
pos_001,1,0,mitotic,0.95
pos_001,2,0,interphase,0.87
```

**After (v2.1.0):**
```csv
scene_id,object_id,timepoint,predicted_class,confidence
pos_001,1,0,mitotic,0.95
pos_001,2,0,interphase,0.87
```

**Migration:**

If your downstream scripts or tools expect `track_id`, update them to use `object_id`:

```python
# Before
track_ids = predictions_df["track_id"]

# After
object_ids = predictions_df["object_id"]

# Or for backward compatibility:
id_col = "object_id" if "object_id" in df.columns else "track_id"
ids = df[id_col]
```

**Note:** The original ID column source is preserved in DataFrame attrs:
```python
# Check what the original ID column was
original_col = predictions_df.attrs.get("id_column_source", "object_id")
# Returns: "track_id", "object_id", or "label_id" depending on input data
```

### Added

#### Pipeline & GPU
- TensorRT optimization, multi-GPU scheduling, and performance tracking (#52)
- Refactored GPU detection with improved exception handling and dual-GPU support (#105)
- GPU memory cleanup helpers: `cleanup_gpu_resources()` and `get_memory_usage()` in `bfs2.features.cp_measure_gpu.backend`

#### Tracking
- Mitosis linkage with volume gates, merge detection thresholds, and debug mask output
- `volume_um3` field on Nucleus dataclass with `min_volume_um3` pre-tracking filter
- Centroid columns (`centroid_x`, `centroid_y`, `centroid_z`) in tracking CSV output
- GPU solver fallback when OR-Tools CUDA solver is unavailable

#### Visualization
- Lineage tree widget for napari with track filter improvements and arboretum integration
- Unique napari layer names for multi-scene workflows

#### Preprocessing
- Label-free prediction pipeline (brightfield-to-fluorescence) using CytoDL DynUNet models (#85)
- Per-scene black reference QC outputs with parallel_scenes slider
- Early exit checks for `skip_if_exists` and increased `max_gain` limit

#### OME-Zarr Postprocessing
- Configurable GPU batch size widget with full parameter passthrough
- Streaming read-compress-write pipeline to prevent OOM on large volumes
- Parallel writer threads to saturate NVMe write bandwidth
- Per-FOV manifests and recursive OME-Zarr conversion (#77)
- Zarr v3 chunk key paths and ZstdCodec compatibility

#### CLI
- Complete headless mode with postprocessing and classification support (#76)

#### Installer
- Standalone PyInstaller-based installer builder for Windows and Linux (#80)
- Group policy fallback for uv-managed Python installations (#106)
- Dependency sync script (`scripts/sync_deps.py`) for auto-generating environment files from `pyproject.toml`

#### Classification & Features
- Comprehensive validation in `load_predictions()` for phenotype splitter (empty DataFrame checks, data type validation, NaN warnings)

### Fixed

#### Tracking
- GPU solver fallback with `max_z_step` in physical µm units and plausibility gate fix
- Volume printed in µm³ units in console logs
- Debug mask generation and orchestrator logging improvements
- Nuclei assignment to primary cell in `nuclei_by_cell_expand` mode

#### Segmentation
- Dual-GPU parallel processing with thread safety and restructured logging
- Filters disabled by default; fixed composite TIF corruption

#### OME-Zarr
- GPU memory freed before compression to prevent OOM
- Switched ProcessPoolExecutor to ThreadPoolExecutor for GPU device passthrough
- All GPU device IDs correctly passed to multi-worker position converter
- NVComp batch encode failure now logs actual error message

#### UI
- Multiselect widgets no longer revert user selections on param sync
- CZI scene index resolution and scene naming corrected
- Replaced `st.multiselect` with `st.selectbox` for channel selectors (#100)
- Black reference path persistence and CSV state management

#### Postprocessing
- NGFF version reverted to 0.4 (v0.5 requires Zarr v3 which broke downstream)
- Widget state fully persisted to CSV; NVMe chunk reshape fix
- Duplicate `preproc_base_dir` logic block removed in `batch_features.py`
- Silent measurement failures in `cp_measure_wrapper.py` now log warnings

#### Installer & CI
- Install root detection for pip-installed packages in venv (#99)
- Codecov integration and coverage badge (#95)
- Environment file sync with `pyproject.toml` in CI

### Changed
- Reorganized install files into `install/environments/` and `install/requirements/` (#102)
- Simplified I/O worker threading model for Z-stack extraction (#101)
- Removed ~5,500 lines of dead code across 10+ modules

### Performance
- Parallel writer threads for OME-Zarr to saturate NVMe write bandwidth
- Skip metadata load when outputs already exist
- Streaming pipeline prevents OOM on large volumes

### Documentation
- Fixed broken API examples, added missing parameter sections (#103)
- Simplified README install section, promoted standalone installer (#92)
- Fixed broken documentation links throughout (#83, #96)

### Testing
- Expanded test suite from 700 to 1,400+ tests
- Added coverage for hash helpers, compartment labels, IOU matching, run_logger, timer, cellpose_wrapper, measurement_pipeline

## [2.0.0] - 2025-12-02

### Added
- Complete refactored codebase with modular architecture
- Comprehensive testing infrastructure with 151 tests achieving 92% coverage
- Streamlit GUI for interactive parameter configuration
- Dual environment setup (Cellpose 3 for denoising, Cellpose 4 for segmentation)
- Hybrid GUI testing support (Streamlit AppTest + Selenium)
- MkDocs documentation with comprehensive testing guides
- CI/CD pipeline with GitHub Actions
- Support for ND2, CZI, and OME-TIFF file formats via bioio
- GPU acceleration support with CuPy
- Parallel processing capabilities with pytest-xdist
- Code quality tools (Ruff, Black, mypy)
- Coverage reporting with Codecov integration
- **CLI interface for headless batch processing** (BFS_cli.py)
- **OME-Zarr support from S3 and HTTPS URLs**
- **Image preview feature** in GUI for single path and CSV modes
- **Checkbox selection** for CSV loaded images
- **Lazy loading** with dask for efficient 4D volume handling
- **Merged nuclei detection and re-segmentation**
- **GPU-accelerated tracking** with CuPy
- **Debug output options** for saving preprocessed crops and segmentation masks (`seg_save_preprocess_crops`, `seg_save_preprocess_seg_crops`)
- **Pre-loaded model support** for batch processing efficiency (avoids reloading Cellpose models per file)
- **ROI minimum component size filtering** (`seg_roi_min_component_size` parameter)

### Changed
- Raw extraction now uses **zstd compression** (level 3) for faster I/O with similar compression ratio
- Raw extraction switched from ThreadPoolExecutor to **ProcessPoolExecutor** for better thread-safety with ND2 readers
- Default raw extraction workers increased from 8 to 16
- Preprocessing now applied **before ROI crop** to avoid edge artifacts at crop boundaries
- Project root in GUI now properly syncs with session state and CSV parameters
- Migrated from Cellpose 2 to Cellpose 4 for segmentation
- Refactored preprocessing pipeline into modular components
- Improved parameter management with CSV-based configuration
- Enhanced error handling and validation throughout pipeline
- Updated dependencies to latest stable versions

### Fixed
- Memory leaks in black reference subtraction
- Channel metadata reading from various file formats
- Parameter type conversion in Streamlit interface
- Crop coordinate calculation edge cases
- ROI-relative crop coordinate conversion for mid-slice mode
- Invalid `detect_roi_gpu()` parameters in crop.py
- Auto-calculation of crop coordinates in CSV preview mode
- Channel name extraction with NotImplementedError handling
- Performance regression with lazy dask array loading for preview

## [2.0.0-alpha] - 2025-01-XX

### Initial Alpha Release

This is the first alpha release of BFS2, a complete refactor of the BFS (Biophysical Fluorescence Segmentation) pipeline.

#### Core Features
- **Preprocessing Pipeline:**
  - Crop: XY-only and all-dimensions cropping modes
  - Denoise: Cellpose 3 integration with Dynamic/Constant rescaling
  - Black Reference Subtraction: Automatic BR file detection and median projection
  - Z-Attenuation Correction: Wrapper for external z-attenuation script

- **Segmentation:**
  - Cellpose 4 integration for 2D/3D segmentation
  - Multiple segmentation modes (2d_stitched, 2d_to_3d, 3d)
  - GPU acceleration support
  - Batch processing capabilities

- **Tracking:**
  - Cell tracking with OR-Tools
  - Temporal consistency enforcement
  - Track visualization and export

- **Feature Extraction:**
  - Morphological features (volume, surface area, sphericity)
  - Intensity features (mean, median, integrated intensity)
  - Spatial features (centroid, bounding box)
  - Per-channel feature extraction

- **Visualization:**
  - Napari integration for 3D visualization
  - Streamlit GUI for parameter configuration
  - Interactive plotting with Plotly
  - QC diagnostic outputs

#### Testing Infrastructure
- 151 comprehensive tests across 4 categories:
  - 83 unit tests (fast, isolated)
  - 43 integration tests (multi-component)
  - 20 GUI tests (Streamlit + Selenium)
  - 5 GPU tests (require CUDA)
- 92% overall code coverage
- Automated CI/CD with GitHub Actions
- Test fixtures for synthetic and real data

#### Documentation
- Complete parameter guide (BFS2_Parameter_Guide.md)
- Comprehensive testing documentation (11 pages)
- Installation and setup guides
- API reference documentation
- Example notebooks and workflows

#### Known Limitations
- Cellpose 3 denoising requires separate environment
- GPU features require CUDA 13.x
- Large 3D volumes (>2048^3) may require memory optimization
- Some file formats require specific bioio plugins

#### System Requirements
- Python 3.12
- 16GB RAM minimum (32GB recommended for large datasets)
- GPU with 6GB+ VRAM recommended for GPU acceleration
- Windows 10/11, macOS 10.14+, or Linux (Ubuntu 20.04+)

## [1.0.0] - Legacy

Previous BFS version (pre-refactor). See original repository for history:
https://github.com/AllenCell/EMT_image_analysis/tree/instance_segmentation_workflow_gui/H2B_and_EOMES_instance_segmentation

### Previous Features
- Cellpose 2 integration
- Basic preprocessing pipeline
- Manual parameter configuration
- Limited testing infrastructure

---

## Version History Summary

- **2.0.0** (Current) - Complete refactor with modern architecture
- **1.0.0** (Legacy) - Original BFS implementation

## Migration Guide

### From BFS v1 to v2

**Breaking Changes:**
1. Parameter file format changed from Python dict to CSV
2. Cellpose version updated (2.x → 4.x for segmentation)
3. Directory structure reorganized
4. API signatures updated

**Migration Steps:**
1. Convert parameter files using provided migration script
2. Update Cellpose models to v4
3. Review and update custom scripts using new API
4. Test on small dataset before full migration

See `docs/migration.md` (coming soon) for detailed migration guide.

## Contributing

See [CONTRIBUTING.md](contributing.md) for guidelines on contributing to BFS2.

## Support

- Report bugs: [GitHub Issues](https://github.com/AllenCell/biofile-segmentation/issues)
- Ask questions: [GitHub Discussions](https://github.com/AllenCell/biofile-segmentation/discussions)
- Documentation: [GitHub Pages](https://allencell.github.io/biofile-segmentation/)

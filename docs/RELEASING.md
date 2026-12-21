# Releasing Krill

Two things live here: **what is merged but not yet shipped** (read this first when
cutting a release), and **how to cut one**.

The canonical, categorized history is [`CHANGELOG.md`](../CHANGELOG.md); its
`[Unreleased]` section and the ledger below must agree. The one-blurb-per-version
view is [`RELEASES.md`](../RELEASES.md).

---

## Merged, awaiting release

Work that is on `main` and will ship in the next version. **Clear this table as
part of cutting a release** — move the entries into the new version's CHANGELOG
section, then delete the rows.

| Merged | PR | What | Why it matters at release time |
|---|---|---|---|
| 2026-12-21 | #391 | Post-edit static syntax checks (`write_file`, `edit_file`, `multi_edit`) and single-turn thinking escalation on tool error | Smoke one `krill code` edit with a syntax error to verify the post-edit failure and single-turn thinking recovery. |
| 2026-11-29 | #389 | mlx-swift 0.31.4 → 0.33.0 (MLX 0.32.4) | Every GPU family runs on new kernels. On the release build: the four decision parity scripts and a greedy smoke on one dense and one MoE family. Source builds now need Swift 6.3 (Xcode 26.4+); the tap's bottle runner must have it. |
| 2026-11-29 | #388 | Native Laguna-XS.2 family (`laguna-xs.2`, `laguna`); DeepSeek YaRN rope supports a partial rotary slice | Not run on the real checkpoint before merge. On the release build: `tools/verify_laguna_parity.py` against mlx-lm and one `krill code` tool call (steps in `docs/LAGUNA.md`). Rerun the DeepSeek parity tests since the shared YaRN rope changed. |
| 2026-11-29 | #387 | Native Qwen3.5 MoE family (`ornith-1.5-35b`, `qwen3_5_moe`); `MoESwitchGLU` takes unquantized experts | Not run on the real checkpoint before merge. On the release build: `krill run ornith-1.5-35b` greedy parity against mlx-lm and one `krill code` tool call (steps in `docs/QWEN35_MOE.md`). Smoke one existing MoE family since the shared switched-linear changed. |
| 2026-11-30 | #390 | Native Mellum2.1 family (`mellum`) | No alias yet (no published 4-bit build). On the release build: run mlx-lm parity and one `krill code` tool call with the 6-bit checkpoint (steps in `docs/MELLUM.md`). |
| 2026-11-29 | #385 | Native GLM-4.7-Flash family (`glm-4.7-flash`, `glm4_moe_lite`) | Not run on the real checkpoint before merge. On the release build: `krill run glm-4.7-flash` greedy parity against mlx-lm and one `krill code` tool call (steps in `docs/GLM47_FLASH.md`). |
| 2026-11-27 | #383 | `krill tune` and `POST /v1/tune` for reader decision models | Run `scripts/tune_parity.py` on the release build against the reference tuner. |
| 2026-11-29 | #384 | Native LFM3 family (`lfm3-1.7b`) | Smoke the release build: `krill run lfm3-1.7b` with reasoning on, and one `krill code` tool call. The alias must resolve to the published `LiquidAI/LFM3-1.7B-MLX-4bit`. |
| 2026-11-27 | #382 | `DecisionFamily` replaces the per-model decision flags (refactor) | No user-facing change; rerun the four decision parity scripts on the release build. |

### Known-open, NOT yet merged

Tracked so a release note does not claim more than shipped.

None.

---

## Cutting a release

Proven flow (v0.18.0 → v0.21.0). **One PR**, not a separate SHA-fix PR.

```bash
# 0. Start clean, from an up-to-date main
git checkout main && git pull && git status   # must be clean
git checkout -b release/vX.Y.Z
```

1. **Clear the ledger above** — move "Merged, awaiting release" rows into the new
   CHANGELOG section, then empty the table.
2. **Bump the version in both places** — `VERSION` and
   `Sources/KrillRegistry/KrillVersion.swift`. `KrillVersionTests` asserts they
   match, so a mismatch fails the build, not production.
3. **Write the notes** — `CHANGELOG.md` (categorized: Added / Fixed / Changed)
   and `RELEASES.md` (one human blurb: what changed for a user, not a commit
   list).
4. **Rebuild — do not skip this.**
   ```bash
   swift build -c release --arch arm64
   make metallib CONFIGURATION=release
   ./.build/release/krill version   # MUST print the new number
   ```
5. **Gate the public build.** The self-hosted index backend is dev-only and must never ship:
   ```bash
   strings -a .build/release/krill | grep -ic SelfHostedIndex   # must be 0
   ```
6. **Package and stamp.**
   ```bash
   make dist CONFIGURATION=release
   # put the printed sha256 into Formula/krill.rb (url + version too)
   ```
   Verify the tarball is what you think it is — extract it and run
   `krill version` from the extracted binary.
7. **One PR**, wait for CI green, merge.
8. **Tag and publish**, using that exact tarball:
   ```bash
   git checkout main && git pull
   git tag vX.Y.Z && git push origin vX.Y.Z
   gh release create vX.Y.Z dist/krill-X.Y.Z-arm64-apple-macos.tar.gz --title ... --notes ...
   ```
9. **Cross-check three digests**: local tarball == formula `sha256` ==
   published asset `digest` (`gh release view vX.Y.Z --json assets`).
10. **The tap bumps itself** — `homebrew-krill` runs its own `auto-bump.yml`,
    which reads the latest Krill release, re-derives the sha256 from the
    published asset, and commits the formula with the built-in `GITHUB_TOKEN`.
    On a macOS runner it also builds a bottle and publishes it as a
    `krill-X.Y.Z` release in the tap. Without the bottle, `brew` treats the
    install as a source build and refuses Macs whose Xcode tools are older
    than their macOS. It polls every 6 hours, so trigger it instead of waiting:
    ```bash
    gh workflow run auto-bump.yml -R srvsngh99/homebrew-krill
    # then confirm it landed and agrees with the release:
    brew update && brew info krill      # must show the new version and "(bottled)"
    ```
    Do **not** hand-copy the formula unless the workflow has failed — a manual
    commit races the bot. If you must, the tap's `main` is hook-protected and
    enforces the author identity, so branch and PR there; never `--no-verify`.
11. **Live-verify the published path**, not the local build:
    ```bash
    KRILL_PREFIX=/tmp/krillcheck KRILL_VERSION=X.Y.Z \
      sh <(curl -fsSL https://raw.githubusercontent.com/srvsngh99/Krill/main/install.sh)
    /tmp/krillcheck/bin/krill version
    ```
12. **Sync the release to souravailabs.ai and deploy.** The site has one page per
    version at `/lab/krill/releases`, so a release that stops at `gh release create`
    leaves the site showing the previous version as the newest. Do this after step 11,
    so notes are not published for a release that failed verification.
    ```bash
    cd ~/souravailabs
    npm run sync:krill-releases   # writes content/krill-releases/vX.Y.Z.md from the GitHub release
    ```
    Read the new file before committing it. The site forbids em dashes and the sync
    only swaps them for hyphens and flags them, so rewrite each flagged sentence by
    meaning, and remove any PR numbers or hashes it lists. Commit the file through a PR
    to `main`, merge, then from a clean `main` run `npm run deploy`. Both punctuation
    scans in that repo's `docs/DEPLOY.md` must return zero before you deploy.

---

## Traps that have actually bitten

- **`make dist` does not rebuild.** It only tars `.build/release`. Bump
  `KrillVersion.swift` and rebuild *first*, or you ship a binary that reports the
  previous version. Extracting the tarball and running `krill version` catches it.
- **Any source change after `make dist` invalidates the SHA.** Re-run `make dist`
  and re-stamp the formula **in the same PR**. v0.19.0 needed this when CI
  rejected a trailing blank line at EOF.
- **`make metallib` defaults to DEBUG.** Pass `CONFIGURATION=release` or the
  tarball ships the wrong metallib.
- **Version numbers only go up.** Brew and `krill update` semver-compare against
  the published version, so a "0.16.4" published after "0.17.0" can never be
  picked up. There is no un-publishing.
- **The tap's `main` is hook-protected** and enforces the maintainer's
  no-reply author identity. Branch and PR there too; never
  `--no-verify`.
- **Model-blob aliases must point at a repo that exists.** An `AliasMap` entry
  referencing an unpublished HF repo builds and tests green, then 404s for every
  user. Publish the weights before the release, and confirm the file count and
  total size match the source.

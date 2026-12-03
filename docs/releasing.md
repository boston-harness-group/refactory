# Releasing

What a release does. The version discipline described here is new from v0.5.1
onward; v0.5.0 was tagged with both pyproject files still at 0.1.0.

## Version rule

Between releases the version is `X.Y.Z.dev0`, where `X.Y.Z` is the *next*
release — strictly greater than the latest `## vX.Y.Z` heading in
`CHANGELOG.md`. New work goes in a `## Unreleased` section at the top of
the changelog.

At the release commit:

1. Set both `pyproject.toml` files to `X.Y.Z` (no `.dev`).
2. Rename `## Unreleased` to `## vX.Y.Z — <date>`.
3. Run `uv sync` so `uv.lock` agrees.
4. Tag `vX.Y.Z`.

Right after the tag, bump both `pyproject.toml` files to the next `.dev0`
(e.g. `0.5.2.dev0`), run `uv sync`, and add a fresh `## Unreleased` heading.

`test_versions_agree` enforces this: a release version must equal the first
versioned heading; a `.devN` version's release part must be greater than it.

## Before tagging

1. **Fresh-clone README pass.** Clone the repository from scratch and run every
   command in the README's quickstart. The outer-loop demo runs with and without
   a model; the Results table's runs are reproduced.
2. **CHANGELOG entry.** Rename `## Unreleased` to `## vX.Y.Z — <date>`.
   Each behaviour change says what changed, who is affected, and how to get
   the old behaviour if possible.
3. **Version bump.** Set the version in `refactory/pyproject.toml` (the Python
   package, source of truth) and `pyproject.toml` (root workspace). Run
   `uv sync` so `uv.lock` agrees.

## Tag

Tag the release commit: `git tag vX.Y.Z`. Push the tag. CI runs on the tag
the same way it runs on a branch push.

## After tagging

Bump both `pyproject.toml` files to the next `.dev0`, run `uv sync`, and
commit. Add a fresh `## Unreleased` section to `CHANGELOG.md`.

No PyPI publish or GitHub Release is automated yet. The tag and the
CHANGELOG entry are the release record.

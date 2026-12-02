# Releasing

What a release does, based on v0.4.x and v0.5.0 history.

## Before tagging

1. **Fresh-clone README pass.** Clone the repository from scratch and run every
   command in the README's quickstart. The outer-loop demo runs with and without
   a model; the Results table's runs are reproduced.
2. **CHANGELOG entry.** Add a `## vX.Y.Z` heading to `CHANGELOG.md` listing new
   features, fixes and behaviour changes. Each behaviour change says what
   changed, who is affected, and how to get the old behaviour if possible.
3. **Version bump.** Set the version in `refactory/pyproject.toml` (the Python
   package, source of truth) and `pyproject.toml` (root workspace). Run
   `uv sync` so `uv.lock` agrees. Set `package.json` to the same version
   (private, nothing reads it, but it should not drift). The test
   `test_versions_agree` checks that the CHANGELOG heading, both pyproject
   files, and package.json all match.

## Tag

Tag the release commit: `git tag vX.Y.Z`. Push the tag. CI runs on the tag
the same way it runs on a branch push.

## After tagging

No PyPI publish or GitHub Release is automated yet. The tag and the
CHANGELOG entry are the release record.

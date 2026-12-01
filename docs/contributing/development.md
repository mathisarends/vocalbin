# Development and releases

Read the [vision](../../vision.md) for what belongs in the library and
[Contributing](../../CONTRIBUTING.md) before opening a pull request.

```bash
uv sync --all-extras
uv run ruff check .
uv run ruff format --check .
uv run smelt check --fail-on warning
uv run mypy
uv run pytest
```

Tests run offline against fake clients and require 100% statement and branch
coverage.

The provider boundaries and source conventions are defined in
[`smelt.yml`](../../smelt.yml). Run `uv run smelt context <path> --guide` to see
the rules for a module. To install the matching Codex skill for this checkout,
run `uv run smelt skill install`. After upgrading Smelt, refresh the installed
copy with `uv run smelt skill install --force`.

Keep provider SDKs out of the shared core, including through intermediate
imports. Put public methods before their private helpers and make parameters
after the third positional argument keyword-only. In async tests, bound waits
for events and tasks so a stalled stream fails the test. CI treats Smelt
warnings as failures.

## Maintain the docs

The README contains the core API and links. Put explanations under `docs/guides/`,
provider specifics under `docs/providers/`, API summaries under `docs/reference/`
and contributor material here. Add new pages to the
[documentation index](../index.md) and new scripts to the
[examples guide](../guides/examples.md). Keep public documentation in English.

README links are absolute because PyPI renders the file as well; links between
other pages are relative.

## Release to PyPI

`.github/workflows/release.yml` publishes `vocalbin` to PyPI when a `v*` tag is
pushed. Authentication uses PyPI Trusted Publishing (OIDC); no API token is
stored in GitHub.

### Configure Trusted Publishing once

1. Create a GitHub environment named `pypi` under **Settings > Environments**.
   Optionally require approval and restrict deployments to tags matching `v*`.
2. Add a GitHub Trusted Publisher to the `vocalbin` project on PyPI:

   | Setting | Value |
   | --- | --- |
   | Owner | `mathisarends` |
   | Repository | `vocalbin` |
   | Workflow | `release.yml` |
   | Environment | `pypi` |

If the PyPI project does not exist yet, create a pending publisher at
<https://pypi.org/manage/account/publishing/> using the same values.

### Prepare a release

Record the changes in [the changelog](../../CHANGELOG.md) and set the release date
there. Then set the release version in a release PR, which keeps `pyproject.toml`
and `uv.lock` in sync:

```bash
uv version 0.2.0
uv run pytest
git add CHANGELOG.md pyproject.toml uv.lock
git commit -m "Release 0.2.0"
```

After the PR is merged and the `Tests` workflow succeeds on `main`, tag the merged
commit:

```bash
git switch main
git pull --ff-only origin main
version="$(uv version --short)"
git tag -a "v$version" -m "Release v$version"
git push origin "v$version"
```

The release workflow then:

1. Confirms that the tagged commit belongs to `main` and the tag matches the
   version in `pyproject.toml`.
2. Installs the locked dependencies and runs all tests with 100% statement and
   branch coverage.
3. Builds the wheel and source distribution, checks their metadata, and installs
   the wheel in a clean environment.
4. Publishes the verified artifacts to PyPI through OIDC.
5. Creates a GitHub Release with generated notes and both distributions attached.

Check that the workflow succeeds and that the version appears on both PyPI and
GitHub.

### Failures

- PyPI versions are immutable. Fix a broken release with a new version; yank the
  old version if necessary.
- An OIDC error usually means the owner, repository, workflow, or environment
  differs from the PyPI Trusted Publisher configuration.
- A mismatched tag is rejected before publishing. Create a tag matching
  `uv version --short`.

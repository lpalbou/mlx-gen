# Proposed: README links that work on PyPI and on the docs home page
## Metadata

- Created: 2026-12-02
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: none.
- ADR impact: none.

## Context

`README.md` links the documentation with relative paths (`docs/flux3.md`, `CHANGELOG.md`,
`skills/mlx-gen/SKILL.md`). It is the long description on PyPI and, through
`.github/scripts/prepare_mkdocs.sh`, the home page of the docs site.

## Problem

1. On pypi.org the relative links are not rewritten: the 47 links of the 0.41.0 description (ten
   of them to the FLUX.3 pages) resolve under `pypi.org/project/mlx-gen/` and lead nowhere. The
   description of a published version cannot be changed. The GitHub alert line `> [!IMPORTANT]`
   shows as literal text there.
2. On the docs home page one image is rewritten to a GitHub page instead of an image file. (The
   staging script retargets the `CHANGELOG.md` link and the links to the agent skill from 0.41.1.)

## Candidates

1. Write the README links as absolute URLs to the docs site, and keep the staging script only for
   what it must rewrite.
2. Keep relative links in the repository and rewrite them at build time for the PyPI description
   (a build hook) and in `prepare_mkdocs.sh` for the site, with a test that every link of both
   outputs resolves.
3. Fix only the staging script (the image), and the PyPI description with a later release.

## Promotion criteria

Promote before the release after 0.41.1: the PyPI description is fixed per version. The staging
script can be fixed and the site redeployed with the `Docs` workflow at any time.

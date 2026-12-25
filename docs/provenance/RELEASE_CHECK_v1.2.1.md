# Release check: v1.2.1

## Scope

- Branch: `release-v1.2.1`, based on public `main` at `189a031077a1f9c35fe8947bd2bc8af66792928b`; the repository owner approved fast-forwarding from this base.
- No FREEZE v1 file was edited, renamed, or moved. `python scripts/verify_freeze.py` verified all 17 recorded hashes.
- Product/runtime and transitive-import scripts remain at their original paths. Independent development scripts were moved to `research/scripts/`.

## Local checks

| Check | Result |
|---|---|
| Text encoding | Pass. Three BOMs remain in hash-pinned FREEZE v1 files: `scripts/name_rule_v2_mapping.json`, `scripts/name_v2_candidates.py`, and `scripts/name_v2_llm_prompt.txt`. The checker reports these immutable exceptions. |
| Product tests | 31 passed; 4 A4 sealed-bundle tests deselected. |
| Collection kit tests | 16 passed; 1 skipped because the pinned `age` CLI is unavailable. |
| FREEZE integrity | 17/17 hashes verified. |
| Python compile | `python -m compileall -q src scripts research` passed. |
| Ruff | CI lint command passed. |
| README/docs links | 10 Markdown files checked; 0 broken relative links. |
| Secret scan | No private-key, age-secret, AWS, OpenAI, GitHub, Vast-token, or credential-assignment matches in the branch history or changed/untracked files. |
| Restricted wording | No restricted English or Vietnamese wording matches in branch history or changed/untracked files. |
| New/changed file size | No file exceeds 5 MiB. Largest new image: `docs/images/workbench.png` (552,195 bytes). |

The repository's v1.2.0 GitHub release notes were reviewed and contain no corrupted question-mark text. The GAIA external aggregate source reports max_z Hit@1 = 13.91% but has no max_z Hit@3 value; the latter remains unreported.

## Images and storage

`docs/images/workbench.png` is a 1600 px-wide Playwright screenshot of the local Workbench with `demo/checkout-incident/checkout-incident-v2.json` loaded. `docs/images/social-preview.png` is 1280×640. GitHub does not expose social-preview upload through its repository API; after release, open **Settings → General → Social preview** and upload that file.

The working tree's development `experiments/` content is approximately 776 MB, and `.git` is approximately 300 MB. Moving large development outputs to a release asset or Zenodo in a later release could reduce the checked-out project by roughly 776 MB. A filtered clone such as `git clone --filter=blob:none <repository>` can avoid downloading historical blobs until requested; actual `.git` savings depend on checkout and subsequent history access. No data or Git history was removed in this release.

## Remote checks

Remote CI, tag, release, repository description/topics, and the final `main` commit are recorded after the release branch is pushed and its checks complete.

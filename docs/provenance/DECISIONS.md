# Release decisions for v1.2.0

- The release branch is based on `01c23a287a1dbaa8fc42e0614450ac7ae2f8edee`; public results remain descriptive and small-sample.
- Pilot publication includes protocols, amendments, report, aggregate summary, and SHA-256 inventory only. Telemetry archives, labels, prediction JSON, and score JSON are not included.
- Hotel v4.1 publication uses aggregate-only JSON and Markdown. Case-level target, fault, rank, and onset records are excluded; the result sidecars match the published files.
- The Compose kit fixes address recorded age-bootstrap and netem-verification gaps. They are marked as not verified on a real campaign. Unknown-onset replay remains an interface with an explicit TODO and no new result.
- Five internal document-generation scripts were removed from this release tree because they were outside the public software release scope.
- No frozen file was edited. Product and kit checks are recorded in `RELEASE_CHECK_v1.2.md`.

## Release decisions for v1.2.1

- The release branch is based on public main at `189a031077a1f9c35fe8947bd2bc8af66792928b`. The owner explicitly approved a fast-forward from this commit.
- UTF-8 damage was repaired in editable files, and text encoding checks were added to CI. Three existing BOMs in hash-pinned FREEZE v1 files remain byte-identical because those files cannot be edited.
- Scripts used by product, test, CI, docs, or transitive runtime imports remain in `scripts/`. Independent development scripts moved to `research/scripts/`; frozen paths were preserved.
- GAIA max_z Hit@1 is reported as 13.91% from `experiments/external-evaluation/results_summary.json`. max_z Hit@3 is not present in the published aggregate source and remains unreported.
- The Workbench screenshot was captured locally from the included checkout demo snapshot. The social preview is a 1280×640 generated illustration with repository-specific title text.
- Public result tables remain aggregate-only. No raw external or pilot data, labels, archives, or model weights were added.

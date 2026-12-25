# Release decisions for v1.2.0

- The release branch is based on `01c23a287a1dbaa8fc42e0614450ac7ae2f8edee`; public results remain descriptive and small-sample.
- Pilot publication includes protocols, amendments, report, aggregate summary, and SHA-256 inventory only. Telemetry archives, labels, prediction JSON, and score JSON are not included.
- Hotel v4.1 publication uses aggregate-only JSON and Markdown. Case-level target, fault, rank, and onset records are excluded; the result sidecars match the published files.
- The Compose kit fixes address recorded age-bootstrap and netem-verification gaps. They are marked as not verified on a real campaign. Unknown-onset replay remains an interface with an explicit TODO and no new result.
- Five internal document-generation scripts were removed from this release tree because they were outside the public software release scope.
- No frozen file was edited. Product and kit checks are recorded in `RELEASE_CHECK_v1.2.md`.

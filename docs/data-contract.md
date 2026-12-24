# Data contract

The Workbench accepts a point-in-time incident snapshot with services, telemetry, and topology. The frozen feature representation uses seven robustly normalized telemetry channels plus availability masks. The cutoff timestamp `t_c` limits which observations may be used. Observed edges and declared topology edges are kept distinct. The frozen product supports at most 128 services per snapshot.

Malformed or incomplete records are reported as missing evidence; the system should not silently invent observations. Example inputs are available in `demo/`. The schema and parser implementation are under `src/logrca/`.

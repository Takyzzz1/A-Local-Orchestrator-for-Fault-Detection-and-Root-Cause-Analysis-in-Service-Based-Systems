"""Archive the completed GNN0 V8 Colab outputs for download."""
from pathlib import Path
import shutil

source = Path("/content/logrca-colab-results-v4/gnn0-v8")
archive = Path("/content/gnn0-v8-colab-results.zip")
if not (source / "summary.json").is_file() or not (source / "manifest.json").is_file():
    raise FileNotFoundError("GNN0 output is incomplete")
if archive.exists():
    archive.unlink()
shutil.make_archive(str(archive.with_suffix("")), "zip", root_dir=source)
print({"archive": str(archive), "bytes": archive.stat().st_size})

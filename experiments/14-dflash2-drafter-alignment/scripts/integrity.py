"""Compare cached target files with the content hashes from Hugging Face."""

import hashlib
import json
from pathlib import Path
import sys
from host import save

PINS = {
    "base": ("thinkingmachines--Inkling-2-Mini", "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"),
    "uncensored": ("OpenUncensored--Inkling-2-Mini-Uncensored", "4e5f06d72b5a70c9dcd5e8046aea576eb3ee8487"),
}


def inspect(run, verify):
    cache = Path.home() / ".cache/huggingface/hub"
    results = {}
    digests = {}
    for key, (name, rev) in PINS.items():
        p = cache / ("models--" + name) / "snapshots" / rev
        manifest = json.loads((p / "model.safetensors.index.json").read_text())["weight_map"]
        shards = set(manifest.values()) | {"mtp.safetensors"}
        for name in sorted(shards):
            file = (p / name).resolve(strict=True)
            st = file.stat()
            row = dict(
                path=str(file),
                expected_sha256=(p / name).readlink().name,
                size=st.st_size,
                mtime_ns=st.st_mtime_ns,
            )
            if verify:
                if file not in digests:
                    with file.open("rb") as src:
                        digests[file] = hashlib.file_digest(src, "sha256").hexdigest()
                row["actual_sha256"] = digests[file]
                assert row["actual_sha256"] == row["expected_sha256"]
            results[key + "/" + name] = row
    if verify:
        original = json.loads((run / "target_files_before.json").read_text())
        assert all(
            all(row[k] == original[key][k] for k in ("path", "size", "mtime_ns"))
            for key, row in results.items()
        )
    save(run / ("target_files_verified.json" if verify else "target_files_before.json"), results)


if __name__ == "__main__":
    inspect(Path(sys.argv[1]), len(sys.argv) > 2 and sys.argv[2] == "verify")

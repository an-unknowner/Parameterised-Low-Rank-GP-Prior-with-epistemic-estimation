from pathlib import Path
import hashlib, json

root = Path(__file__).resolve().parents[1]
records = json.loads((root / "docs/source_manifest.json").read_text(encoding="utf-8"))
for item in records:
    for path in [root / item["snapshot"], root.parent / item["source"]]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], str(path)
print(f"All {len(records)} source/snapshot pairs match.")

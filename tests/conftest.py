"""Shared CPU fixtures. No serving imports during test collection."""
import hashlib
import json

import pytest


@pytest.fixture
def serving_manifest(tmp_path, monkeypatch):
    """Emulate the external fingerprints independently of live study files."""
    from scripts import bench_partition_tasks as partition

    files = ("batch_generator.py", "mtp.py", "decode_moe.py", "moe_offload.py",
             "tokenizer.json", "config.json", "model.safetensors.index.json")
    external = dict(hardware={"cpu_brand": "test"},
                    versions={"mlx": "0.20.0", "omlx": "0.1.0", "datasets": "3.0.0"})
    fingerprints = {name: hashlib.sha256(name.encode()).hexdigest() for name in files}
    path = tmp_path/"reference.json"
    path.write_text(json.dumps({"manifest": dict(external, sha256=fingerprints)}))
    monkeypatch.setattr(partition, "OUTPUT", path)

    def attach(manifest):
        manifest.update(external)
        manifest["sha256"].update(fingerprints)

    return attach

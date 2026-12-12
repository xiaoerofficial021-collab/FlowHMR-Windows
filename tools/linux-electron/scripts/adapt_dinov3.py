"""Patch the pinned SAM 3D Body source to load DINOv3 from a local path.

This is the Linux-shell counterpart of tools/windows/adapt_sam.py: it makes
`Dinov3Backbone` honor the FLOWHMR_DINOV3_LOCAL environment variable so a
pinned local checkout is used instead of downloading from GitHub on each cold
start. The original GitHub path is preserved as a fallback, so behavior is
unchanged when the variable is unset.

The patch is idempotent and can be re-run after `git submodule update`.

Usage:
  python scripts/adapt_dinov3.py [repo-root]
"""
import argparse
from pathlib import Path

OLD = '''        self.encoder = torch.hub.load(
            "facebookresearch/dinov3",
            self.name,
            source="github",
            pretrained=False,
            drop_path=self.cfg.MODEL.BACKBONE.DROP_PATH_RATE,
        )'''

NEW = '''        # Local pinned source avoids a GitHub download on every cold start.
        # FLOWHMR_DINOV3_LOCAL points at the extracted dinov3 repo (with hubconf.py).
        local_source = os.environ.get("FLOWHMR_DINOV3_LOCAL")
        if local_source and os.path.isfile(os.path.join(local_source, "hubconf.py")):
            self.encoder = torch.hub.load(
                local_source,
                self.name,
                source="local",
                pretrained=False,
                drop_path=self.cfg.MODEL.BACKBONE.DROP_PATH_RATE,
                trust_repo=True,
            )
        else:
            self.encoder = torch.hub.load(
                "facebookresearch/dinov3",
                self.name,
                source="github",
                pretrained=False,
                drop_path=self.cfg.MODEL.BACKBONE.DROP_PATH_RATE,
            )'''


def adapt(root: Path) -> None:
    target = root / "third_party" / "sam-3d-body" / "sam_3d_body" / "models" / "backbones" / "dinov3.py"
    code = target.read_text(encoding="utf-8")
    if NEW in code:
        print(f"Already patched: {target}")
        return
    if "import os\n" not in code.split("class Dinov3Backbone")[0]:
        code = code.replace("import torch\n", "import os\n\nimport torch\n", 1)
    if OLD not in code:
        raise RuntimeError(f"Unexpected upstream source at {target}; review the adapter.")
    target.write_text(code.replace(OLD, NEW, 1), encoding="utf-8")
    print(f"Patched: {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[3])
    adapt(parser.parse_args().root.resolve())

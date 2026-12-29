"""Create an offline importable archive of public probe code only."""
import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src" / "seizure_v2"
FILES = ("__init__.py", "common.py", "models/__init__.py", "models/networks.py",
         "development/__init__.py", "development/environment.py",
         "development/benchmark.py", "development/handoff.py")


def pack(path):
    with zipfile.ZipFile(path, "x") as output:
        for name in FILES:
            file = ROOT / name
            if file.resolve() != file:
                raise ValueError("Refuse redirected source")
            item = zipfile.ZipInfo("seizure_v2/" + name)
            item.create_system = 3
            output.writestr(item, file.read_bytes())
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    print(pack(Path(sys.argv[1])))

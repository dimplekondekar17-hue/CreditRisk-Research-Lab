"""Record the installed dependency closure for the current platform."""
import importlib.metadata as metadata
from pathlib import Path
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOTS = "numpy pandas scikit-learn joblib matplotlib fastapi uvicorn pydantic shap xgboost lightgbm catboost optuna mlflow dvc evidently pytest httpx ruff".split()

def main():
    queue = [(name, frozenset()) for name in ROOTS]
    visited, versions = set(), {}
    while queue:
        name, extras = queue.pop()
        name = canonicalize_name(name)
        if (name, extras) in visited:
            continue
        visited.add((name, extras))
        dist = metadata.distribution(name)
        versions[name] = dist.version
        for text in dist.requires or []:
            req = Requirement(text)
            if req.marker and not any(req.marker.evaluate({"extra": e}) for e in ["", *extras]):
                continue
            queue.append((req.name, frozenset(req.extras)))
    content = "# Installed dependency closure for Windows / Python 3.13.5.\n"
    content += "\n".join(f"{k}=={v}" for k,v in sorted(versions.items())) + "\n"
    Path("requirements-lock-windows-py313.txt").write_text(content, encoding="utf-8")
    print("Recorded", len(versions), "dependencies")

if __name__ == "__main__":
    main()

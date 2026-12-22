"""Resolve a trusted deployment artifact before starting the API."""
import hashlib
import os
from pathlib import Path
import tempfile
import urllib.request
import uvicorn
from .paths import model_path

def main():
    path = model_path()
    if not path.is_file():
        url = os.getenv("MODEL_URL")
        digest = os.getenv("MODEL_SHA256")
        if not url or not digest or not url.startswith("https://"):
            raise RuntimeError("Provide a model file or HTTPS MODEL_URL and MODEL_SHA256")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temp = Path(tmp.name)
            h = hashlib.sha256()
            try:
                with urllib.request.urlopen(url, timeout=120) as response:
                    while chunk := response.read(1024 * 1024):
                        tmp.write(chunk)
                        h.update(chunk)
            except Exception:
                tmp.close()
                temp.unlink(missing_ok=True)
                raise
        if h.hexdigest().lower() != digest.lower():
            temp.unlink()
            raise RuntimeError("Model checksum mismatch")
        temp.replace(path)
    uvicorn.run("creditlab.api:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))

if __name__ == "__main__":
    main()

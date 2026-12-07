"""
Root WSGI entrypoint for deploying VoiceGuard AI on Render, Railway, or Vercel.
"""

import importlib.util
import os
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.join(ROOT_DIR, "voiceguard-app", "backend")
BACKEND_APP_PATH = os.path.join(BACKEND_DIR, "app.py")

if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

spec = importlib.util.spec_from_file_location("voiceguard_backend_app", BACKEND_APP_PATH)
backend_mod = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(backend_mod)

app = backend_mod.app

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "0.0.0.0")
    app.run(host=host, port=port, debug=False)

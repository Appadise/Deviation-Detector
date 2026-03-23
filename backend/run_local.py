from __future__ import annotations

import os
import uvicorn

host = os.getenv("FLOWGUARD_HOST", "0.0.0.0")
port = int(os.getenv("FLOWGUARD_PORT", "8500"))

print("[FlowGuard] run_local.py booting")
print(f"[FlowGuard] host={host}")
print(f"[FlowGuard] port={port}")
print("[FlowGuard] launching uvicorn")

uvicorn.run("app.main:app", host=host, port=port, reload=False)
"""Session-private worker files. Atomic replacement prevents partially read JSON."""
import json
import os
import time
from pathlib import Path

def publish(path: Path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value),encoding="utf-8")
    for attempt in range(10):
        try:
            os.replace(temp,path)
            return
        except PermissionError:
            if attempt==9:
                raise
            time.sleep(.02)

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


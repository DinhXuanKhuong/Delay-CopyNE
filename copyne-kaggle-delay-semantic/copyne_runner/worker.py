"""Fresh process: CUDA_VISIBLE_DEVICES is set by coordinator before torch import."""

import json
import os
from pathlib import Path
import sys
import time
import traceback
from .session import Session, atomic_json


def main():
    payload = json.loads(Path(sys.argv[1]).read_text())
    status_path = Path(payload["status"])

    def status(**kw):
        atomic_json(
            status_path,
            {
                "worker": payload["worker"],
                "pid": os.getpid(),
                "updated": time.time(),
                **kw,
            },
        )

    done = 0
    try:
        status(state="loading", done=0, total=len(payload["keys"]))
        import torch

        if payload["cuda"]:
            assert torch.cuda.is_available() and torch.cuda.device_count() == 1, (
                "GPU isolation failed"
            )
        session = Session(payload["config"], payload["run_dir"], payload["keys"])
        for key in payload["keys"]:
            status(state="running", done=done, total=len(payload["keys"]), key=key)
            session.run_audio(key, payload["config"]["experiments"])
            done += 1
            status(state="running", done=done, total=len(payload["keys"]))
        status(state="complete", done=done, total=len(payload["keys"]))
    except BaseException:
        error = traceback.format_exc()
        status(state="error", done=done, total=len(payload["keys"]), error=error)
        print(error, flush=True)
        raise


if __name__ == "__main__":
    main()

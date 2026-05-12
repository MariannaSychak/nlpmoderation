from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.moderation_service import ModerationService


def run() -> None:
    svc = ModerationService()
    cases = ["hello", "i love you", "fuck you", "i hate you"]
    for c in cases:
        r = svc.moderate(c).to_api_dict()
        print(c, "->", r["label"], f"{r['toxicity_score']:.4f}")


if __name__ == "__main__":
    run()


from __future__ import annotations

import multiprocessing as mp
import sys


def main() -> int:
    mp.freeze_support()
    from phone_assistant.bootstrap import build_app

    bundle = build_app()
    bundle.main_window.show()
    return bundle.app.exec()


if __name__ == "__main__":
    sys.exit(main())
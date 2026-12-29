"""Entry point for Ether Browser."""

import sys

# Must run before PySide6 / QtWebEngine is imported (Windows GPU workaround).
from platform_fixes import apply_windows_gpu_workaround

apply_windows_gpu_workaround()

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from browser import APP_TITLE, RadioBrowserWindow  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    quit_after = None
    if "--quit-after" in argv:  # developer smoke test: python main.py --quit-after 3
        i = argv.index("--quit-after")
        quit_after = float(argv[i + 1])
        del argv[i:i + 2]
    app = QApplication(argv)
    app.setApplicationName(APP_TITLE)
    window = RadioBrowserWindow()
    window.show()
    # v3.8.8: wait until the main window is exposed and painted before opening SDR Setup.
    window.schedule_startup_sdr_setup()
    if quit_after is not None:
        QTimer.singleShot(int(quit_after * 1000), app.quit)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

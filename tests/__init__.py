import os
import tempfile

# Tests never touch a real RTL-SDR, even on a machine that has one plugged in.
os.environ.setdefault("RADIO_BROWSER_SOURCE", "sim")
# Tests never write into the project's own station history or download the nationwide FCC list.
os.environ.setdefault("RADIO_BROWSER_HISTORY", tempfile.mkdtemp(prefix="rb-test-history-"))
os.environ.setdefault("RADIO_BROWSER_NO_DX_FETCH", "1")

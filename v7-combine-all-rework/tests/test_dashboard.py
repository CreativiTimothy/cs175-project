"""Every dashboard page opens without an error.

This needs real results (it is skipped until the quick or full run has
produced outputs), and it opens the app in-process with Streamlit's AppTest,
so no browser or server is needed.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app" / "streamlit_app.py")
PAGES = ["Today's picks", "Stock detail", "Model results", "Backtest lab", "About"]
RUNS = [run for run in ("quick", "full") if (ROOT / "outputs" / run / "walkforward").exists()]


@pytest.mark.skipif(not RUNS, reason="no pipeline results yet (run the quick pipeline first)")
@pytest.mark.parametrize("page", PAGES)
def test_page_opens(page):
    app = AppTest.from_file(APP, default_timeout=180).run()
    app.sidebar.selectbox[0].select(RUNS[0]).run()
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]

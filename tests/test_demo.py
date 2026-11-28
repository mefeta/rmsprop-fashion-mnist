"""The dashboard runs without errors in every section (Streamlit's headless AppTest)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "demo" / "app.py")
SECTIONS = ["A. Project overview", "B. RMSprop and β2", "C. Experiment explorer", "D. Results comparison",
            "E. Prediction demo", "F. Conclusions"]


@pytest.mark.demo
@pytest.mark.parametrize("section", SECTIONS)
def test_every_section_renders_without_exceptions(section):
    app = AppTest.from_file(APP, default_timeout=120)
    app.run()
    assert not app.exception, app.exception
    app.sidebar.radio(key="section").set_value(section).run()
    assert not app.exception, app.exception

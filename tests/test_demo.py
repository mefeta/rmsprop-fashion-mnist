"""The dashboard runs without errors in every section (Streamlit's headless AppTest)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "demo" / "app.py")
SECTIONS = ["A. Project overview", "B. RMSprop and β2", "C. Experiment explorer", "D. Results comparison",
            "E. Prediction demo", "F. Conclusions", "G. Reproduction (ResNet-18, CIFAR)"]


@pytest.mark.demo
@pytest.mark.parametrize("section", SECTIONS)
def test_every_section_renders_without_exceptions(section):
    app = AppTest.from_file(APP, default_timeout=120)
    app.run()
    assert not app.exception, app.exception
    app.sidebar.radio(key="section").set_value(section).run()
    assert not app.exception, app.exception


@pytest.mark.demo
@pytest.mark.skipif(not (Path(APP).parent.parent / "models" / "final_model.pt").exists(), reason="no final model yet")
def test_prediction_section_widgets_work():
    app = AppTest.from_file(APP, default_timeout=120)
    app.run()
    app.sidebar.radio(key="section").set_value("E. Prediction demo").run()
    app.number_input(key="test_index").set_value(123).run()
    assert not app.exception, app.exception
    app.button[0].click().run()  # "random image"
    assert not app.exception, app.exception
    assert 0 <= app.session_state["test_index"] < 10_000

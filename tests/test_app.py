import pytest
from streamlit.testing.v1 import AppTest
from aeroguard.data import ROOT

PAGES = ["Fleet Overview", "Engine Diagnostics", "Predict / Batch", "Model Comparison", "Dataset & Methodology", "About / Project Guide"]


def assert_ok(app):
    assert not app.exception, [el.value for el in app.exception]
    assert not app.error, [el.value for el in app.error]


def test_startup_explains_missing_artifacts(tmp_path):
    # Copy the entry point and redirect its application data root to an empty directory.
    app_text = (ROOT / "app.py").read_text(encoding="utf-8").replace('ART = ROOT / "artifacts"',
                                                                     f"from pathlib import Path\nART = Path({str(tmp_path)!r})")
    entry = tmp_path / "app.py"
    entry.write_text(app_text, encoding="utf-8")
    app = AppTest.from_file(str(entry), default_timeout=90).run()
    assert not app.exception and "scripts.train" in app.error[0].value


@pytest.mark.full
def test_six_pages_and_controls():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=150).run()
    assert_ok(app)
    app.selectbox[0].select("Training engines").run()
    app.selectbox[1].select("Through cycle").run()
    app.slider[0].set_value(50).run()
    assert_ok(app)
    app.selectbox[1].select("Final recorded cycle").run()
    assert "zero" in app.info[0].value
    app.multiselect[0].set_value([]).run()
    assert any("No engines" in el.value for el in app.info)
    for page in PAGES[1:]:
        app.sidebar.radio[0].set_value(page).run()
        assert_ok(app)
        if page == "Engine Diagnostics":
            app.selectbox[0].select(app.selectbox[0].options[-1] if isinstance(app.selectbox[0].value,str)
                                    else int(app.selectbox[0].options[-1])).run()
            app.selectbox[1].select("s21").run()
            app.slider[0].set_value(1).run()
            app.checkbox[0].set_value(True).run()
            assert_ok(app)
        elif page == "Predict / Batch":
            app.selectbox[0].select("SVR").run()
            app.selectbox[1].select("KNN").run()
            app.button[0].click().run()
            assert_ok(app)
            assert any(el.label == "Estimated RUL" for el in app.metric)
            app.radio[0].set_value("Manual").run()
            app.number_input[0].set_value(-2).run()
            app.button[0].click().run()
            assert app.error
            app.radio[0].set_value("CSV upload").run()
            assert_ok(app)
        elif page == "Model Comparison":
            assert len(app.tabs) == 3
            app.selectbox[0].select("r2").run()
            app.radio[0].set_value("Feature importance").run()
            app.radio[0].set_value("Residuals").run()
            app.checkbox[0].set_value(False).run()
            assert_ok(app)
        elif page == "Dataset & Methodology":
            app.selectbox[0].select("Health classes").run()
            app.selectbox[1].select("s20").run()
            assert_ok(app)

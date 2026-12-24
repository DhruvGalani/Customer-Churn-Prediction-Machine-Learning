from streamlit.testing.v1 import AppTest


def test_app_runs_and_reacts():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not app.exception
    before = app.metric[0].value
    app.selectbox[0].select("Two year").run()
    assert not app.exception
    assert app.metric[0].value != before

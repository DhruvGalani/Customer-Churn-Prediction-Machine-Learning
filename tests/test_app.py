from streamlit.testing.v1 import AppTest


def test_app_runs_and_reacts():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not app.exception
    before = app.metric[0].value
    app.selectbox[0].select("Two year").run()
    assert not app.exception
    assert app.metric[0].value != before


def test_switching_language_keeps_the_inputs():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.selectbox(key="contract").select("Two year").run()
    english = app.metric[0].value
    app.radio(key="lang").set_value("de").run()
    assert not app.exception
    assert app.title[0].value == "Vorhersage von Kundenabwanderung"
    assert app.selectbox(key="contract").value == "Two year"
    assert app.metric[0].value.replace(" ", "") == english

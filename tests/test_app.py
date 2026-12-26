"""Runs the page itself, with a fake model and a fake Weatherstack."""
import sys
from pathlib import Path
from unittest import mock

import requests
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).parent))
from test_bot import LONDON, answer, bot, gemma

APP = str(Path(__file__).parent.parent / "app.py")


def ask(question):
    page = AppTest.from_file(APP, default_timeout=30).run()
    page.chat_input[0].set_value(question).run()
    assert not page.exception
    return page.chat_message[-1].markdown[0].value


def test_a_question_with_a_city_gets_its_weather(gemma):
    gemma.reply = "London"
    with mock.patch("requests.get", return_value=answer(**LONDON)):
        assert "12 °C" in ask("Is it cold in London?")


def test_without_a_city_the_page_asks_for_one(gemma):
    gemma.reply = "LONDON"
    with mock.patch("requests.get") as get:
        assert "Which city" in ask("Hello, who are you?")
    get.assert_not_called()


def test_without_a_network_the_page_explains_it(gemma):
    gemma.reply = "London"
    with mock.patch("requests.get", side_effect=requests.ConnectionError("access_key=SECRET")):
        assert "could not be reached" in ask("Is it cold in London?")

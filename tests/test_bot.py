"""Tests for bot.py. The model and Weatherstack are replaced by fakes, so no weights, key or network are needed."""
import sys
import types
from pathlib import Path
from unittest import mock

import pytest
import requests

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.modules["torch"] = types.ModuleType("torch")
sys.modules["transformers"] = types.ModuleType("transformers")
for name in ("AutoTokenizer", "AutoModelForCausalLM", "pipeline"):
    setattr(sys.modules["transformers"], name, mock.MagicMock())

import bot

LONDON = {
    "location": {"name": "London", "country": "United Kingdom"},
    "current": {"weather_descriptions": ["Patchy rain nearby"], "temperature": 12, "feelslike": 8,
                "precip": 0, "wind_speed": 26, "humidity": 79},
}


@pytest.fixture
def gemma(monkeypatch):
    """A fake pipeline: set .reply, read .prompts. It answers strings and chat messages like the real one."""
    fake = types.SimpleNamespace(reply="", prompts=[])

    def pipeline(prompt, **settings):
        fake.prompts.append(prompt)
        if isinstance(prompt, str):
            return [{"generated_text": prompt + fake.reply}]
        return [{"generated_text": prompt + [{"role": "assistant", "content": fake.reply}]}]

    monkeypatch.setattr(bot, "llm_pipeline", pipeline)
    return fake


def answer(status=200, **body):
    reply = mock.Mock(status_code=status)
    reply.json.return_value = body
    return reply


def test_both_steps_send_a_chat_message(gemma):
    bot.extract_city("Is it raining in Pune?")
    bot.generate_response(LONDON, "Is it raining in London?")
    assert [p[0]["role"] for p in gemma.prompts] == ["user", "user"]


@pytest.mark.parametrize("question, reply", [
    ("Is it raining in New York?", "New York"),
    ("how hot is it in sao paulo right now", "São Paulo"),
    ("What's Mumbai's weather?", "Mumbai"),
])
def test_a_city_from_the_question_is_accepted(gemma, question, reply):
    gemma.reply = reply
    assert bot.extract_city(question) == reply


@pytest.mark.parametrize("question, reply", [
    ("Hello, who are you?", "LONDON"),
    ("Will it rain tomorrow?", "NONE"),
    ("There are none left", "NONE"),
    ("Is it windy?", ""),
    ("Is it cold in York?", "New York"),
    ("Where is the bathroom?", "Bath"),
])
def test_a_city_that_is_not_in_the_question_is_refused(gemma, question, reply):
    gemma.reply = reply
    assert bot.extract_city(question) is None


@pytest.mark.parametrize("problem", [requests.ConnectionError, requests.Timeout])
def test_a_network_error_does_not_show_the_key(monkeypatch, problem):
    monkeypatch.setattr(bot, "weather_token", "SECRET")
    with mock.patch("requests.get", side_effect=problem("/current?access_key=SECRET")):
        error = bot.get_weather("London")["error"]
    assert "could not be reached" in error and "SECRET" not in error


def test_an_unreadable_reply_is_explained():
    reply = mock.Mock(status_code=502)
    reply.json.side_effect = ValueError
    with mock.patch("requests.get", return_value=reply):
        assert "could not be reached" in bot.get_weather("London")["error"]


def test_the_reason_from_weatherstack_is_shown_for_every_status():
    with mock.patch("requests.get", return_value=answer(429, success=False, error={"info": "Rate limit reached."})):
        assert "Rate limit reached." in bot.get_weather("London")["error"]


def test_the_request_is_encrypted_limited_in_time_and_keeps_the_city_apart():
    with mock.patch("requests.get", return_value=answer(**LONDON)) as get:
        assert bot.get_weather("London&units=f") == LONDON
    assert get.call_args.args[0].startswith("https://")
    assert get.call_args.kwargs["params"]["query"] == "London&units=f"
    assert get.call_args.kwargs["timeout"]


def test_the_answer_starts_with_the_measured_values(gemma):
    gemma.reply = "Yes, take one."
    text = bot.generate_response(LONDON, "Shall I carry an umbrella in London?")
    assert text.startswith("London, United Kingdom, right now: Patchy rain nearby, 12 °C")
    assert text.endswith("Yes, take one.")


@pytest.mark.parametrize("question", [
    "Will it rain in London tomorrow?", "London forecast please", "How is London on Friday?",
    "Is it going to snow in London?", "Weather in London for the next few days", "Was London cold yesterday?",
])
def test_other_times_are_not_given_to_the_model(gemma, question):
    text = bot.generate_response(LONDON, question)
    assert text.startswith("I only know the current weather") and "12 °C" in text
    assert gemma.prompts == []


@pytest.mark.parametrize("question", ["I'm going to London, do I need a coat?", "Is the sun out in London?"])
def test_questions_about_now_are_given_to_the_model(gemma, question):
    bot.generate_response(LONDON, question)
    assert len(gemma.prompts) == 1


@pytest.mark.parametrize("sky, degrees, feels, expected", [
    ("Patchy rain nearby", 12, 8, ["It is wet", "not snowing", "not freezing", "sun is not", "cold, a jacket"]),
    ("Moderate snow", -6, -12, ["not raining", "It is snowing", "It is freezing", "very cold, a jacket"]),
    ("Sunny", 38, 43, ["not raining", "not snowing", "not freezing", "The sun is shining", "hot, no jacket"]),
])
def test_the_conclusions_are_drawn_by_the_code(gemma, sky, degrees, feels, expected):
    report = {**LONDON, "current": {**LONDON["current"], "weather_descriptions": [sky], "temperature": degrees, "feelslike": feels}}
    bot.generate_response(report, "What should I wear in London?")
    prompt = gemma.prompts[0][0]["content"]
    assert [part for part in expected if part not in prompt] == []

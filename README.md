<div align="center">

# WeatherBot

**Ask about the weather in plain words. The language model runs on your own computer.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB)
![Streamlit](https://img.shields.io/badge/Streamlit-1.46.1-FF4B4B)
![Transformers](https://img.shields.io/badge/Transformers-4.53.2-FFD21E)
![Gemma](https://img.shields.io/badge/Gemma--3-1B--it-4285F4)

[Quick start](#quick-start) · [Features](#features) · [Results](#results) · [Architecture](#architecture) · [Limitations](#limitations)

</div>

---

## Overview

A weather service wants a city name, but people ask whether they need an umbrella. WeatherBot sits in between: it finds the city in a question, gets the current weather from Weatherstack, and answers in a sentence.

Both language steps run locally on Gemma-3-1B, a model small enough for a normal computer. It is good at reading and writing sentences and bad at comparing numbers: left alone, it called 8 °C "below freezing". So the model handles the language, and ordinary code checks the city, draws the simple conclusions and prints the measured values.

> **You:** Shall I carry an umbrella in London?
>
> **Bot:** London, United Kingdom, right now: Patchy rain nearby, 12 °C (feels like 8 °C), precipitation 0 mm, wind 26 km/h, humidity 79%
>
> Yes, you should carry an umbrella as it is currently raining and you're likely to get wet.

This is a reply from a test run with a saved Weatherstack report.

## Features

| Feature | What it does | Notes |
|---|---|---|
| Questions in plain words | Finds the city in "how hot is it in sao paulo right now" | The city has to be written in the question |
| Measured values first | Every weather answer starts with the place and the values from Weatherstack | Written by code, not by the model |
| No invented forecast | Says that it only knows the current weather when asked about another time | Recognised by words such as "tomorrow" or "weekend" |
| Asks back | Asks for a city when the question has none | |
| Clear errors | Says whether the service was unreachable or refused the request | The API key is never part of the message |

## Results

The numbers come from runs on 26 December 2026 with the real model on a CPU, and each reply was read by hand. The weights were loaded in 16-bit to save memory, while the app itself uses 32-bit. The first five weather questions used a saved Weatherstack report for London, the ten new ones three hand-written reports: heat in Dubai, snow in Moscow and heavy rain in Pune.

| Step | Questions | Original version | This version |
|---|---|---|---|
| Find the city, or notice that there is none | the 8 questions used while building | 0 of 8 | 8 of 8 |
| Find the city, or notice that there is none | 8 new questions | not measured | 7 of 8 |
| Answer a question about the current weather | the 5 questions used while building | not measured | 4 of 5 |
| Answer a question about the current weather | 10 new questions | not measured | 9 of 10 |

With so few questions, these numbers show that the steps work, not how often they fail. The errors are more telling. "What's it like in NYC?" was refused, because the model wrote the name out as New York City. And in heavy rain in Pune, the bot said that you can hang your laundry outside, "as it is raining heavily".

## Architecture

```mermaid
flowchart LR
    Q["Question<br/>app.py"] --> C["Gemma finds the city<br/>bot.py"]
    C --> K["Is it in the question?<br/>bot.py"]
    K --> W["Current weather<br/>Weatherstack"]
    W --> J["Values and conclusions<br/>bot.py"]
    J --> G["Gemma writes the answer<br/>bot.py"]
    K -. "no city" .-> A["Asks for a city<br/>app.py"]
    W -. "request fails" .-> E["Explains the error<br/>bot.py"]
    J -. "question about another time" .-> N["Values only,<br/>no forecast"]
    classDef model fill:#dbeafe,stroke:#2563eb,color:#111
    classDef outside fill:#fef3c7,stroke:#d97706,color:#111
    class C,G model
    class W outside
```

Blue steps use the language model, and the yellow one leaves your computer. There is code before, between and after the two model calls, so a wrong reply is either caught or shown next to the real values.

For the question above, Gemma replies "London". The word is in the question, so it is accepted. Weatherstack sends 12 °C and "Patchy rain nearby", and the code turns that into "It is wet, an umbrella is useful". Gemma gets the values and this conclusion, and writes the sentence.

### Design decisions

| Decision | Why it fits here | What it costs |
|---|---|---|
| A city only counts if its words are in the question | Asked "Hello, who are you?", the model replied "LONDON". No prompt can rule that out, a comparison can | Short forms are refused when the model writes them out |
| Code decides what is wet, freezing or hot | Changing only the wording of the prompt gave at most 3 of 5 right answers | Fixed limits, for example "cold" up to a felt 10 °C |
| Questions about another time never reach the model | Told that there was no forecast, it predicted tomorrow's weather anyway | A word list, which unusual wording can slip past |
| Gemma gets chat messages, without randomness | It was trained on this format. With plain text it added code and invented questions | The same question always gets the same answer |

## How it handles wrong answers

| Part | Trusted to the model? | Check |
|---|---|---|
| City name | Partly | Compared with the question, and the place Weatherstack found is shown |
| Values | No | Printed by the code |
| Rain, snow, frost, warmth | No | Worked out by the code and given to the model |
| The final sentence | Yes | Only by you, against the values above it |

One question makes one Weatherstack request and up to two calls to the local model. The model costs nothing per question.

## Tech stack

| Layer | Technology | Used for |
|---|---|---|
| Interface | Streamlit 1.46.1 | Chat page |
| Model | Gemma-3-1b-it with Transformers 4.53.2 and PyTorch 2.7.1 | Finding the city, writing the answer |
| Weather data | Weatherstack API with Requests 2.32.4 | Current weather |
| Tests | pytest | Everything except the model's own quality |

## Quick start

### Prerequisites

| Need | Details |
|---|---|
| Python | 3.11 |
| Weatherstack key | From [weatherstack.com](https://weatherstack.com/). The number of requests is limited by the plan |
| Hugging Face account | Free. Accept Google's terms on the [model page](https://huggingface.co/google/gemma-3-1b-it), and create a token |
| Disk and memory | About 2 GB for the model on disk, and about 4 GB of free memory to run it on a CPU |

### Run locally

1. Clone the repository.
   ```bash
   git clone https://github.com/ChinmayKanawade10/weather-bot-enhanced.git
   cd weather-bot-enhanced
   ```
2. Create a virtual environment and install the dependencies.
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Linux and macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Log in with your Hugging Face token, and download the model into the project folder.
   ```bash
   hf auth login
   hf download google/gemma-3-1b-it --local-dir gemma-3-model
   ```
4. Create the settings file, and write your Weatherstack key into it.
   ```bash
   copy .env.example .env          # Linux and macOS: cp .env.example .env
   ```
5. Start the app.
   ```bash
   streamlit run app.py
   ```

The page opens at `http://localhost:8501`. The model is loaded when the page is first opened, so the first start takes longer.

## Usage

| Ask | What happens |
|---|---|
| Is it raining in New York? | Values for New York, and an answer |
| how hot is it in sao paulo right now | Accents and capitals do not matter |
| Will it rain in London tomorrow? | "I only know the current weather, not a forecast.", and the values for now |
| Hello, who are you? | Asks which city you mean |

## Configuration

| Variable | Required | Description | Default |
|---|---|---|---|
| `weatherstack_api` | Yes | Your Weatherstack key, in `.env` | none |

## Project structure

```text
weather-bot-enhanced/
├── app.py              # the chat page
├── bot.py              # city, weather request, conclusions, answer
├── tests/
│   ├── test_bot.py     # each step of bot.py
│   └── test_app.py     # the page itself
├── gemma-3-model/      # the model, downloaded in step 3, not in the repository
├── requirements.txt
└── .env.example
```

## Development

| Task | Command |
|---|---|
| Install the test tool | `pip install pytest` |
| Run the tests | `python -m pytest` |

The tests replace the model and Weatherstack with fakes, so they need no key, no network and no download. They cover the rules around the model, not how well it answers.

<details>
<summary>Troubleshooting</summary>

| Problem | Fix |
|---|---|
| `Detected incompatible Protobuf Gencode/Runtime versions` | A newer `sentencepiece` was installed. Run `pip install sentencepiece==0.2.0` |
| `Access to model google/gemma-3-1b-it is restricted` | Accept the terms on the model page, then `hf auth login` |
| "Weatherstack says: You have exceeded the maximum rate limitation" | Wait a moment. Two requests in the same second were enough to cause it |

</details>

## Limitations

- **Current weather only.** There is no forecast. A question about later in unusual words may still get a sentence about it, with the current values above.
- **The final sentence can be wrong.** The model is small. Trust the values in the line above it.
- **The city must be spelled out.** For short forms such as NYC, or misspelled names, the bot may ask for the city again.
- **One question at a time.** "And in Paris?" gets the weather in Paris, without knowing what was asked before.

## Credits

Built by [Chinmay Kanawade](https://github.com/ChinmayKanawade10). The language model is [Gemma 3](https://huggingface.co/google/gemma-3-1b-it) by Google, under the Gemma terms of use. Weather data comes from [Weatherstack](https://weatherstack.com/).

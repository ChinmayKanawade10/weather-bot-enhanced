import os
import re
import unicodedata

import requests
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

load_dotenv()

weather_token = os.getenv('weatherstack_api')
weather_url = 'https://api.weatherstack.com/current'

gemma_model = './gemma-3-model'

tokenizer = AutoTokenizer.from_pretrained(gemma_model)
model = AutoModelForCausalLM.from_pretrained(gemma_model, device_map="auto")

llm_pipeline = pipeline('text-generation', model=model, tokenizer=tokenizer)

# Weatherstack's "current" endpoint has no forecast, and the model makes one up when asked.
not_now = re.compile(
    r"\b(tomorrow|tonight|yesterday|later|weekend|forecast|"
    r"(mon|tues|wednes|thurs|fri|satur|sun)days?|"
    r"(next|coming|following|last) (few |couple of )?(hours?|days?|weeks?|months?)|"
    r"will it|going to (rain|snow|be))\b", re.IGNORECASE)

def run_llm(prompt, max_new_tokens):
    '''This function sends the prompt to Gemma as a chat message, which is the
    format it was trained on, and returns only its reply'''

    messages = [{"role": "user", "content": prompt}]
    output = llm_pipeline(messages, max_new_tokens=max_new_tokens, do_sample=False, top_k=None, top_p=None)

    return output[0]['generated_text'][-1]['content'].strip()

def plain_words(text):
    '''This function lowers the case and removes accents and punctuation,
    so that "São Paulo" and "sao paulo" are the same'''

    letters = unicodedata.normalize("NFKD", text.casefold())
    return re.findall(r"\w+", "".join(c for c in letters if not unicodedata.combining(c)))

def extract_city(user_query):
    '''This function uses the LLM to find the city in the user query. It returns
    None if there is no city, or if the model names one that the user did not write'''

    prompt_for_location = ('Which place does this message ask about? Reply with the place name only. '
                           f'If it names no place, reply NONE.\n\nMessage: {user_query}')

    city = run_llm(prompt_for_location, max_new_tokens=20)

    city_words = plain_words(city)
    if not city_words or city_words == ["none"]: return None
    if not set(city_words) <= set(plain_words(user_query)): return None
    return city

def get_weather(city):
    '''This function uses the weatherstack api to fetch the weather data
    about the city requested in the user query'''

    # The key is part of the request address, and requests puts that address into
    # its error messages. So those messages are never passed on.
    unreachable = {"error": "The weather service could not be reached. Please try again in a moment."}

    try:
        response = requests.get(weather_url, params={"access_key": weather_token, "query": city}, timeout=10)
        data = response.json()
    except (requests.RequestException, ValueError):
        return unreachable

    if "current" in data: return data
    if "error" in data: return {"error": f"Weatherstack says: {data['error']['info']}"}
    return unreachable

def describe_weather(weather_data):
    '''This function writes the place and the main values into one line,
    without the LLM, so that they are always as Weatherstack sent them'''

    place, now = weather_data['location'], weather_data['current']

    return (f"{place['name']}, {place['country']}, right now: {', '.join(now['weather_descriptions'])}, "
            f"{now['temperature']} °C (feels like {now['feelslike']} °C), precipitation {now['precip']} mm, "
            f"wind {now['wind_speed']} km/h, humidity {now['humidity']}%")

def judge_weather(weather_data):
    '''This function draws the simple conclusions from the values. Gemma 1B gets
    them wrong by itself: it called 8 °C "below freezing"'''

    now = weather_data['current']
    sky = ' '.join(now['weather_descriptions']).lower()
    feels = now['feelslike']

    wet = re.search(r"rain|drizzle|shower|thunder", sky) or (now['precip'] > 0 and now['temperature'] > 2)
    snow = re.search(r"snow|sleet|blizzard|ice pellets", sky)
    warmth = ("very cold" if feels <= 0 else "cold" if feels <= 10 else "cool" if feels <= 17
              else "warm" if feels <= 27 else "hot")

    return " ".join([
        "It is wet, an umbrella is useful." if wet else "It is not raining, no umbrella is needed.",
        "It is snowing." if snow else "It is not snowing.",
        "It is freezing, 0 °C or less." if now['temperature'] <= 0 else "It is not freezing.",
        "The sun is shining." if "sunny" in sky else "The sun is not shining.",
        f"It feels {warmth}, {'no jacket is needed' if feels > 17 else 'a jacket is needed'}."])

def generate_response(weather_data, user_query):
    '''This function answers the user query with the measured values, followed
    by the LLM's answer if the query is about the current weather'''

    if "error" in weather_data: return weather_data['error']

    facts = describe_weather(weather_data)

    if not_now.search(user_query):
        return f"I only know the current weather, not a forecast.\n\n{facts}"

    prompt_for_response = (f'Weather report: {facts}\n\nWhat this means: {judge_weather(weather_data)}\n\n'
                           f'Question: {user_query}\n\nAnswer in one short sentence that agrees with the report.')

    return f"{facts}\n\n{run_llm(prompt_for_response, max_new_tokens=80)}"

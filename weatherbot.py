import os
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import warnings
import kagglehub

warnings.filterwarnings("ignore")
import zipfile

zip_file_path = '/content/archive.zip' # Replace with the actual path to your zip file

try:
    with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
        zip_ref.extractall('/content/')
    print("Extraction complete.")
except zipfile.BadZipFile:
    print("Error: The file is not a valid zip file.")
except FileNotFoundError:
    print("Error: The zip file was not found.")
except Exception as e:
    print(f"An error occurred during extraction: {e}")
    # downlod from kaggle link:https://www.kaggle.com/datasets/selfishgene/historical-hourly-weather-data?resource=download&select=wind_speed.csv
# Load core CSV files
city_df = pd.read_csv("city_attributes.csv")
temperature_df = pd.read_csv("temperature.csv")
humidity_df = pd.read_csv("humidity.csv")
weather_desc_df = pd.read_csv("weather_description.csv")


# Optional: Display samples
print("Cities:", city_df.head())
print("Temperature sample:", temperature_df.head())
print("Humidity sample:", humidity_df.head())
print("Weather description sample:", weather_desc_df.head())
# Convert datetime fields to datetime objects
temperature_df['datetime'] = pd.to_datetime(temperature_df['datetime'])
humidity_df['datetime'] = pd.to_datetime(humidity_df['datetime'])
weather_desc_df['datetime'] = pd.to_datetime(weather_desc_df['datetime'])

# We'll use a selected city list for demo or all cities from city_df
cities = city_df['City'].tolist()

# Normalize column names removing spaces if any
temperature_df.columns = temperature_df.columns.str.strip()
humidity_df.columns = humidity_df.columns.str.strip()
weather_desc_df.columns = weather_desc_df.columns.str.strip()

# Function to get latest weather info by city
def get_latest_weather(city_name):
    city_name = city_name.strip()
    if city_name not in temperature_df.columns or city_name not in humidity_df.columns or city_name not in weather_desc_df.columns:
        return {"city": city_name, "weather": "unknown", "temperature": "unknown", "humidity": "unknown"}

    latest_temp = temperature_df[city_name].dropna().iloc[-1]
    latest_humidity = humidity_df[city_name].dropna().iloc[-1]
    latest_weather = weather_desc_df[city_name].dropna().iloc[-1]

    temperature_f = (latest_temp - 273.15) * 9/5 + 32  # Kelvin to Fahrenheit

    return {
        "city": city_name,
        "weather": latest_weather,
        "temperature": round(temperature_f, 2),
        "humidity": round(latest_humidity, 2)
    }
# Mock features and binary labels example to demo LSTM usage
X = np.random.rand(len(cities), 10, 1)
y = np.array([0 if city in ['Vancouver', 'Portland'] else 1 for city in cities])

lstm_model = Sequential([
    LSTM(64, input_shape=(10, 1)),
    Dropout(0.2),
    Dense(1, activation='sigmoid')
])

lstm_model.compile(optimizer=Adam(0.001), loss='binary_crossentropy', metrics=['accuracy'])
lstm_model.fit(X, y, epochs=10, verbose=1)
model_name = "google/flan-t5-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)
llm_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
def query_llm(prompt):
    inputs = tokenizer.encode(prompt, return_tensors="pt")
    outputs = llm_model.generate(inputs, max_length=100)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response

def extract_city_and_intent(query):
    prompt = (f"Extract the city name and intent from this query in JSON format. "
              f"Example output: {{'city':'CityName', 'intent':'IntentDescription'}}.\nQuery: {query}")
    response = query_llm(prompt)
    # Simple parse attempt from response string:
    import re
    city_match = re.search(r"'city'\s*:\s*'([^']+)'", response)
    intent_match = re.search(r"'intent'\s*:\s*'([^']+)'", response)
    city = city_match.group(1) if city_match else None
    intent = intent_match.group(1) if intent_match else "unknown"
    return city, intent

def correct_city_name(input_city, city_list):
    if not input_city:
        return None
    match, score, _ = process.extractOne(input_city, city_list)
    return match if score > 80 else None
#example quries
"What is the weather in Vancouver right now?"

"Tell me the current temperature and humidity in Portland."

"Is it rainy today in San Francisco?"

"Will it be sunny tomorrow in Seattle?"

"How is the weather in Los Angeles this week?"

"Compare the weather in New York and Boston."

"What is the humidity like in Las Vegas?"

"Is it going to rain next Tuesday in Phoenix?"

"Give me a summary of the weather in Albuquerque."

"What weather can I expect in San Diego this weekend?"

"Tell me about all weather info available."

"Do you have weather data for Montreal?"

"What is the forecast for Seattle tomorrow?"

"How cold is it now in Haifa?"

"Is the sky clear in Jerusalem?"

"Give me an update on weather conditions in Paris."
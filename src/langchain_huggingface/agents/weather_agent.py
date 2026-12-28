
"""Tool-calling LangChain agent that fetches live weather via the Open-Meteo API.

Requires GOOGLE_API_KEY in .env. Run: uv run src/langchain_huggingface/agents/weather_agent.py
"""

import requests

from dotenv import load_dotenv
from langchain.agents import create_agent


load_dotenv()


def get_weather(city: str) -> str:
    """Get current live weather information for a given city."""

    try:
        geo_url = "https://geocoding-api.open-meteo.com/v1/search"

        geo_params = {
            "name": city,
            "count": 1,
            "language": "en",
            "format": "json"
        }

        geo_response = requests.get(
            geo_url,
            params=geo_params,
            timeout=10
        )

        geo_response.raise_for_status()
        geo_data = geo_response.json()

        if not geo_data.get("results"):
            return f"Sorry, I couldn't find the city: {city}"

        location = geo_data["results"][0]

        latitude = location["latitude"]
        longitude = location["longitude"]
        city_name = location["name"]
        country = location.get("country", "Unknown")

        weather_url = "https://api.open-meteo.com/v1/forecast"

        weather_params = {
            "latitude": latitude,
            "longitude": longitude,
            "current": [
                "temperature_2m",
                "relative_humidity_2m",
                "apparent_temperature",
                "precipitation",
                "weather_code",
                "wind_speed_10m"
            ],
            "timezone": "auto"
        }

        weather_response = requests.get(
            weather_url,
            params=weather_params,
            timeout=10
        )

        weather_response.raise_for_status()
        weather_data = weather_response.json()

        current = weather_data["current"]

        return (
            f"Current weather in {city_name}, {country}:\n"
            f"Time: {current['time']}\n"
            f"Temperature: {current['temperature_2m']} °C\n"
            f"Feels like: {current['apparent_temperature']} °C\n"
            f"Humidity: {current['relative_humidity_2m']}%\n"
            f"Wind speed: {current['wind_speed_10m']} km/h\n"
            f"Precipitation: {current['precipitation']} mm\n"
            f"Weather code: {current['weather_code']}"
        )

    except requests.RequestException as error:
        return f"Weather service error: {error}"

    except (KeyError, IndexError, TypeError, ValueError) as error:
        return f"Unable to process weather information: {error}"


agent = create_agent(
    model="google_genai:gemini-3.5-flash-lite",
    tools=[get_weather],
    system_prompt=(
        "You are a helpful weather assistant. "
        "Use the get_weather tool whenever the user asks "
        "for current weather information. "
        "Present the returned weather information clearly. "
        "Do not invent weather measurements."
    )
)


def main() -> None:
    """Run a sample weather query through the tool-calling agent."""
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "What's the current weather in kovilpatti?"
                }
            ]
        }
    )

    print("\n----- WEATHER REPORT -----\n")
    print(result["messages"][-1].content_blocks)


if __name__ == "__main__":
    main()

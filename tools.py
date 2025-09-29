
from langchain.tools import StructuredTool

def fetch_weather_data(city: str) -> str:
    # Function body calls an external API
    if city.lower() == "mumbai":
        return "Current temperature is 30°C and humid."
    return f"Weather data for {city} not found."

weather_tool = StructuredTool.from_function(
    func=fetch_weather_data,
    name="live_weather_getter", # Custom name
    description="Fetches real-time weather information for a specified city."
)
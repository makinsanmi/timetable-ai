"""Built-in plugin: external APIs (UK bank holidays from gov.uk, Aberdeen weather from Open-Meteo)."""
from __future__ import annotations

import datetime as dt
import json

from langchain_core.tools import tool

from . import DEFAULT_HTTP_ALLOWLIST, http_get_json

PLUGIN = {"name": "external", "label": "External data (gov.uk, Open-Meteo)",
          "description": "Calls public APIs: UK bank holidays (gov.uk) and the Aberdeen weather forecast "
                         "(Open-Meteo). No API key needed.",
          "roles": None, "external": True, "hitl": False, "tools": ["uk_bank_holidays", "aberdeen_weather"]}

ABERDEEN = (57.1497, -2.0943)
WMO = {0: "clear", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "rime fog", 51: "light drizzle",
       53: "drizzle", 55: "heavy drizzle", 61: "light rain", 63: "rain", 65: "heavy rain", 71: "light snow",
       73: "snow", 75: "heavy snow", 80: "rain showers", 81: "heavy showers", 82: "violent showers",
       85: "snow showers", 95: "thunderstorm"}


def bank_holidays(region: str = "scotland", year: int | None = None) -> list[dict]:
    data = http_get_json("https://www.gov.uk/bank-holidays.json", DEFAULT_HTTP_ALLOWLIST, ttl=86400)
    events = data[region]["events"]
    if year:
        events = [e for e in events if e["date"].startswith(str(year))]
    return [{"date": e["date"], "weekday": dt.date.fromisoformat(e["date"]).strftime("%a"), "title": e["title"]}
            for e in events]


def weather(days: int = 3) -> list[dict]:
    url = ("https://api.open-meteo.com/v1/forecast?latitude=%s&longitude=%s&timezone=Europe%%2FLondon"
           "&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max"
           "&forecast_days=%d" % (ABERDEEN[0], ABERDEEN[1], max(1, min(days, 7))))
    d = http_get_json(url, DEFAULT_HTTP_ALLOWLIST, ttl=3600)["daily"]
    return [{"date": d["time"][i], "weekday": dt.date.fromisoformat(d["time"][i]).strftime("%a"),
             "conditions": WMO.get(d["weather_code"][i], str(d["weather_code"][i])),
             "max_c": d["temperature_2m_max"][i], "min_c": d["temperature_2m_min"][i],
             "rain_mm": d["precipitation_sum"][i], "wind_kmh": d["wind_speed_10m_max"][i]}
            for i in range(len(d["time"]))]


def make_tools(env):
    @tool
    def uk_bank_holidays(region: str = "scotland", year: int = 0) -> str:
        """Official UK bank holidays from gov.uk. region: scotland, england-and-wales or northern-ireland.
        year: e.g. 2027 (0 = all years available). Use this to check whether a teaching day is a public holiday."""
        try:
            hol = bank_holidays(region, year or None)
        except KeyError:
            return "region must be scotland, england-and-wales or northern-ireland"
        except Exception as e:
            return f"gov.uk could not be reached: {e}"
        today = dt.date.today().isoformat()
        upcoming = [h for h in hol if h["date"] >= today] if not year else hol
        return json.dumps(upcoming[:20]) + "\n(source: gov.uk bank holidays API)"

    @tool
    def aberdeen_weather(days: int = 3) -> str:
        """Daily weather forecast for Aberdeen (RGU Garthdee campus) for the next 1-7 days from Open-Meteo:
        conditions, temperatures, rain and wind. Useful for travel or outdoor-activity questions."""
        try:
            return json.dumps(weather(days)) + "\n(source: Open-Meteo forecast API)"
        except Exception as e:
            return f"Open-Meteo could not be reached: {e}"

    return [uk_bank_holidays, aberdeen_weather]

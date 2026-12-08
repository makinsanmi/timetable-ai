"""Example custom plugin (drop-in file). Delete this file, or disable it in Developer settings, to remove it.

Any .py file in this folder that defines PLUGIN and make_tools(env) is loaded when an admin presses
"Reload plugins". `env.ctx` gives access to the dataset (env.ctx.ds) and the live timetable (env.ctx.assignments()).
"""
import json

from langchain_core.tools import tool

PLUGIN = {"name": "room_finder", "label": "Empty room finder",
          "description": "Finds rooms that are free at a given time and seat at least N people.",
          "roles": None, "external": False, "hitl": False, "tools": ["find_empty_room"]}

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]


def make_tools(env):
    ctx = env.ctx

    @tool
    def find_empty_room(day: str, start_hour: int, hours: int = 1, seats: int = 1) -> str:
        """Rooms that are free on `day` (Mon..Fri) from start_hour for `hours` hours and seat at least `seats`."""
        d = [x.lower() for x in DAYS].index(day[:3].lower())
        need = set(range(start_hour, start_hour + hours))
        busy = {r for a in ctx.assignments() if a.day == d and need & set(range(a.start, a.end)) for r in a.rooms}
        free = [{"room": r.name, "seats": r.capacity} for r in ctx.ds.rooms
                if r.name not in busy and r.capacity >= seats]
        return json.dumps(free) if free else "No room is free then."

    return [find_empty_room]

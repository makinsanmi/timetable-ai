"""Command line: python -m timetabler.cli {solve,export,learn} [--time 30]"""
from __future__ import annotations

import argparse
import json

from .agents.pipeline import Agents, run_pipeline
from .ingest import load_docx
from .memory import LongTermMemory
from .model import Scenario


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["solve", "export", "learn"])
    p.add_argument("--time", type=float, default=30.0)
    p.add_argument("--out", default="timetable.json")
    a = p.parse_args()
    ds, mem = load_docx(), LongTermMemory()
    if a.cmd == "solve":
        st = run_pipeline(ds, mem, Scenario(time_limit_s=a.time),
                          on_step=lambda n, s: print(f"  ✓ {n}"))
        print(json.dumps(st["summary"], indent=2))
        print(json.dumps(st.get("kpis", {}), indent=2))
    elif a.cmd == "export":
        from .bundle import make_bundle
        json.dump(make_bundle(ds, mem, mem.latest_run()) | {"static": True}, open(a.out, "w"))
        print("wrote", a.out)
    else:
        print(json.dumps(Agents(ds, mem).learn_from_feedback(), indent=2))


if __name__ == "__main__":
    main()

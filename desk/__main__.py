"""Command line: `python -m desk run` (batch research + outputs) and `python -m desk serve` (web app + live feed)."""
from __future__ import annotations

import argparse
import json
import time

from .data import load
from .llm import LLM
from .pipeline import Desk


def main() -> None:
    ap = argparse.ArgumentParser(prog="desk")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "serve"):
        p = sub.add_parser(name)
        p.add_argument("--data", default="data")
        p.add_argument("--rounds", type=int, default=2, help="debate rounds (2 = views + challenges)")
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--companies", nargs="*")
    sub.choices["run"].add_argument("--out", default="outputs")
    sub.choices["serve"].add_argument("--port", type=int)
    a = ap.parse_args()

    t0 = time.time()
    desk = Desk(load(a.data), LLM(), rounds=a.rounds, workers=a.workers)
    print(f"as of {desk.as_of.date()}: {len(desk.companies)} companies; calibration k={desk.calibration['k']}")
    if a.cmd == "run":
        desk.run_all(a.companies)
        desk.write_outputs(a.out)
        print(json.dumps({"seconds": round(time.time() - t0, 1), "usage": desk.llm.usage,
                          "portfolio_checks": desk.portfolio["checks"]}, indent=1))
    else:
        desk.run_all(a.companies, emit=lambda m: None)
        from .app import serve
        serve(desk, port=a.port)


if __name__ == "__main__":
    main()

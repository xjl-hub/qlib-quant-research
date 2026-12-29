import argparse
import logging

from quantlab.data import QlibDataBuilder
from quantlab.data.schema import ADJUST_TYPES

TARGETS = {
    "calendar": "write_calendar",
    "instruments": "write_instruments",
    "quotes": "write_quotes",
    "risk_model": "write_risk_model",
    "weights": "write_weights",
}


def main():
    p = argparse.ArgumentParser(description="Build local Qlib data from Parquet")
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--output-dir", default="data/qlib")
    p.add_argument("--target", choices=["all", *TARGETS], default="all")
    p.add_argument("--adjust-type", choices=ADJUST_TYPES, default="pre")
    p.add_argument("--symbols", nargs="+")
    p.add_argument("--indices", nargs="+")
    p.add_argument("--start-time")
    p.add_argument("--end-time")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    risk = a.target == "risk_model"
    if risk:
        a.start_time = a.start_time or "2024-09-30"
        a.indices = a.indices or ["000985.XSHG"]
    b = QlibDataBuilder(a.raw_dir, a.output_dir)
    when = dict(start_time=a.start_time, end_time=a.end_time)
    if a.target == "all":
        b.build(a.adjust_type, a.symbols, a.indices, **when)
    else:
        getattr(b, TARGETS[a.target])(b.plan(a.adjust_type, a.symbols, a.indices, **when))
    if a.verify:
        b.verify()


if __name__ == "__main__":
    main()

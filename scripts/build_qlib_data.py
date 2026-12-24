import argparse
import logging

from quantlab.data import QlibDataBuilder


def main():
    p = argparse.ArgumentParser(description="Build local Qlib data from Parquet")
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--output-dir", default="data/qlib")
    p.add_argument(
        "--target", choices=["all", "calendar", "stocks", "indices", "instruments", "weights"], default="all"
    )
    p.add_argument("--adjust-type", choices=["pre", "post"], default="pre")
    p.add_argument("--symbols", nargs="+")
    p.add_argument("--indices", nargs="+")
    p.add_argument("--start-time")
    p.add_argument("--end-time")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    b = QlibDataBuilder(a.raw_dir, a.output_dir)
    when = dict(start_time=a.start_time, end_time=a.end_time)
    match a.target:
        case "all":
            b.build(a.adjust_type, a.symbols, a.indices, **when)
        case "calendar":
            b.build_calendar(**when)
        case "stocks":
            b.build_stock_features(a.adjust_type, a.symbols, **when)
        case "indices":
            b.build_index_features(a.indices, **when)
        case "instruments":
            b.build_instruments(a.symbols, a.indices, **when)
        case "weights":
            b.build_index_weights(a.indices, symbols=a.symbols, **when)
    if a.verify:
        b.verify()


if __name__ == "__main__":
    main()

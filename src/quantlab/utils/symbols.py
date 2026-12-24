import re

MARKETS = {"XSHG": "SH", "XSHE": "SZ"}


def to_qlib_symbol(symbol):
    match = re.fullmatch(r"([0-9]{6})\.(XSHG|XSHE)", symbol)
    if not match:
        raise ValueError(symbol)
    return MARKETS[match[2]] + match[1]


def from_qlib_symbol(symbol):
    if not re.fullmatch(r"(SH|SZ)[0-9]{6}", symbol):
        raise ValueError(symbol)
    return symbol[2:] + "." + {v: k for k, v in MARKETS.items()}[symbol[:2]]

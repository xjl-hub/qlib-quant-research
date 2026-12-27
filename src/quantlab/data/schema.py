"""Qlib 行情库的存储格式：字段与命名契约，以及 bin 编解码。"""

import numpy as np

# ---- 字段与命名契约 ----

# 复权方式：raw bars 的 adjust_type 分区取值
ADJUST_TYPES = ("pre", "post", "none")
# 写入 Qlib 的行情字段 → 原始 Parquet 列名；raw 的 avg 按 Qlib 约定存为 vwap
QUOTE_FIELDS = {
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "volume": "volume",
    "amount": "amount",
    "vwap": "avg",
    "high_limit": "high_limit",
    "low_limit": "low_limit",
    "paused": "paused",
}
# 每个 instrument 目录下的行情 bin 字段；factor 的取值由复权方式决定
QUOTE_BINS = (*QUOTE_FIELDS, "factor")
# 前复权/后复权行情与指数不再复权，因子恒为该值；未复权行情写入 raw 的逐日 factor。
# Qlib 只有在 factor 存在时才按 trade_unit 取整。
ADJUSTED_FACTOR = 1.0
# raw 指数代码 → Qlib 指数名，成分文件与权重字段名都用它
INDEX_NAMES = {"000300.XSHG": "csi300", "000905.XSHG": "csi500", "000852.XSHG": "csi1000", "000985.XSHG": "csi_all"}
# bin 文件名 = 字段名 + BIN_SUFFIX；指数成分权重字段名 = 指数名 + WEIGHT_SUFFIX
BIN_DTYPE = "<f4"
BIN_SUFFIX = ".day.bin"
WEIGHT_SUFFIX = "_weight"


# ---- bin 编解码 ----


def write_bin(path, start, values):
    """Write one stored field as a Qlib day bin: the calendar start index followed by float32 values."""
    np.r_[start, values].astype(BIN_DTYPE).tofile(path)


def read_bin(path):
    """Read a day bin into its calendar start index and float32 values."""
    data = np.fromfile(path, dtype=BIN_DTYPE)
    return int(data[0]), data[1:]

"""使用 Spark 统计 iPinYou 类别字段的不同取值数量。"""

import argparse
import json
import time

from pyspark.sql import SparkSession, functions as F


FEATURE_FIELDS = [
    "weekday",
    "hour",
    "IP",
    "region",
    "city",
    "adexchange",
    "domain",
    "slotid",
    "slotwidth",
    "slotheight",
    "slotvisibility",
    "slotformat",
    "creative",
    "advertiser",
    "useragent",
    "slotprice",
]


def count_vocabularies(spark, csv_path, fields):
    """按字符串口径统计各字段的全局不同取值数量。"""
    # 禁用类型推断，避免类别字段被转换为数值后改变统计口径。
    frame = (
        spark.read.option("header", True)
        .option("inferSchema", False)
        .csv(csv_path)
    )

    missing = [field for field in fields if field not in frame.columns]
    if missing:
        raise ValueError(f"输入文件缺少字段: {', '.join(missing)}")

    vocab_sizes = {}
    for field in fields:
        # distinct 会合并不同分区中的相同取值，因此该步骤会触发 Shuffle。
        values = (
            frame.select(F.col(field).cast("string").alias("value"))
            .where(F.col("value").isNotNull())
        )
        vocab_sizes[field] = values.distinct().count()
    return vocab_sizes


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="带表头的 iPinYou CSV 文件")
    parser.add_argument("--workers", type=int, default=8, help="local 模式工作线程数")
    parser.add_argument(
        "--shuffle-partitions",
        type=int,
        default=32,
        help="spark.sql.shuffle.partitions",
    )
    parser.add_argument("--driver-memory", default="6g", help="Spark Driver 内存")
    parser.add_argument(
        "--fields",
        nargs="+",
        default=FEATURE_FIELDS,
        help="需要统计的字段，默认使用论文中的 16 个特征字段",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers 必须为正整数")
    if args.shuffle_partitions < 1:
        raise ValueError("--shuffle-partitions 必须为正整数")

    # 只将线程数和 Shuffle 分区数作为并行度变量，其余统计逻辑保持一致。
    spark = (
        SparkSession.builder.master(f"local[{args.workers}]")
        .config("spark.sql.shuffle.partitions", args.shuffle_partitions)
        .config("spark.driver.memory", args.driver_memory)
        .appName("ipinyou-vocabulary-statistics")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    try:
        started = time.perf_counter()
        vocab_sizes = count_vocabularies(spark, args.input, args.fields)
        elapsed = time.perf_counter() - started
        result = {
            "input": args.input,
            "workers": args.workers,
            "shuffle_partitions": args.shuffle_partitions,
            "vocabulary_sizes": vocab_sizes,
            "vocabulary_total": sum(vocab_sizes.values()),
            "job_seconds": round(elapsed, 3),
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

"""Typed batch writer usable by RPC and future synthetic-event producers."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .schema import SCHEMA


class ParquetSink:
    """Accept positional rows in schema order, excluding the network field."""

    def __init__(self, path, tables, network="solana-mainnet", batch_size=16384):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.network = network
        self.batch_size = batch_size
        self.buffers = {name: [] for name in tables}
        self.writers = {
            name: pq.ParquetWriter(self.path / f"{name}.parquet", SCHEMA[name].arrow,
                                   compression="zstd", compression_level=3)
            for name in tables
        }

    def put(self, name, *values):
        self.buffers[name].append((self.network, *values))
        if len(self.buffers[name]) >= self.batch_size:
            self.flush(name)

    def flush(self, name):
        rows = self.buffers[name]
        if rows:
            schema = SCHEMA[name].arrow
            arrays = [pa.array(col, type=field.type) for field, col in
                      zip(schema, zip(*rows, strict=True), strict=True)]
            for field, array in zip(schema, arrays, strict=True):
                if not field.nullable and array.null_count:
                    raise ValueError(f"{name}.{field.name}: required value missing")
            self.writers[name].write_table(pa.Table.from_arrays(arrays, schema=schema))
            rows.clear()

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        try:
            if kind is None:
                for name in self.buffers:
                    self.flush(name)
        finally:
            for writer in self.writers.values():
                writer.close()


def export_query(db, query, path, name):
    """Stable key order is supplied by caller; enforce declared Arrow schema."""
    schema = SCHEMA[name].arrow
    with pq.ParquetWriter(path / f"{name}.parquet", schema, compression="zstd",
                          compression_level=3) as writer:
        reader = db.execute(query).fetch_record_batch(65536)
        for batch in reader:
            table = pa.Table.from_batches([batch]).cast(schema)
            for field in schema:
                if not field.nullable and table[field.name].null_count:
                    raise ValueError(f"{name}.{field.name}: required value missing")
            writer.write_table(table)

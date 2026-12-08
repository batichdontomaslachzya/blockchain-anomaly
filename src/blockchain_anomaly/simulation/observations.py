"""Label-blind transaction-cluster missingness; truth is never modified."""
from hashlib import sha256
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from blockchain_anomaly.normalization.schema import OBSERVED, SCHEMA

from .experiment import manifest

RATES = (10, 25, 50)
# Missingness is applied to nullable measurement fields, not keys or reference identity.
MASK_FIELDS = {
    "transactions": ("block_time", "fee_atoms", "signer_count"),
    "transaction_accounts": ("signer", "writable"),
    "instructions": ("operation",),
    "transfers": ("amount_atoms", "decimals", "expected_fee_atoms"),
    "authority_changes": ("allowance_atoms", "decimals"),
    "balance_changes": ("pre_atoms", "post_atoms", "delta_atoms", "pre_decimals",
                        "post_decimals"),
    "swaps": ("specified_in_atoms", "specified_out_atoms", "minimum_out_atoms",
              "maximum_in_atoms", "actual_in_atoms", "actual_out_atoms", "fee_atoms"),
}
LIFETIME = ("first_seen_slot", "last_seen_slot", "first_seen_at", "last_seen_at")


def selected(ids, seed, mode, rate):
    ranked = sorted(ids, key=lambda k: sha256(f"{seed}:{mode}:{k}".encode()).digest())
    return ranked[:len(ranked)*rate//100]


def membership(table, ids, key="tx_id"):
    return pc.is_in(table[key], value_set=pa.array(ids, type=pa.string()))


def replace_column(table, name, values):
    index = table.schema.get_field_index(name)
    return table.set_column(index, table.schema.field(index), values)


def dimension_views(tables, mode):
    # Dimension identifiers/lifetimes must not expose transactions missing from a view.
    # The complete registries remain in the full corpus, separate from partial views.
    if mode == "events":
        account_ids = pc.unique(tables["transaction_accounts"]["account_id"]).to_pylist()
        program_ids = pc.unique(tables["instructions"]["program_id"]).to_pylist()
        tables["accounts"] = tables["accounts"].filter(
            membership(tables["accounts"], account_ids, "account_id"))
        tables["programs"] = tables["programs"].filter(
            membership(tables["programs"], program_ids, "program_id"))
        # All mint references must resolve, including those from failed instructions.
        mints = set()
        for name, fields in (("transfers", ("mint",)), ("balance_changes", ("mint",)),
                             ("swaps", ("mint_in", "mint_out"))):
            for field in fields:
                mints.update(x for x in pc.unique(tables[name][field]).to_pylist() if x)
        assets = tables["assets"]
        tables["assets"] = assets.filter(membership(assets, sorted(mints | {"native"}),
                                                   "asset_id"))
        # Retain mint-account references even if the mint was not an explicit operand.
        original = tables["accounts"]
        if not mints <= set(original["account_id"].to_pylist()):
            raise AssertionError("Missing referenced mint account")
    # Lifetime is a derived, non-predictive dimension field. Null it in all partial views
    # rather than retaining information about hidden events or hidden timestamps.
    for name in ("accounts", "programs"):
        for field in LIFETIME:
            table = tables[name]
            tables[name] = replace_column(table, field,
                                          pa.nulls(len(table), type=table.schema.field(field).type))
    return tables


def check_references(tables):
    from blockchain_anomaly.normalization.schema import REFERENCES
    for name, table in tables.items():
        spec = SCHEMA[name]
        if not table.schema.equals(spec.arrow):
            raise AssertionError(f"Schema differs: {name}")
        for field in spec.arrow:
            if not field.nullable and table[field.name].null_count:
                raise AssertionError(f"Missing required field: {name}.{field.name}")
        keys = zip(*(table[key].to_pylist() for key in spec.primary_key), strict=True)
        if len(set(keys)) != len(table):
            raise AssertionError(f"Duplicate key: {name}")
        for local, target, remote in REFERENCES.get(name, ()):
            if target not in tables:
                continue
            right = set(zip(*(tables[target][key].to_pylist() for key in remote), strict=True))
            for key in zip(*(table[field].to_pylist() for field in local), strict=True):
                if None not in key and key not in right:
                    raise AssertionError(f"Broken reference: {name}.{local}")


def make_variants(full, destination, seed):
    full, destination = Path(full), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    before = manifest(full)
    originals = {name: pq.read_table(full/"observed"/f"{name}.parquet") for name in OBSERVED}
    coverage = pq.read_table(full/"metadata/observation_coverage.parquet")
    ids = originals["transactions"]["tx_id"].to_pylist()
    network = originals["transactions"]["network"][0].as_py()
    result = []
    for mode in ("events", "fields"):
        for rate in RATES:
            mask = selected(ids, seed, mode, rate)
            path = destination/f"{mode}-{rate}"
            observed, metadata = path/"observed", path/"metadata"
            observed.mkdir(parents=True)
            metadata.mkdir()
            tables, lost, eligible = {}, 0, 0
            for name, original in originals.items():
                table = original
                if "tx_id" in original.column_names:
                    hit = membership(original, mask)
                    if mode == "events":
                        table = original.filter(pc.invert(hit))
                    else:
                        for field in MASK_FIELDS.get(name, ()):
                            assert original.schema.field(field).nullable
                            values = original[field]
                            eligible += len(values)-values.null_count
                            masked = pc.if_else(hit, pa.scalar(None, type=values.type), values)
                            lost += masked.null_count-values.null_count
                            table = replace_column(table, field, masked)
                tables[name] = table
            tables = dimension_views(tables, mode)
            check_references(tables)
            for name, table in tables.items():
                file = observed/f"{name}.parquet"
                pq.write_table(table, file, compression="zstd", compression_level=3)
                if not pq.read_table(file).equals(table):
                    raise AssertionError("Observation export differs")
            if mode == "events":
                cv = coverage.filter(pc.invert(membership(coverage, mask)))
            else:
                cv = coverage
                hit = membership(coverage, mask)
                for field in ("has_native_balances", "has_token_balances", "has_meta"):
                    cv = replace_column(cv, field, pc.if_else(hit, False, cv[field]))
            pq.write_table(cv, metadata/"observation_coverage.parquet", compression="zstd")
            flags = pa.table({"network": pa.array([network]*len(mask), type=pa.string()),
                              "tx_id": pa.array(mask, type=pa.string()),
                              "observation_status": pa.array(
                                  ["missing_event" if mode == "events" else "missing_fields"]
                                  *len(mask), type=pa.string())})
            pq.write_table(flags, metadata/"masked_transactions.parquet", compression="zstd")
            actual = set(tables["transactions"]["tx_id"].to_pylist())
            expected = set(ids)-set(mask) if mode == "events" else set(ids)
            if actual != expected or set(cv["tx_id"].to_pylist()) != expected:
                raise AssertionError("Incorrect missing event membership")
            result.append(dict(mode=mode, rate=rate, masked_transactions=len(mask),
                               observed_transactions=len(actual), total_transactions=len(ids),
                               eligible_nonnull_fields=eligible, removed_nonnull_fields=lost,
                               observed_field_fraction=(1-lost/eligible if eligible else None),
                               observed_rows=sum(len(v) for v in tables.values())))
    if manifest(full) != before:
        raise AssertionError("Full observations or truth were modified")
    return result

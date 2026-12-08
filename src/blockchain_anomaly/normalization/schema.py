"""Network-independent typed tables. IDs are scoped by dataset and network."""
from dataclasses import dataclass

import pyarrow as pa

TYPES = {
    "s":pa.string(),"i":pa.int64(),"u":pa.uint64(),"b":pa.bool_(),
    "a":pa.decimal128(38,0),"t":pa.timestamp("us",tz="UTC"),"d":pa.date32(),
    "ls":pa.list_(pa.string()),"li":pa.list_(pa.int64()),
}


@dataclass(frozen=True)
class Table:
    arrow: pa.Schema
    primary_key: tuple[str,...]
    object_key: tuple[str,...]
    temporal: str | None


def spec(fields, key, obj=None, ts=None):
    primary=("network",*key.split())
    columns=[pa.field("network",TYPES["s"],nullable=False)]
    for field in fields.split():
        name,dtype=field.split(":")
        required=name in primary or dtype.endswith("!")
        columns.append(pa.field(name,TYPES[dtype.rstrip("!")],nullable=not required))
    return Table(pa.schema(columns),primary,("network",*(obj or key).split()),ts)


SCHEMA = {
    "transactions":spec(
        "tx_id:s slot:u block_time:t tx_index:i version:s execution_status:s! error_json:s "
        "fee_atoms:a "
        "compute_units:u cost_units:u block_hash:s recent_blockhash:s signer_count:i signatures:ls "
        "log_messages:ls alt_status:s! instruction_status:s!","tx_id",ts="block_time"),
    "accounts":spec(
        "account_id:s account_type:s! evidence_types:ls! first_seen_slot:u last_seen_slot:u "
        "first_seen_at:t last_seen_at:t",
        "account_id",ts="first_seen_at"),
    "transaction_accounts":spec(
        "tx_id:s account_index:i account_id:s signer:b writable:b key_source:s! "
        "lookup_table:s lookup_index:i",
        "tx_id account_index","account_id"),
    "instructions":spec(
        "tx_id:s instruction_id:s outer_index:i! inner_index:i parent_instruction_id:s "
        "stack_height:i program_id:s "
        "raw_program_index:i raw_data:s data_encoding:s raw_parsed_json:s parse_status:s! "
        "operation:s outcome:s!",
        "tx_id instruction_id","tx_id instruction_id"),
    "instruction_accounts":spec(
        "tx_id:s instruction_id:s ordinal:i transaction_account_index:i account_id:s",
        "tx_id instruction_id ordinal","account_id"),
    "transfers":spec(
        "tx_id:s instruction_id:s event_index:i program_id:s operation:s! source_account:s "
        "destination_account:s "
        "mint:s asset_type:s! amount_atoms:a decimals:i authority:s expected_fee_atoms:a "
        "outcome:s!",
        "tx_id instruction_id event_index"),
    "authority_changes":spec(
        "tx_id:s instruction_id:s event_index:i program_id:s operation:s! target_account:s "
        "old_authority:s "
        "new_authority:s authority_type:s! allowance_atoms:a decimals:i outcome:s!",
        "tx_id instruction_id event_index"),
    "swaps":spec(
        "tx_id:s swap_id:s instruction_id:s program_id:s pool:s actor:s operation:s! "
        "mint_in:s mint_out:s "
        "specified_in_atoms:a specified_out_atoms:a minimum_out_atoms:a maximum_in_atoms:a "
        "actual_in_atoms:a actual_out_atoms:a fee_atoms:a outcome:s! amount_evidence:s! "
        "source_details_json:s",
        "tx_id swap_id"),
    "programs":spec(
        "program_id:s program_name:s decoder_supported:b! first_seen_slot:u last_seen_slot:u "
        "first_seen_at:t last_seen_at:t",
        "program_id",ts="first_seen_at"),
    "balance_changes":spec(
        "tx_id:s balance_id:s account_index:i account_id:s asset_type:s! mint:s "
        "pre_atoms:a post_atoms:a delta_atoms:a pre_decimals:i post_decimals:i "
        "pre_owner:s post_owner:s pre_program:s post_program:s reported_pre:s reported_post:s"
        " amount_evidence:s!",
        "tx_id balance_id","account_id"),
    "labels":spec(
        "label_id:s subject_tx_id:s observed_tx_id:s label_kind:s! label_value:s! confidence:s! "
        "source_path:s! source_locator:s! annotation_json:s","label_id","subject_tx_id"),
    "episodes":spec(
        "episode_id:s source_path:s! offset_bytes:u! length_bytes:u! event_date:d! "
        "category:s! program_category:s! "
        "bot:s bot_back:s pool:s mint_in:s mint_out:s front_slot:u! back_slot:u! "
        "profitable:b! alternate_wallet:b! "
        "quality_status:s! legs_expected:i! legs_observed:i! coverage_status:s! "
        "reported_amounts_json:s!","episode_id",ts="event_date"),
    "episode_transactions":spec(
        "episode_id:s role:s role_index:i subject_tx_id:s! observed_tx_id:s source_slot:u! "
        "source_tx_index:i! "
        "slot_agrees:b position_agrees:b","episode_id role role_index","subject_tx_id"),
    "history_coverage":spec(
        "history_id:s record_kind:s! address:s! anchor_tx_id:s! observed_anchor_tx_id:s "
        "anchor_episode_id:s family:s "
        "anchor_slot:u! anchor_time:t! window_days:i window_start:t window_end:t "
        "subject_tx_id:s observed_tx_id:s "
        "subject_slot:u subject_time:t status:s observed_count:i lower_bound_reached:b "
        "earliest_returned:t "
        "listed_in_window:b detail_selected:b source_path:s! source_locator:s! evidence_json:s",
        "history_id","address",ts="anchor_time"),
    "provenance":spec(
        "source_path:s source_locator:s source_kind:s! entity_type:s! entity_id:s observed_tx_id:s "
        "source_slot:u source_time:t source_tx_index:i body_sha256:s status:s "
        "source_details_json:s",
        "source_path source_locator","entity_id",ts="source_time"),
}

# Coverage, labels, publisher episodes, provenance and global dimension lifetimes
# are metadata, not permissible predictive fields.
SCHEMA["assets"] = spec(
    "asset_id:s asset_type:s! mint:s decimals:i", "asset_id")
SCHEMA["observation_coverage"] = spec(
    "tx_id:s observations:i! has_accounts:b! has_instructions:b! has_meta:b! "
    "has_native_balances:b! has_token_balances:b! has_inner:b! has_logs:b! "
    "status:s! conflict_fields:ls! parser_status:s!", "tx_id")
OBSERVED = (
    "transactions", "accounts", "transaction_accounts", "instructions",
    "instruction_accounts", "programs", "assets", "transfers",
    "authority_changes", "balance_changes", "swaps",
)
METADATA = (
    "episodes", "episode_transactions", "labels", "provenance",
    "observation_coverage", "history_coverage",
)
QUARANTINE = ("episodes", "episode_transactions", "provenance")
# Nullable references are checked only when present. Publisher subject IDs are not FKs.
REFERENCES = {
    "transaction_accounts": [
        (("tx_id",), "transactions", ("tx_id",)),
        (("account_id",), "accounts", ("account_id",)),
    ],
    "instructions": [
        (("tx_id",), "transactions", ("tx_id",)),
        (("program_id",), "programs", ("program_id",)),
        (("tx_id", "parent_instruction_id"), "instructions", ("tx_id", "instruction_id")),
    ],
    "instruction_accounts": [
        (("tx_id", "instruction_id"), "instructions", ("tx_id", "instruction_id")),
        (("account_id",), "accounts", ("account_id",)),
    ],
    "transfers": [
        (("tx_id", "instruction_id"), "instructions", ("tx_id", "instruction_id")),
    ],
    "authority_changes": [
        (("tx_id", "instruction_id"), "instructions", ("tx_id", "instruction_id")),
    ],
    "swaps": [
        (("tx_id", "instruction_id"), "instructions", ("tx_id", "instruction_id")),
    ],
    "balance_changes": [(("tx_id",), "transactions", ("tx_id",))],
    "labels": [(("observed_tx_id",), "transactions", ("tx_id",))],
    "episode_transactions": [
        (("episode_id",), "episodes", ("episode_id",)),
        (("observed_tx_id",), "transactions", ("tx_id",)),
    ],
    "observation_coverage": [(("tx_id",), "transactions", ("tx_id",))],
    "history_coverage": [
        (("observed_tx_id",), "transactions", ("tx_id",)),
        (("observed_anchor_tx_id",), "transactions", ("tx_id",)),
    ],
    "provenance": [(("observed_tx_id",), "transactions", ("tx_id",))],
}
# Observed account, program and asset references are kept distinct from publisher IDs.
for _table, _fields in {
    "transaction_accounts": ("lookup_table",),
    "transfers": ("source_account", "destination_account", "authority"),
    "authority_changes": ("target_account", "old_authority", "new_authority"),
    "balance_changes": ("account_id",),
    "swaps": ("pool", "actor"),
    "assets": ("mint",),
}.items():
    REFERENCES.setdefault(_table, []).extend(
        ((field,), "accounts", ("account_id",)) for field in _fields)
for _table in ("transfers", "authority_changes", "swaps"):
    REFERENCES[_table].append((("program_id",), "programs", ("program_id",)))
for _table, _fields in {"transfers": ("mint",), "balance_changes": ("mint",),
                        "swaps": ("mint_in", "mint_out")}.items():
    REFERENCES[_table].extend(((field,), "assets", ("asset_id",)) for field in _fields)

DESCRIPTIONS = {
    "transactions": "Observed transaction envelope; slot and tx_index are ledger order.",
    "accounts": "Observed address registry; aggregate roles/lifetimes are metadata.",
    "transaction_accounts": "Compiled account positions, flags and lookup evidence.",
    "instructions": "Outer and CPI instruction event, stable key, intent and outcome.",
    "instruction_accounts": "Ordered account operands of an instruction.",
    "programs": "Observed invoked program registry; aggregate lifetimes are metadata.",
    "assets": "Native or observed token mint; decimals null when unknown/conflicting.",
    "transfers": "Decoded operations with encoded amounts; settlement is separate.",
    "authority_changes": "Decoded authority/delegate operations, not inferred identity.",
    "balance_changes": "Observed pre/post account balances; not inferred transfer edges.",
    "swaps": "Decoded DEX intent; actual amounts require attributable execution evidence.",
    "episodes": "Publisher episodes and coverage; not predictive input.",
    "episode_transactions": "Publisher role and position, separately linked to observation.",
    "labels": "Publisher/control annotations; not independently verified truth.",
    "provenance": "Source locators and evidence hashes; excluded from predictors.",
    "observation_coverage": "RPC field availability, duplication and conflicts.",
    "history_coverage": "Selection-dependent listing/window coverage; incomplete history.",
}
def schema_catalog():
    result = {}
    for name, table in SCHEMA.items():
        fields = []
        for field in table.arrow:
            column = field.name
            units = ("integer atomic units of the row asset" if column.endswith("_atoms")
                     else "UTC microseconds" if str(field.type).startswith("timestamp")
                     else "ledger slot" if column.endswith("slot")
                     else "zero-based ordinal" if column.endswith("index") else None)
            if name == "transactions" and column == "fee_atoms":
                units = "lamports (native SOL atomic units)"
            elif name == "swaps" and column.endswith("_atoms"):
                units = ("atomic units of mint_in" if "in_atoms" in column
                         else "atomic units of mint_out" if "out_atoms" in column
                         else "atomic units of evidenced fee asset; unknown until attributed")
            elif name == "authority_changes" and column == "allowance_atoms":
                units = "atomic units of target token account asset; mint may be unknown"
            elif column in ("compute_units", "cost_units"):
                units = "RPC compute/cost units"
            elif column == "offset_bytes" or column == "length_bytes":
                units = "bytes"
            fields.append(dict(name=column, type=str(field.type), nullable=field.nullable,
                               units=units, missing=("null; never impute zero" if field.nullable
                                                    else "reject missing required field")))
        result[name] = dict(
            description=DESCRIPTIONS[name],
            primary_key=table.primary_key, fields=fields,
            temporal_field=table.temporal,
            foreign_keys=[dict(columns=("network", *a), table=b, references=("network", *c))
                          for a, b, c in REFERENCES.get(name, ())],
            origin="observed RPC or compatible synthetic events" if name in OBSERVED
                   else "separate source annotations and observation metadata",
            predictive_input=name in OBSERVED and name not in ("accounts", "programs", "assets"),
        )
    return result

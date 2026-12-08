"""Typed relation contract and reusable, nonmaterialized graph layers."""

RELATION_TYPES = {
    "participates": ("account", "transaction"),
    "contains": ("transaction", "instruction"),
    "invokes": ("instruction", "program"),
    "parent_cpi": ("instruction", "instruction"),
    "instruction_operand": ("instruction", "account"),
    "settled_transfer": ("account", "account"),
    "transfer_asset": ("instruction", "asset"),
    "mint": ("asset", "account"),
    "burn": ("account", "asset"),
    "authority_change": ("instruction", "account"),
    "previous_authority": ("instruction", "account"),
    "new_authority": ("instruction", "account"),
    "delegate": ("instruction", "account"),
    "swap_pool": ("instruction", "pool"),
    "swap_actor": ("instruction", "account"),
    "swap_input_asset": ("instruction", "asset"),
    "swap_output_asset": ("instruction", "asset"),
}

LAYERS = {
    "monetary": ("settled_transfer",),
    "supply": ("mint", "burn"),
    "bipartite": ("participates",),
    "program": ("contains", "invokes", "parent_cpi", "instruction_operand"),
    "authority": ("authority_change", "previous_authority", "new_authority", "delegate"),
    "swap": ("swap_pool", "swap_actor", "swap_input_asset", "swap_output_asset"),
    "heterogeneous": tuple(RELATION_TYPES),
}

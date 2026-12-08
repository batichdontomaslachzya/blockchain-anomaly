"""Conservative causal ordering without inventing timestamps or positions."""

FORBIDDEN = {
    "label", "labels", "label_value", "experimental_label", "scenario_id",
    "scenario_family", "episode_id", "ground_truth", "seed", "split", "role",
    "first_seen_slot", "last_seen_slot", "first_seen_at", "last_seen_at",
    "corpus", "corpus_id", "template_variant", "annotation_json", "source_path",
    "class_label", "attack_role",
}


def cutoff(slot, index, anchor_slot, anchor_index, *, completed=True):
    """Unknown order in the anchor slot cannot establish causal precedence."""
    if slot is None or anchor_slot is None:
        return False
    if slot != anchor_slot:
        return slot < anchor_slot
    if index is None or anchor_index is None:
        return False
    return index <= anchor_index if completed else index < anchor_index


def predicate(slot, index, *, completed=True, start_slot=None, utc_start=None,
              utc_end=None):
    if slot is None:
        raise ValueError("A causal anchor requires an observed slot")
    sql = "(slot < ?"
    params = [slot]
    if index is not None:
        op = "<=" if completed else "<"
        sql += f" OR (slot = ? AND tx_index {op} ?)"
        params.extend([slot, index])
    sql += ")"
    if start_slot is not None:
        sql += " AND slot >= ?"
        params.append(start_slot)
    if utc_start is not None or utc_end is not None:
        if start_slot is not None:
            raise ValueError("UTC and slot windows are distinct modes")
        if utc_start is not None:
            sql += " AND block_time >= ?"
            params.append(utc_start)
        if utc_end is not None:
            sql += " AND block_time < ?"
            params.append(utc_end)
    return sql, params


def validate_slice(rows, slot, index, *, completed=True, anchor_tx_id=None):
    for row in rows:
        if FORBIDDEN.intersection(row):
            raise ValueError("Predictive label or future aggregate present")
        own_unordered = (completed and index is None and slot is not None
                         and anchor_tx_id is not None and row.get("tx_id") == anchor_tx_id
                         and row["slot"] == slot)
        if not own_unordered and not cutoff(
            row["slot"], row["tx_index"], slot, index, completed=completed
        ):
            raise ValueError("Unordered or future event in causal slice")

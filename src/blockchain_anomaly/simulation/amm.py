"""Integer constant-product AMM with retained input fee."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Pool:
    id: str
    mint_a: str
    mint_b: str
    vault_a: str
    vault_b: str
    fee_bps: int


def quote(x: int, y: int, amount: int, fee_bps: int) -> tuple[int, int]:
    """Fee rounds up; output rounds down; full input enters the reserve."""
    if any(type(n) is not int for n in (x, y, amount, fee_bps)):
        raise ValueError("AMM requires integers")
    if min(x, y, amount) <= 0 or not 0 <= fee_bps < 10000:
        raise ValueError("Invalid reserves, input or fee")
    fee = (amount * fee_bps + 9999) // 10000
    effective = amount - fee
    return y * effective // (x + effective), fee

"""Configuration of the synthetic population and event process."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    seed: int = 11
    wallets: int = 245
    tokens: int = 3
    pools: int = 5
    transactions: int = 10000
    fee: int = 5000
    fee_bps: int = 30
    reserve: int = 10_000_000_000
    token_balance: int = 100_000_000
    native_balance: int = 10_000_000_000
    activity_sigma: float = 1.2
    affinity: float = 0.65
    burst_factor: float = 4.0
    burst_period: int = 400
    burst_length: int = 80
    mean_gap_ms: int = 180
    slot_ms: int = 400
    failure_rate: float = 0.025
    amount_mu: float = -5.0
    amount_sigma: float = 1.3
    amount_fraction_cap: float = 0.4
    operation_weights: tuple[float, ...] = (47, 20, 10, 8, 5, 2, 5, 3)

    def __post_init__(self):
        if not (self.seed >= 0 and self.wallets >= 3 and self.tokens >= 2
                and self.pools >= 1 and self.transactions >= 1 and self.fee >= 0
                and 0 <= self.fee_bps < 10000 and self.reserve > 10000
                and self.token_balance > 1000 and self.native_balance > self.fee
                and self.activity_sigma >= 0 and 0 <= self.affinity <= 1
                and self.burst_factor >= 1 and self.burst_period > 0
                and 0 <= self.burst_length <= self.burst_period
                and self.mean_gap_ms > 0 and self.slot_ms > 0
                and 0 <= self.failure_rate <= 1 and self.amount_sigma >= 0
                and 0 < self.amount_fraction_cap <= 1
                and len(self.operation_weights) == 8
                and min(self.operation_weights) >= 0 and sum(self.operation_weights) > 0):
            raise ValueError("Invalid simulation configuration")

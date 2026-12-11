"""Atomic execution with an explicit fee-only rollback boundary."""
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256

from .amm import Pool, quote

PROGRAMS = {
    "native_transfer": "sim-system",
    "create_token": "sim-token",
    "token_transfer": "sim-token",
    "mint": "sim-token",
    "burn": "sim-token",
    "approve": "sim-token",
    "revoke": "sim-token",
    "set_owner": "sim-token",
    "swap": "sim-amm",
    "invoke": "sim-application",
}
EPOCH = datetime(2025, 1, 1, tzinfo=timezone.utc)


class Rejected(Exception):
    """Ordinary execution failure, not a simulator programming error."""


def require(condition, reason):
    if not condition:
        raise Rejected(reason)


@dataclass
class Account:
    kind: str
    balance: int = 0
    mint: str | None = None
    owner: str | None = None
    delegate: str | None = None
    allowance: int = 0


@dataclass(frozen=True)
class Asset:
    authority: str
    decimals: int


@dataclass(frozen=True)
class Operation:
    kind: str
    actor: str
    source: str | None = None
    dest: str | None = None
    mint: str | None = None
    amount: int = 0
    pool: str | None = None
    minimum: int = 0
    program: str | None = None
    read_accounts: tuple[str, ...] = ()

    @property
    def program_id(self):
        return self.program or PROGRAMS[self.kind]


@dataclass
class Effect:
    operands: tuple[str, ...]
    transfers: list[dict] = field(default_factory=list)
    authority: dict | None = None
    swap: dict | None = None


@dataclass
class Receipt:
    id: str
    slot: int
    position: int
    time: datetime
    payer: str
    signers: tuple[str, ...]
    fee: int
    operations: tuple[Operation, ...]
    outcomes: list[str]
    effects: list[Effect]
    before: dict
    after: dict
    error: str | None

    @property
    def success(self):
        return self.error is None


class Ledger:
    def __init__(self, seed, fee=5000, slot_ms=400):
        if type(fee) is not int or fee < 0 or slot_ms <= 0:
            raise ValueError("Invalid ledger fee or slot length")
        self.network = "synthetic-" + sha256(str(seed).encode()).hexdigest()[:20]
        self.fee = fee
        self.slot_ms = slot_ms
        self.accounts: dict[str, Account] = {}
        self.assets: dict[str, Asset] = {}
        self.pools: dict[str, Pool] = {}
        self.supply: dict[str | None, int] = {None: 0}
        self.sealed = False
        self.treasury = self.id("treasury", 0)
        self.wallet(self.treasury, 0)
        self.clock = 0
        self.slot = -1
        self.position = -1
        self.sequence = 0
        self.checks = Counter()

    def id(self, category, number):
        return sha256(f"{self.network}:{category}:{number}".encode()).hexdigest()

    def _genesis(self, key, account):
        if (self.sealed or key in self.accounts or key in PROGRAMS.values()
                or key.startswith("sim-opaque-")):
            raise ValueError("Invalid genesis identifier or sealed ledger")
        if type(account.balance) is not int or not 0 <= account.balance < 10**38:
            raise ValueError("Invalid opening balance")
        self.accounts[key] = account
        if account.kind in ("wallet", "token_account"):
            self.supply[account.mint] += account.balance

    def wallet(self, key, balance):
        self._genesis(key, Account("wallet", balance, owner=key))

    def asset(self, key, authority, decimals):
        if authority not in self.accounts or not 0 <= decimals <= 255:
            raise ValueError("Invalid mint authority or decimals")
        self._genesis(key, Account("mint", owner=authority))
        self.assets[key] = Asset(authority, decimals)
        self.supply[key] = 0

    def token(self, key, mint, owner, balance):
        if mint not in self.assets or owner not in self.accounts:
            raise ValueError("Unknown mint or owner")
        self._genesis(key, Account("token_account", balance, mint, owner))

    def pool(self, pool, reserve_a, reserve_b):
        if (pool.mint_a == pool.mint_b or not 0 <= pool.fee_bps < 10000
                or min(reserve_a, reserve_b) <= 0):
            raise ValueError("Invalid pool")
        self._genesis(pool.id, Account("pool"))
        self.token(pool.vault_a, pool.mint_a, pool.id, reserve_a)
        self.token(pool.vault_b, pool.mint_b, pool.id, reserve_b)
        self.pools[pool.id] = pool

    def seal(self):
        self.check()
        self.sealed = True

    def check(self):
        totals = Counter()
        for key, a in self.accounts.items():
            self._check_account(key, a)
            if a.kind in ("wallet", "token_account"):
                totals[a.mint] += a.balance
        if set(totals) - set(self.supply) or any(
                totals[mint] != amount for mint, amount in self.supply.items()):
            raise AssertionError("Asset supply mismatch")
        for pool in self.pools.values():
            for vault, mint in ((pool.vault_a, pool.mint_a), (pool.vault_b, pool.mint_b)):
                a = self.accounts[vault]
                if a.owner != pool.id or a.mint != mint or a.balance <= 0:
                    raise AssertionError("Pool reserve or authority mismatch")
        self.checks["full_state"] += 1

    def _check_account(self, key, a):
        if type(a.balance) is not int or not 0 <= a.balance < 10**38 or a.allowance < 0:
            raise AssertionError("Invalid account balance or allowance")
        if a.kind == "token_account":
            if (a.mint not in self.assets or a.owner not in self.accounts
                    or (a.delegate is None and a.allowance != 0)
                    or (a.delegate is not None and a.delegate not in self.accounts)):
                raise AssertionError("Invalid token account references")
        if a.kind == "wallet" and a.owner != key:
            raise AssertionError("Invalid native owner")

    def snapshot(self, keys):
        return {key: replace(self.accounts[key]) if key in self.accounts else None
                for key in keys}

    def restore(self, snapshot):
        for key, account in snapshot.items():
            if account is None:
                self.accounts.pop(key, None)
            else:
                self.accounts[key] = replace(account)

    def operands(self, op):
        keys = [op.actor, op.source, op.dest, op.mint, op.pool, op.program_id, *op.read_accounts]
        if op.pool in self.pools:
            pool = self.pools[op.pool]
            keys.extend((pool.vault_a, pool.vault_b, pool.mint_a, pool.mint_b))
        for key in (op.source, op.dest):
            account = self.accounts.get(key)
            if account is not None:
                keys.extend((account.mint, account.owner, account.delegate))
        return tuple(dict.fromkeys(key for key in keys if key is not None))

    def get(self, key, kind):
        a = self.accounts.get(key)
        require(a is not None and a.kind == kind, "invalid_account")
        return a

    def owner(self, a, actor):
        require(a.owner == actor, "unauthorized_owner")

    def spend(self, a, actor, amount):
        require(a.balance >= amount, "insufficient_balance")
        if a.owner != actor:
            require(a.delegate == actor and a.allowance >= amount, "unauthorized_spend")
            a.allowance -= amount
        a.balance -= amount

    @staticmethod
    def credit(account, amount):
        require(account.balance + amount < 10**38, "balance_overflow")
        account.balance += amount

    def transfer_row(self, op, source, dest, mint, amount, authority, operation=None):
        return dict(operation=operation or op.kind, source_account=source,
                    destination_account=dest, mint=mint,
                    asset_type="token" if mint is not None else "native",
                    amount_atoms=amount, decimals=self.assets[mint].decimals if mint else 9,
                    authority=authority)

    def intent(self, op):
        effect = Effect(self.operands(op))
        a = self.accounts.get(op.source)
        b = self.accounts.get(op.dest)
        mint = op.mint or (a.mint if a else None) or (b.mint if b else None)
        if op.kind in ("native_transfer", "token_transfer", "mint", "burn"):
            valid_mint = mint if mint in self.assets and op.kind != "native_transfer" else None
            if op.kind == "native_transfer" or valid_mint is not None:
                effect.transfers.append(self.transfer_row(
                    op, None if op.kind == "mint" else op.source,
                    None if op.kind == "burn" else op.dest, valid_mint, op.amount, op.actor))
        if op.kind in ("approve", "revoke", "set_owner"):
            old = (a.owner if op.kind == "set_owner" else a.delegate) if a else None
            effect.authority = dict(operation=op.kind, target_account=op.source,
                                    old_authority=old, new_authority=op.dest,
                                    authority_type="owner" if op.kind == "set_owner"
                                    else "delegate",
                                    allowance_atoms=max(0, op.amount)
                                    if op.kind == "approve" else None,
                                    decimals=self.assets[mint].decimals
                                    if mint in self.assets else None)
        if op.kind == "swap":
            effect.swap = dict(pool=op.pool, actor=op.actor, operation="swap_exact_in",
                               mint_in=a.mint if a else None, mint_out=b.mint if b else None,
                               specified_in_atoms=max(0, op.amount),
                               minimum_out_atoms=max(0, op.minimum),
                               amount_evidence="synthetic_intent")
        return effect

    def apply(self, op, effect, signers):
        require(op.actor in signers, "missing_signature")
        self.get(op.actor, "wallet")
        require(type(op.amount) is int and op.amount >= 0, "invalid_amount")
        kind = op.kind
        if kind == "native_transfer":
            a, b = self.get(op.source, "wallet"), self.get(op.dest, "wallet")
            self.owner(a, op.actor)
            require(a.balance >= op.amount, "insufficient_balance")
            a.balance -= op.amount
            self.credit(b, op.amount)
        elif kind == "create_token":
            require(op.mint in self.assets and op.dest not in self.accounts
                    and op.dest not in PROGRAMS.values() and op.dest is not None
                    and not op.dest.startswith("sim-opaque-"),
                    "invalid_creation")
            self.accounts[op.dest] = Account("token_account", mint=op.mint, owner=op.actor)
        elif kind in ("token_transfer", "burn"):
            a = self.get(op.source, "token_account")
            require(a.owner not in self.pools, "protected_vault")
            require(op.mint in (None, a.mint), "mint_mismatch")
            if kind == "token_transfer":
                b = self.get(op.dest, "token_account")
                require(a.mint == b.mint, "mint_mismatch")
                require(b.owner not in self.pools, "protected_vault")
                self.spend(a, op.actor, op.amount)
                self.credit(b, op.amount)
            else:
                self.spend(a, op.actor, op.amount)
                self.supply[a.mint] -= op.amount
        elif kind == "mint":
            b = self.get(op.dest, "token_account")
            require(b.owner not in self.pools, "protected_vault")
            require(op.mint == b.mint and self.assets[b.mint].authority == op.actor,
                    "unauthorized_mint")
            self.credit(b, op.amount)
            self.supply[b.mint] += op.amount
        elif kind in ("approve", "revoke", "set_owner"):
            a = self.get(op.source, "token_account")
            self.owner(a, op.actor)
            if kind == "approve":
                self.get(op.dest, "wallet")
                a.delegate, a.allowance = op.dest, op.amount
            elif kind == "revoke":
                a.delegate, a.allowance = None, 0
            else:
                self.get(op.dest, "wallet")
                a.owner, a.delegate, a.allowance = op.dest, None, 0
        elif kind == "swap":
            self.swap(op, effect)
        elif kind == "invoke":
            # A read-only application invocation validates the referenced account.
            require(op.dest is None or op.dest in self.accounts, "invalid_account")
            require(all(key in self.accounts for key in op.read_accounts), "invalid_account")
        else:
            raise ValueError("Unknown operation")

    def swap(self, op, effect):
        pool = self.pools.get(op.pool)
        require(pool is not None, "unknown_pool")
        a, b = self.get(op.source, "token_account"), self.get(op.dest, "token_account")
        require(a.owner not in self.pools and b.owner not in self.pools, "protected_vault")
        require(a.owner == op.actor and b.owner == op.actor, "unauthorized_swap")
        if (a.mint, b.mint) == (pool.mint_a, pool.mint_b):
            vin, vout = pool.vault_a, pool.vault_b
        elif (a.mint, b.mint) == (pool.mint_b, pool.mint_a):
            vin, vout = pool.vault_b, pool.vault_a
        else:
            raise Rejected("mint_mismatch")
        x, y = self.accounts[vin], self.accounts[vout]
        require(op.amount > 0 and type(op.minimum) is int and op.minimum >= 0,
                "invalid_swap_amount")
        require(x.balance > 0 and y.balance > 0, "insufficient_liquidity")
        output, fee = quote(x.balance, y.balance, op.amount, pool.fee_bps)
        require(0 < output < y.balance, "insufficient_liquidity")
        require(output >= op.minimum, "minimum_output")
        product = x.balance * y.balance
        effective = op.amount - fee
        if ((x.balance + effective) * (y.balance - output) < product
                or (x.balance + effective) * (y.balance - output - 1) >= product):
            raise AssertionError("AMM rounding invariant")
        self.spend(a, op.actor, op.amount)
        self.credit(x, op.amount)
        y.balance -= output
        self.credit(b, output)
        if x.balance * y.balance < product:
            raise AssertionError("AMM product decreased")
        self.checks["amm_product_and_rounding"] += 1
        effect.transfers = [
            self.transfer_row(op, op.source, vin, a.mint, op.amount, op.actor,
                              "token_transfer"),
            self.transfer_row(op, vout, op.dest, b.mint, output, pool.id,
                              "token_transfer"),
        ]
        effect.swap.update(actual_in_atoms=op.amount, actual_out_atoms=output,
                           fee_atoms=fee, amount_evidence="synthetic_execution")

    def execute(self, payer, operations, *, signers=None, gap_ms=1, fee_atoms=None):
        if not self.sealed or type(gap_ms) is not int or gap_ms < 0:
            raise ValueError("Ledger must be sealed; time must be causal")
        charge = self.fee if fee_atoms is None else fee_atoms
        if type(charge) is not int or not 0 <= charge < 10**38:
            raise ValueError("Invalid transaction fee")
        operations = tuple(operations)
        if not operations or any(op.kind not in PROGRAMS for op in operations):
            raise ValueError("Nonempty known instructions required")
        if any(type(op.amount) is not int or not 0 <= op.amount < 10**38
               or type(op.minimum) is not int or not 0 <= op.minimum < 10**38
               for op in operations):
            raise ValueError("Instruction quantities must be nonnegative decimal128 integers")
        if any((op.program is not None or op.read_accounts) and op.kind != "invoke"
               or op.program is not None and (not isinstance(op.program, str)
                                              or not op.program.startswith("sim-opaque-")
                                              or op.program in self.accounts)
               or self.treasury in op.read_accounts for op in operations):
            raise ValueError("Invalid abstract invocation")
        signers = tuple(dict.fromkeys((payer,) if signers is None else signers))
        if any(s == self.treasury or
               self.accounts.get(s, Account("unknown")).kind != "wallet" for s in signers):
            raise ValueError("Unknown signer")
        self.clock += gap_ms
        slot = self.clock // self.slot_ms
        self.position = self.position + 1 if slot == self.slot else 0
        self.slot = slot
        txid = self.id("transaction", self.sequence)
        self.sequence += 1
        keys = {payer, self.treasury, *signers}
        for op in operations:
            keys.update(self.operands(op))
        before = self.snapshot(sorted(keys))
        initial_supply = self.supply.copy()
        fee, error, outcomes, effects = 0, None, [], []
        try:
            a = self.get(payer, "wallet")
            require(payer in signers, "missing_payer_signature")
            require(a.balance >= charge, "insufficient_fee")
            self.credit(self.accounts[self.treasury], charge)
            a.balance -= charge
            fee = charge
        except Rejected as exc:
            error = str(exc)
        fee_state = self.snapshot(before)
        for op in operations:
            effect = self.intent(op)
            # Later instructions may reference an account created or changed earlier.
            for key in effect.operands:
                if key not in before:
                    before[key] = replace(self.accounts[key]) if key in self.accounts else None
                    fee_state[key] = before[key]
            effects.append(effect)
            if error is not None:
                outcomes.append("not_reached")
                continue
            try:
                self.apply(op, effect, signers)
                outcomes.append("settled")
            except Rejected as exc:
                error = str(exc)
                outcomes.append("attempted")
        if error is not None:
            self.restore(fee_state)
            self.supply = initial_supply.copy()
            outcomes = ["rolled_back" if v == "settled" else v for v in outcomes]
            self.checks["failed_rollback"] += 1
        after = self.snapshot(before)
        # Reconcile the actual touched balances against independently recorded supply.
        delta = Counter()
        for old, new in zip(before.values(), after.values(), strict=True):
            for a, sign in ((old, -1), (new, 1)):
                if a is not None and a.kind in ("wallet", "token_account"):
                    delta[a.mint] += sign * a.balance
        for mint, supply in self.supply.items():
            if delta[mint] != supply - initial_supply[mint]:
                raise AssertionError("Transaction-level conservation failure")
        for key, a in after.items():
            if a is not None:
                self._check_account(key, a)
        if error is not None and after != fee_state:
            raise AssertionError("Rollback failure")
        self.checks["transaction_conservation"] += 1
        return Receipt(txid, slot, self.position, EPOCH + timedelta(milliseconds=self.clock),
                       payer, signers, fee, operations, outcomes, effects, before, after, error)

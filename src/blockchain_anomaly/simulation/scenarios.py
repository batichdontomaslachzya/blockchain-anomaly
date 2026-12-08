"""Fixed, fictional observation fixtures; no victim discovery or execution strategy."""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
from random import Random

from .activity import generate
from .configuration import Config
from .ledger import Operation

FAMILIES = {"AAT": 2, "ISA": 1, "STMT": 1, "sandwich": 3}
SPLITS = ("training", "validation", "testing", "held_out")


@dataclass(frozen=True)
class ScenarioConfig:
    base: Config
    pairs: int | None = None
    target_fraction: float = 0.07
    split: str = "training"
    behavior: str = "standard"

    def __post_init__(self):
        if self.base.seed in (11, 23, 37):
            raise ValueError("Reserved normal-pilot seed")
        if not 0 < self.target_fraction <= 0.1 or self.split not in SPLITS:
            raise ValueError("Invalid scenario configuration")
        if self.base.wallets < 5 or self.base.pools < 2:
            raise ValueError("Fixtures require at least five wallets and two pools")
        if self.pairs is not None and (type(self.pairs) is not int or self.pairs < 1):
            raise ValueError("Invalid fixture count")
        if self.count*16 >= self.base.transactions:
            raise ValueError("Insufficient budget for background activity")

    @property
    def count(self):
        return self.pairs if self.pairs is not None else max(
            1, round(self.base.transactions*self.target_fraction/7))

    @property
    def corpus_id(self):
        from dataclasses import asdict
        import json
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return sha256(payload.encode()).hexdigest()[:24]


@dataclass(frozen=True)
class Definition:
    family: str
    label: str
    # Variant selection does not use ledger prices, balances or other actors' trades.
    variant: int


def definitions(cfg):
    rng = Random(cfg.base.seed + 71293)
    result = []
    for family in FAMILIES:
        for i in range(cfg.count):
            variant = i % 4
            result.extend((Definition(family, "anomaly", variant),
                           Definition(family, "control", variant)))
    result.extend(Definition("cross_pool", "control", i % 4) for i in range(cfg.count))
    rng.shuffle(result)
    return result


class ControlledSource:
    """Insert complete, predeclared fixture windows into the ordinary receipt stream."""

    def __init__(self, config):
        self.config = config
        self.members = []
        self.scenarios = []

    def __call__(self, cfg, ledger, wallets, tokens):
        if cfg != self.config.base or self.members:
            raise ValueError("Receipt source is single use and bound to its configuration")
        rng = Random(cfg.seed + 394127)
        plan = definitions(self.config)
        budget = sum(FAMILIES.get(d.family, 2) for d in plan)
        background = cfg.transactions-budget
        schedule = defaultdict(list)
        for definition in plan:
            schedule[rng.randrange(background+1)].append(definition)
        ordinary = generate(replace(cfg, transactions=background), ledger, wallets, tokens)
        ordinal = 0
        for index in range(background+1):
            for d in schedule[index]:
                # Opaque metadata-only identity, not part of any observed event.
                sid = ledger.id("fixture", ordinal)
                ordinal += 1
                receipts = []
                for r in self.fixture(d, ledger, wallets, tokens, rng):
                    receipts.append(r)
                    self.record(r, sid, d)
                    yield r
                if len(receipts) != FAMILIES.get(d.family, 2):
                    raise AssertionError("Incomplete fixture")
                first, last = receipts[0], receipts[-1]
                economic = Counter()
                for r in receipts:
                    if d.family not in ("sandwich", "cross_pool"):
                        continue
                    for account_id, old in r.before.items():
                        new = r.after.get(account_id)
                        if old is not None and new is not None and old.kind == "token_account":
                            if old.owner in r.signers:
                                economic[old.owner, old.mint] += new.balance-old.balance
                self.scenarios.append(dict(
                    corpus_id=self.config.corpus_id, scenario_id=sid,
                    episode_id=sid if len(receipts)>1 else None,
                    scenario_family=d.family, experimental_label=d.label,
                    template_variant=d.variant, start_slot=first.slot,
                    start_position=first.position, end_slot=last.slot,
                    end_position=last.position, start_time=first.time.isoformat(),
                    end_time=last.time.isoformat(),
                    duration_ms=int((last.time-first.time).total_seconds()*1000),
                    transaction_count=len(receipts),
                    successful=sum(r.success for r in receipts),
                    settled_swaps=sum(e.swap is not None and o == "settled"
                                      for r in receipts for e,o in zip(r.effects,r.outcomes,
                                                                      strict=True)),
                    economic_effects=[dict(account=key[0], asset=key[1], delta_atoms=value)
                                      for key,value in sorted(economic.items())],

                    execution_outcome="success" if all(r.success for r in receipts)
                    else "partial_or_failed", observation_status="complete"))
            if index < background:
                receipt = next(ordinary)
                self.record(receipt, None, None)
                yield receipt

    def record(self, receipt, sid, definition):
        self.members.append(dict(
            corpus_id=self.config.corpus_id, network=None, tx_id=receipt.id,
            scenario_id=sid, episode_id=sid if definition and
            FAMILIES.get(definition.family, 2)>1 else None,
            scenario_family=definition.family if definition else "background",
            experimental_label=definition.label if definition else "background_normal",
            slot=receipt.slot, tx_index=receipt.position,
            block_time=receipt.time.isoformat(), observation_status="observed",
            execution_outcome="success" if receipt.success else "failed"))

    def fixture(self, d, ledger, wallets, tokens, rng):
        """Generate only ordinary authorized synthetic operations from a fixed template."""
        a, b, c, e, f = rng.sample(wallets, 5)
        mints = list(ledger.assets)
        mint = rng.choice(mints)
        amounts = [max(1, int(self.config.base.token_balance *
                              min(0.3, rng.lognormvariate(-5, 1.3)))) for _ in range(5)]
        gap = int(rng.expovariate(1/self.config.base.mean_gap_ms))
        short = 0 if d.variant % 2 == 0 else rng.randrange(1, 200)
        # AAT/ISA labels encode a fictional external intent, not an actual deception.
        # Both classes share legitimate instruction forms and the same amount distribution.
        if d.family == "AAT":
            source = tokens[a, mint]
            owner = ledger.accounts[source].owner
            if d.variant % 2:
                yield ledger.execute(owner, [Operation("approve", owner, source, b,
                                                       amount=amounts[0])], gap_ms=gap)
            else:
                yield ledger.execute(owner, [Operation("set_owner", owner, source, b)],
                                     gap_ms=gap)
            # Separate ordinary payment, not a workflow exploiting the permission change.
            yield ledger.execute(b, [Operation("native_transfer", b, b, c,
                                               amount=amounts[1])], gap_ms=short)
        elif d.family == "ISA":
            # A proxy for observable program interaction/payment; no impersonation.
            ops = [Operation("invoke", a, dest=b),
                   Operation("native_transfer", a, a, b, amount=amounts[0])]
            if d.variant % 2:
                ops.append(Operation("invoke", a, dest=c))
            yield ledger.execute(a, ops, gap_ms=gap)
        elif d.family == "STMT":
            # Legitimate multi-payment fixture; concentration is not exclusive to a class.
            recipients = [b, b, c, e] if d.variant % 2 == 0 else [b, c, e, f]
            recipients = recipients[:2+d.variant % 3]
            if d.variant in (1, 3):
                source = tokens[a, mint]
                owner = ledger.accounts[source].owner
                ops = [Operation("token_transfer", owner, source, tokens[recipient, mint],
                                 amount=amounts[i]) for i, recipient in enumerate(recipients)]
                yield ledger.execute(owner, ops, gap_ms=gap)
            else:
                ops = [Operation("native_transfer", a, a, recipient, amount=amounts[i])
                       for i, recipient in enumerate(recipients)]
                yield ledger.execute(a, ops, gap_ms=gap)
        else:
            pools = list(ledger.pools.values())
            pool = rng.choice(pools)
            direction = d.variant % 2
            # Fixed three-trade observations; no size/timing/profit search or live trade input.
            if d.family == "sandwich":
                actors = (a, b, a) if d.label == "anomaly" or d.variant != 3 else (a, b, c)
                legs = [(pool, actors[i], direction if i != 2 else 1-direction)
                        for i in range(3)]
            else:
                # A normal fixed cross-pool round trip; profitability is not guaranteed.
                pairs = [(p,q) for p in pools for q in pools if p.id != q.id
                         and (p.mint_a,p.mint_b) == (q.mint_a,q.mint_b)]
                if pairs:
                    pool, second = rng.choice(pairs)
                else:
                    second = rng.choice([p for p in pools if p.id != pool.id])
                legs = [(pool, a, direction), (second, a, 1-direction)]
                amounts[1] = amounts[0]
            for i, (p, actor, reverse) in enumerate(legs):
                x, y = (p.mint_b, p.mint_a) if reverse else (p.mint_a, p.mint_b)
                source, dest = tokens[actor, x], tokens[actor, y]
                ops = [Operation("swap", actor, source, dest, amount=amounts[i], pool=p.id)]
                if d.variant == 2:
                    ops.insert(0, Operation("invoke", actor, dest=p.id))
                yield ledger.execute(actor, ops, gap_ms=gap if i == 0 else short)

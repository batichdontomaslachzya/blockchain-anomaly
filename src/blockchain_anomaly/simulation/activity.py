"""Heterogeneous ordinary activity with a causal, seeded arrival process."""
from dataclasses import replace
from itertools import combinations
from random import Random

from .amm import Pool, quote
from .ledger import Ledger, Operation


def initialize(cfg):
    ledger = Ledger(cfg.seed, cfg.fee, cfg.slot_ms)
    rng = Random(cfg.seed)
    wallets = [ledger.id("wallet", i) for i in range(cfg.wallets)]
    for wallet in wallets:
        balance = int(cfg.native_balance * rng.uniform(0.5, 2))
        ledger.wallet(wallet, balance)
    mints = [ledger.id("mint", i) for i in range(cfg.tokens)]
    for i, mint in enumerate(mints):
        ledger.asset(mint, wallets[i % len(wallets)], (6, 8, 9)[i % 3])
    tokens = {}
    for i, wallet in enumerate(wallets):
        for j, mint in enumerate(mints):
            key = ledger.id("token", i * len(mints) + j)
            tokens[wallet, mint] = key
            balance = int(cfg.token_balance * rng.uniform(0.4, 2.5))
            ledger.token(key, mint, wallet, balance)
    pairs = list(combinations(mints, 2))
    for i in range(cfg.pools):
        a, b = pairs[i % len(pairs)]
        pool = Pool(ledger.id("pool", i), a, b, ledger.id("vault", 2*i),
                    ledger.id("vault", 2*i+1), cfg.fee_bps)
        ledger.pool(pool, int(cfg.reserve * rng.uniform(0.5, 1.5)),
                    int(cfg.reserve * rng.uniform(0.5, 1.5)))
    ledger.seal()
    return ledger, wallets, tokens


def generate(cfg, ledger, wallets, tokens):
    rng = Random(cfg.seed + 1_000_003)
    mints = list(ledger.assets)
    pools = list(ledger.pools.values())
    weights = [rng.lognormvariate(0, cfg.activity_sigma) for _ in wallets]
    peers = {w: rng.sample([p for p in wallets if p != w], min(5, len(wallets)-1))
             for w in wallets}
    token_ids = list(tokens.values())

    def counterparty(actor):
        return (rng.choice(peers[actor]) if rng.random() < cfg.affinity
                else rng.choice([w for w in wallets if w != actor]))

    def quantity(balance):
        fraction = min(cfg.amount_fraction_cap, rng.lognormvariate(cfg.amount_mu, cfg.amount_sigma))
        return max(1, int(balance * fraction))

    def transfer(actor):
        peer = counterparty(actor)
        if rng.random() < 0.45:
            amount = quantity(ledger.accounts[actor].balance)
            return Operation("native_transfer", actor, actor, peer, amount=amount)
        mint = rng.choice(mints)
        source, dest = tokens[actor, mint], tokens[peer, mint]
        a = ledger.accounts[source]
        return Operation("token_transfer", a.owner, source, dest, amount=quantity(a.balance))

    for i in range(cfg.transactions):
        actor = rng.choices(wallets, weights=weights, k=1)[0]
        roll = rng.choices(range(8), weights=cfg.operation_weights, k=1)[0]
        signers = None
        if roll == 0:
            op = transfer(actor)
            actor = op.actor
            ops = [op]
        elif roll == 1:
            pool = rng.choice(pools)
            a, b, va, vb = pool.mint_a, pool.mint_b, pool.vault_a, pool.vault_b
            if rng.random() < 0.5:
                a, b, va, vb = b, a, vb, va
            source, dest = tokens[actor, a], tokens[actor, b]
            amount = quantity(ledger.accounts[source].balance)
            x, y = ledger.accounts[va].balance, ledger.accounts[vb].balance
            out, _ = quote(x, y, amount, pool.fee_bps)
            minimum = max(0, out * rng.randint(90, 99) // 100)
            ops = [Operation("swap", actor, source, dest, amount=amount,
                             pool=pool.id, minimum=minimum)]
        elif roll == 2:
            # One payer executes a fan-out of ordinary payouts.
            mint = rng.choice(mints)
            source = tokens[actor, mint]
            actor = ledger.accounts[source].owner
            amount = max(1, quantity(ledger.accounts[source].balance)//5)
            recipients = rng.sample(wallets, min(len(wallets), rng.randint(2, 8)))
            ops = [Operation("token_transfer", actor, source, tokens[p, mint],
                             amount=amount) for p in recipients]
        elif roll == 3:
            source = rng.choice(token_ids)
            a = ledger.accounts[source]
            actor = a.owner
            kind = rng.choices(["approve", "revoke", "set_owner"], [5, 4, 1])[0]
            dest = None if kind == "revoke" else counterparty(actor)
            ops = [Operation(kind, actor, source, dest,
                             amount=quantity(a.balance) if kind == "approve" else 0)]
        elif roll == 4:
            source = rng.choice(token_ids)
            a = ledger.accounts[source]
            if rng.random() < 0.5:
                actor = ledger.assets[a.mint].authority
                ops = [Operation("mint", actor, dest=source, mint=a.mint,
                                 amount=quantity(a.balance))]
            else:
                actor = a.owner
                ops = [Operation("burn", actor, source=source, mint=a.mint,
                                 amount=quantity(a.balance))]
        elif roll == 5:
            mint = rng.choice(mints)
            dest = ledger.id("created_token", i)
            ops = [Operation("create_token", actor, dest=dest, mint=mint)]
        elif roll == 6:
            op = transfer(actor)
            actor = op.actor
            ops = [Operation("invoke", actor, dest=op.dest), op]
        else:
            delegated = [key for key in token_ids
                         if ledger.accounts[key].delegate and ledger.accounts[key].allowance]
            if delegated:
                source = rng.choice(delegated)
                a = ledger.accounts[source]
                actor = a.delegate
                dest = tokens[counterparty(actor), a.mint]
                amount = max(1, min(a.allowance, quantity(a.balance)))
                ops = [Operation("token_transfer", actor, source, dest, amount=amount)]
            else:
                ops = [Operation("invoke", actor, dest=counterparty(actor))]
        if rng.random() < cfg.failure_rate:
            # Ordinary insufficient funds or too-strict slippage, not an attack label.
            if ops[-1].kind == "swap":
                # A plausible stale quote: require a little more than the current output.
                ops[-1] = replace(ops[-1], minimum=out+max(1, out//100))
            else:
                # A payment exceeding the available balance, not an extreme synthetic value.
                balance = ledger.accounts[actor].balance
                excess = max(1, quantity(balance)//10)
                ops.append(Operation("native_transfer", actor, actor,
                                     counterparty(actor), amount=balance+excess))
        burst = i % cfg.burst_period < cfg.burst_length
        mean = cfg.mean_gap_ms / (cfg.burst_factor if burst else 1)
        gap = int(rng.expovariate(1 / mean))
        receipt = ledger.execute(actor, ops, signers=signers, gap_ms=gap)
        # Newly created accounts can participate in later ordinary token operations.
        if receipt.success and ops[0].kind == "create_token":
            token_ids.append(ops[0].dest)
        yield receipt

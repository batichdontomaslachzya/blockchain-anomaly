"""Empirical, train-only calibration of ordinary synthetic activity.

Opaque instructions are explicitly abstract read-only invocations. They preserve
observed participation/program categories, not the semantics of unknown programs.
"""
import argparse
import json
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from ..models.data import file_hash
from .configuration import Config
from .experiment import manifest
from .export import run as export, writable_accounts
from .ledger import Operation

MAPPING = {
    "sol_transfer": "native_transfer",
    "spl_transfer": "token_transfer",
    "spl_transfer_checked": "token_transfer",
    "initialize_account": "create_token",
    "create_associated_token_account": "create_token",
    "mint_to": "mint",
    "burn": "burn",
    "approve": "approve",
    "revoke": "revoke",
    "swap_base_input": "swap",
    "swap": "swap",
    "swap_v2": "swap",
}
METRICS = (
    "accounts", "instructions", "fee_atoms", "signers", "writable", "readonly",
    "programs", "operand_count", "slot_gap", "same_slot", "payer_repeat",
    "inner_instructions",
)
JOINT = ("accounts", "instructions", "fee_atoms", "signers", "writable", "programs")


@dataclass(frozen=True)
class Instruction:
    kind: str
    program: str
    operands: int


@dataclass(frozen=True)
class Profile:
    accounts: int
    writable: int
    signers: int
    fee: int
    gap: int
    payer_repeat: bool
    instructions: tuple[Instruction, ...]


def load_observations(directory, ids=None):
    """Read only the specified transaction cohort, never infer missing values."""
    result = {}
    with duckdb.connect() as db:
        db.execute("SET threads=1")
        if ids is not None:
            db.register("chosen", pd.DataFrame({"tx_id": list(ids)}))
        for table in ("transactions", "transaction_accounts", "instructions", "instruction_accounts"):
            sql = "SELECT p.* FROM read_parquet(?) p"
            if ids is not None:
                sql += " SEMI JOIN chosen USING(tx_id)"
            result[table] = db.execute(sql, [str(directory / (table + ".parquet"))]).fetch_arrow_table().to_pandas()
    return result


def summarize(tables):
    tx = tables["transactions"].sort_values(["slot", "tx_index"], kind="stable").set_index("tx_id")
    acc = tables["transaction_accounts"]
    inst = tables["instructions"]
    operands = tables["instruction_accounts"]
    by = acc.groupby("tx_id")
    result = pd.DataFrame(index=tx.index)
    result["accounts"] = by.account_id.nunique()
    result["signers"] = tx.signer_count
    result["writable"] = by.writable.apply(lambda x: x.eq(True).sum() if x.notna().all() else np.nan)
    result["readonly"] = by.writable.apply(lambda x: x.eq(False).sum() if x.notna().all() else np.nan)
    result["instructions"] = inst.groupby("tx_id").size().reindex(tx.index, fill_value=0)
    result["programs"] = inst.groupby("tx_id").program_id.nunique()
    result["inner_instructions"] = inst.groupby("tx_id").inner_index.count()
    result["operand_count"] = operands.groupby("tx_id").size().reindex(tx.index, fill_value=0)
    result["fee_atoms"] = tx.fee_atoms
    result["slot_gap"] = tx.slot.astype("int64").diff()
    result["same_slot"] = result.slot_gap.eq(0).where(result.slot_gap.notna()).astype(float)
    payers = acc.loc[acc.account_index.eq(0)].set_index("tx_id").account_id.reindex(tx.index)
    previous = payers.shift()
    result["payer_repeat"] = payers.eq(previous).where(payers.notna() & previous.notna()).astype(float)
    return result


def calibration(tables):
    summary = summarize(tables)
    inst = tables["instructions"].sort_values(["outer_index", "inner_index"], na_position="first", kind="stable")
    operands = tables["instruction_accounts"].groupby(["tx_id", "instruction_id"]).size()
    categories = {key: f"sim-opaque-{i}" for i, key in enumerate(sorted(inst.program_id.dropna().unique()))}
    grouped = {tx: rows for tx, rows in inst.groupby("tx_id", sort=False)}
    profiles = []
    coverage = Counter()
    for tx, row in summary.iterrows():
        if row[["accounts", "writable", "signers", "fee_atoms", "slot_gap", "payer_repeat"]].isna().any():
            continue
        if tx not in grouped or int(row.signers) < 1:
            continue
        specs = []
        for instruction in grouped[tx].itertuples():
            if pd.isna(instruction.program_id):
                specs = []
                break
            kind = MAPPING.get(instruction.operation, "invoke")
            specs.append(Instruction(kind, categories[instruction.program_id],
                                     int(operands.get((tx, instruction.instruction_id), 0))))
        if not specs:
            continue
        profiles.append(Profile(int(row.accounts), int(row.writable), int(row.signers),
                                int(row.fee_atoms), int(row.slot_gap), bool(row.payer_repeat),
                                tuple(specs)))
        coverage.update(spec.kind for spec in specs)
    if not profiles:
        raise ValueError("No complete observed calibration profiles")
    return profiles, dict(coverage)


def blocks(profiles, rng, count, block_size=32):
    """Resample contiguous observations to retain within-block temporal dependence."""
    emitted = 0
    while emitted < count:
        start = rng.randrange(len(profiles))
        for profile in profiles[start:start + min(block_size, count - emitted)]:
            yield profile
            emitted += 1


def calibrated_source(profiles):
    def generate(cfg, ledger, wallets, tokens):
        rng = Random(cfg.seed + 8_100_019)
        mints = list(ledger.assets)
        pools = list(ledger.pools.values())
        weights = [rng.lognormvariate(0, cfg.activity_sigma) for _ in wallets]
        previous = None
        for i, profile in enumerate(blocks(profiles, rng, cfg.transactions)):
            eligible = [w for w in wallets if ledger.accounts[w].balance >= profile.fee]
            if not eligible:
                raise ValueError("No funded payer for sampled observed fee")
            if profile.payer_repeat and previous in eligible:
                payer = previous
            else:
                options = [w for w in eligible if w != previous] or eligible
                payer = rng.choices(wallets, weights=weights, k=1)[0]
                if payer not in options:
                    payer = rng.choice(options)
            previous = payer
            signer_count = min(profile.signers, len(wallets))
            signers = [payer] + rng.sample([w for w in wallets if w != payer], signer_count - 1)
            if any(spec.kind == "mint" for spec in profile.instructions):
                # Minting must have an existing authorized signer, not a fictional signature.
                if not any(ledger.assets[m].authority in signers for m in mints):
                    authorized = [m for m in mints if ledger.assets[m].authority in eligible]
                    if not authorized:
                        raise ValueError("No funded mint authority")
                    authority = ledger.assets[rng.choice(authorized)].authority
                    if signer_count == 1:
                        payer = authority
                        signers[0] = payer
                        previous = payer
                    else:
                        signers[-1] = authority
            best = None
            # Multiple valid candidate operand assignments; score structural targets only.
            # No transaction executes until the chosen candidate is fixed.
            for attempt in range(8):
                size = max(1, min(len(wallets)-len(signers),
                                  round(profile.accounts * (attempt + 1) / 8)))
                peers = rng.sample([w for w in wallets if w not in signers], size)
                local = signers + peers
                candidates = local + [tokens[w, m] for w in local for m in mints]
                ops = []
                for j, spec in enumerate(profile.instructions):
                    actor = rng.choice(signers)
                    peer = rng.choice(peers)
                    mint = rng.choice(mints)
                    source, dest = tokens[actor, mint], tokens[peer, mint]
                    amount = max(1, ledger.accounts[source].balance // 10000)
                    kind = spec.kind
                    if kind == "native_transfer":
                        amount = max(1, ledger.accounts[actor].balance // 100000)
                        op = Operation(kind, actor, actor, peer, amount=amount)
                    elif kind == "token_transfer":
                        op = Operation(kind, actor, source, dest, amount=amount)
                    elif kind == "burn":
                        op = Operation(kind, actor, source=source, mint=mint, amount=amount)
                    elif kind == "mint":
                        mint = rng.choice([m for m in mints if ledger.assets[m].authority in signers])
                        actor = ledger.assets[mint].authority
                        op = Operation(kind, actor, dest=tokens[peer, mint], mint=mint, amount=amount)
                    elif kind == "create_token":
                        op = Operation(kind, actor, dest=ledger.id("calibrated_token", f"{i}:{j}"), mint=mint)
                    elif kind == "approve":
                        op = Operation(kind, actor, source, peer, amount=amount)
                    elif kind == "revoke":
                        op = Operation(kind, actor, source)
                    elif kind == "swap":
                        pool = rng.choice(pools)
                        a, b = pool.mint_a, pool.mint_b
                        if rng.random() < 0.5:
                            a, b = b, a
                        source, dest = tokens[actor, a], tokens[actor, b]
                        amount = max(1, ledger.accounts[source].balance // 10000)
                        op = Operation(kind, actor, source, dest, amount=amount, pool=pool.id)
                    else:
                        # Only known observed operand counts are used. No state changes or
                        # unsupported decoder/compute-unit values are invented.
                        available = [k for k in candidates if k != actor]
                        n = min(len(available), max(0, spec.operands - 1))
                        op = Operation("invoke", actor, program=spec.program,
                                       read_accounts=tuple(rng.sample(available, n)))
                    ops.append(op)
                keys = {payer, ledger.treasury, *signers}
                for op in ops:
                    keys.update(ledger.operands(op))
                writable = len(writable_accounts(ledger, payer, ops))
                score = (abs(len(keys)-profile.accounts)/max(1,profile.accounts)
                         + abs(writable-profile.writable)/max(1,profile.writable))
                if best is None or score < best[0]:
                    best = score, ops
            yield ledger.execute(payer, best[1], signers=signers,
                                 fee_atoms=profile.fee, gap_ms=profile.gap*cfg.slot_ms)
    return generate


def compare(reference, observed, seed, mode, cohort, metrics=METRICS):
    rows = []
    for metric in metrics:
        x = pd.to_numeric(reference[metric], errors="coerce").dropna().to_numpy(float)
        y = pd.to_numeric(observed[metric], errors="coerce").dropna().to_numpy(float)
        row = dict(seed=seed, mode=mode, cohort=cohort, metric=metric,
                   real_n=len(x), synthetic_n=len(y),
                   ks=float(ks_2samp(x,y,method="asymp").statistic) if len(x) and len(y) else None)
        for label, values in (("real",x),("synthetic",y)):
            for q in (0.1,0.25,0.5,0.75,0.9,0.99):
                row[f"{label}_q{int(q*100)}"] = float(np.quantile(values,q)) if len(values) else None
        rows.append(row)
    return rows


def operation_distribution(tables, mode, seed):
    inst = tables["instructions"]
    operations = inst.operation.fillna("<unknown>")
    if mode.startswith("real"):
        mapped = operations.map(MAPPING).fillna("invoke")
    else:
        mapped = operations
    rows = []
    for category, values in (("raw_operation", operations), ("abstract_operation", mapped),
                             ("program", inst.program_id.dropna())):
        # Program IDs are not retained; rank distribution and richness are sufficient.
        counts = values.value_counts()
        for rank, (name, count) in enumerate(counts.items(), 1):
            rows.append(dict(mode=mode, seed=seed, category=category,
                             value=f"rank-{rank}" if category=="program" else name,
                             count=int(count), fraction=float(count/len(values))))
    return rows


def run(root, out, seeds=(701, 907, 1103), transactions=750):
    root, out = Path(root), Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    split_path = root/"results/feature_analysis/splits.parquet"
    source = root/"data/processed/research"
    paths = [split_path]+[source/(n+".parquet") for n in
                         ("transactions","transaction_accounts","instructions","instruction_accounts")]
    hashes = {p.relative_to(root).as_posix():file_hash(p) for p in paths}
    split = pd.read_parquet(split_path)
    train = split.loc[split.analysis_split.eq("train")]
    controls = train.loc[train.label.eq(0), "tx_id"]
    assert train.tx_id.is_unique and len(controls)>0
    real = load_observations(source, train.tx_id)
    normal = {name:table.loc[table.tx_id.isin(controls)].copy() for name,table in real.items()}
    assert set(normal["transactions"].tx_id)==set(controls)
    assert set(real["transactions"].tx_id)==set(train.tx_id)
    profiles, coverage = calibration(normal)
    references = {"proxy_controls":summarize(normal), "all_train":summarize(real)}
    out.mkdir(parents=True,exist_ok=True)
    records, operations, correlations, checks = [], [], [], []
    operations.extend(operation_distribution(normal,"real_controls",None))
    operations.extend(operation_distribution(real,"real_train",None))
    for seed in seeds:
        cfg = replace(Config(), seed=seed, transactions=transactions)
        for mode, receipt_source in (("old",None),("new",calibrated_source(profiles))):
            directory = out/"corpora"/mode/f"seed-{seed}"
            result = export(cfg,directory,receipt_source=receipt_source)
            tables = load_observations(directory/"observed")
            observed = summarize(tables)
            for cohort, reference in references.items():
                records.extend(compare(reference,observed,seed,mode,cohort))
                a,b = reference[list(JOINT)].corr(method="spearman"), observed[list(JOINT)].corr(method="spearman")
                for i,x in enumerate(JOINT):
                    for y in JOINT[i+1:]:
                        correlations.append(dict(seed=seed,mode=mode,cohort=cohort,first=x,second=y,
                                                 real=a.loc[x,y],synthetic=b.loc[x,y],
                                                 absolute_error=abs(a.loc[x,y]-b.loc[x,y])))
            operations.extend(operation_distribution(tables,mode,seed))
            checks.append(dict(seed=seed,mode=mode,status=result["status"],
                               ledger_checks=result["checks"],normalization=result["validation"],
                               reconciliation=result["reconciliation"],sha256=manifest(directory)))
            print(seed,mode,result["status"],flush=True)
    for name,old in hashes.items():
        assert file_hash(root/name)==old,name
    pd.DataFrame(records).to_csv(out/"distributions.csv",index=False)
    pd.DataFrame(operations).to_csv(out/"operation_distribution.csv",index=False)
    pd.DataFrame(correlations).to_csv(out/"joint_correlations.csv",index=False)
    info = dict(seeds=list(seeds),transactions_per_corpus=transactions,real_train=len(train),
                real_proxy_controls=len(controls),complete_profiles=len(profiles),mapped_operations=coverage,
                input_sha256=hashes,checks=checks,
                calibration=dict(cohort="train_proxy_controls",block_size=32,
                                 operand_assignment_candidates=8,operation_mapping=MAPPING),
                limits=["Only proxy controls from real train calibrate the generator.",
                        "Opaque observed program categories are abstract read-only invocations, not program execution.",
                        "All synthetic instructions are outer instructions; CPI semantics are not modeled.",
                        "Slot gaps describe the selected observations, not the full network arrival process.",
                        "No compute units, logs, missing RPC payload or unknown quantities are imputed.",
                        "Amounts and initial balances are simulator state, not observed real amounts.",
                        "The old simulator uses the same base configuration and seeds."])
    (out/"validation.json").write_text(json.dumps(info,indent=2,default=str),encoding="utf-8")
    verify_results(root, out)



def slot_activity(tables):
    tx = tables["transactions"][["tx_id", "slot"]]
    payers = tables["transaction_accounts"].loc[
        lambda f: f.account_index.eq(0), ["tx_id", "account_id"]]
    return (tx.merge(payers, on="tx_id", how="left", validate="one_to_one")
            .groupby("slot").agg(transactions_per_occupied_slot=("tx_id", "size"),
                                  payers_per_occupied_slot=("account_id", "nunique")))


def verify_results(root, out):
    """Re-execute all calibrated seeds and verify saved observations and statistics."""
    root, out = Path(root), Path(out)
    info = json.loads((out/"validation.json").read_text(encoding="utf-8"))
    for name, old in info["input_sha256"].items():
        assert file_hash(root/name)==old, name
    splits = pd.read_parquet(root/"results/feature_analysis/splits.parquet")
    train = splits.loc[splits.analysis_split.eq("train")]
    real = load_observations(root/"data/processed/research", train.tx_id)
    controls = train.loc[train.label.eq(0),"tx_id"]
    normal = {name:table.loc[table.tx_id.isin(controls)].copy() for name,table in real.items()}
    profiles, coverage = calibration(normal)
    assert len(profiles)==info["complete_profiles"] and coverage==info["mapped_operations"]
    reference = {"proxy_controls":summarize(normal), "all_train":summarize(real)}
    slot_reference = {"proxy_controls":slot_activity(normal), "all_train":slot_activity(real)}
    saved, slots, replay_checks = [], [], []
    for check in info["checks"]:
        seed, mode = check["seed"], check["mode"]
        directory = out/"corpora"/mode/f"seed-{seed}"
        assert manifest(directory)==check["sha256"], (seed,mode)
        tables = load_observations(directory/"observed")
        observed = summarize(tables)
        for cohort, ref in reference.items():
            saved.extend(compare(ref,observed,seed,mode,cohort))
            slots.extend(compare(slot_reference[cohort],slot_activity(tables),seed,mode,cohort,
                                 ("transactions_per_occupied_slot","payers_per_occupied_slot")))
        if mode=="new":
            cfg = replace(Config(), seed=seed, transactions=info["transactions_per_corpus"])
            with TemporaryDirectory(prefix="replay-",dir=out) as tmp:
                result=export(cfg,Path(tmp),receipt_source=calibrated_source(profiles))
                hashes=manifest(Path(tmp))
                if hashes!=check["sha256"]:
                    raise AssertionError(f"Replay differs for seed {seed}: "
                                         f"{[k for k in hashes if hashes[k]!=check['sha256'].get(k)]}")
                assert result["checks"]==check["ledger_checks"]
                replay_checks.append(dict(seed=seed,identical_files=len(hashes),
                                          transactions=result["transactions"],reconciliation=result["reconciliation"]))
                print("reproduced",seed,len(hashes),flush=True)
    persisted = pd.read_csv(out/"distributions.csv")
    pd.testing.assert_frame_equal(pd.DataFrame(saved)[persisted.columns],persisted,
                                  check_dtype=False,rtol=1e-10,atol=1e-10)
    pd.DataFrame(slots).to_csv(out/"slot_activity.csv",index=False)
    operations = pd.read_csv(out/"operation_distribution.csv")
    comparisons=[]
    for seed in info["seeds"]:
        for cohort,real_mode in (("proxy_controls","real_controls"),("all_train","real_train")):
            for mode in ("old","new"):
                for category in ("abstract_operation","program"):
                    a=operations.loc[operations["mode"].eq(real_mode)&operations.category.eq(category)].set_index("value").fraction
                    b=operations.loc[operations["mode"].eq(mode)&operations.seed.eq(seed)&operations.category.eq(category)].set_index("value").fraction
                    delta=a.subtract(b,fill_value=0)
                    comparisons.append(dict(seed=seed,mode=mode,cohort=cohort,category=category,
                                            real_richness=len(a),synthetic_richness=len(b),
                                            total_variation=float(delta.abs().sum()/2)))
    pd.DataFrame(comparisons).to_csv(out/"categorical_comparison.csv",index=False)
    corr=pd.read_csv(out/"joint_correlations.csv")
    pairs=corr.pivot(index=["seed","cohort","first","second"],columns="mode",values="absolute_error")
    common=pairs.dropna()
    rows=[]
    for (seed,cohort),part in pairs.groupby(level=["seed","cohort"]):
        matched=part.dropna()
        rows.append(dict(seed=seed,cohort=cohort,possible_pairs=len(part),
                         old_defined=int(part.old.notna().sum()),new_defined=int(part.new.notna().sum()),
                         common_pairs=len(matched),old_common_mae=matched.old.mean(),
                         new_common_mae=matched.new.mean(),new_all_mae=part.new.mean()))
    pd.DataFrame(rows).to_csv(out/"joint_summary.csv",index=False)
    for name, old in info["input_sha256"].items():
        assert file_hash(root/name)==old, name
    audit=dict(replays=replay_checks, verified_corpus_manifests=len(info["checks"]),
               verified_distribution_rows=len(persisted),input_hashes_reverified=len(info["input_sha256"]),
               common_correlation_pairs=len(common))
    (out/"reproducibility.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(audit,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--output",type=Path,default=Path("results/simulation_calibration"))
    parser.add_argument("--transactions",type=int,default=750)
    parser.add_argument("--verify-existing",action="store_true")
    args = parser.parse_args()
    if args.verify_existing:
        verify_results(args.root,args.output)
    else:
        run(args.root,args.output,transactions=args.transactions)


if __name__=="__main__":
    main()

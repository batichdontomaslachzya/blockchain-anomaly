"""Batch selected transactions; independent indexed history, no label inputs."""
from collections import Counter, defaultdict
from decimal import Decimal
from functools import lru_cache
from itertools import groupby
import json
from pathlib import Path
from time import perf_counter

import networkx as nx
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ..graphs.construction import TRANSFER_OPS, quote
from ..graphs.storage import GraphStore
from ..graphs.schema import RELATION_TYPES
from .catalog import GROUPS, OPS, columns
from .local import (MAX_MOTIF_N, MAX_PATH_N, MAX_SPECTRAL_N, FIN_NAMES,
                    NODE_TYPES, connectivity, financial_layers, motifs, spectral, shares)
from .temporal import History

DTYPES = {"int64":pa.int64(), "float64":pa.float64(), "decimal128":pa.decimal128(38,0),
          "decimal128_1":pa.decimal128(38,1)}
TRANSFER = set(TRANSFER_OPS)
AUTHORITY = {"approve","approve_checked","revoke","set_authority","set_owner",
             "freeze_account","thaw_account","assign"}
ACCOUNT = {"create_associated_token_account","initialize_account","close_account",
           "initialize_immutable_owner","get_account_data_size","sync_native","allocate",
           "allocate_with_seed","initialize_mint","create_token","initialize_nonce","advance_nonce"}
COMPUTE = {"set_compute_unit_price","set_compute_unit_limit","request_heap_frame",
           "set_loaded_accounts_data_size_limit","request_units"}
SWAP = {"swap","swap2","swap_v2","swap_base_input","swap_base_output","swap_exact_out",
        "swap_exact_out2","buy","sell","buy_exact_quote_in"}


def operation_family(op):
    if op is None:
        return "unknown"
    if op in TRANSFER:
        return "transfer"
    if op in AUTHORITY:
        return "authority"
    if op in ACCOUNT:
        return "account"
    if op in COMPUTE:
        return "compute"
    if op in SWAP:
        return "swap"
    if op in ("mint","mint_to","burn"):
        return "burn" if op=="burn" else "mint"
    return "other"


def batch_rows(db, sql, params=()):
    for batch in db.execute(sql,params).fetch_record_batch(512):
        yield from batch.to_pylist()


def source_views(db, source):
    for name in ("transactions","transaction_accounts","instructions","transfers"):
        db.execute(f"CREATE VIEW normalized_{name} AS SELECT * FROM "
                   f"read_parquet({quote(Path(source)/(name+'.parquet'))})")


def choose(db, ids=None, limit=None):
    if ids is not None:
        db.execute("CREATE TEMP TABLE requested AS SELECT unnest(?) AS tx_id",[list(ids)])
    where = ("WHERE tx_id IN (SELECT tx_id FROM requested)" if ids is not None else "")
    sample = f"ORDER BY md5(tx_id),tx_id LIMIT {int(limit)}" if limit is not None else ""
    db.execute(f"CREATE TEMP TABLE chosen AS SELECT tx_id FROM transactions {where} {sample}")
    count = db.execute("SELECT count(*) FROM chosen").fetchone()[0]
    if ids is not None and limit is None and count != len(set(ids)):
        raise ValueError("Selected transaction missing from observed graph")
    return count


def local_rows(db):
    operations = ",".join(map(quote, sorted(TRANSFER)))
    baseline_rows=list(batch_rows(db, f"""
        WITH ac AS (
            SELECT tx_id,count(DISTINCT account_id) AS accounts,
                count(*) FILTER(WHERE signer IS TRUE) AS signers,
                count(*) FILTER(WHERE signer IS NULL) AS unknown_signers
            FROM normalized_transaction_accounts SEMI JOIN chosen USING(tx_id) GROUP BY tx_id
        ), ins AS (
            SELECT tx_id,count(*) AS instructions,
                count(*) FILTER(WHERE inner_index IS NULL) AS outer_count,
                count(*) FILTER(WHERE inner_index IS NOT NULL) AS inner_count,
                count(DISTINCT program_id) AS programs,list(operation) AS operations
            FROM normalized_instructions SEMI JOIN chosen USING(tx_id) GROUP BY tx_id
        ), money AS (
            SELECT tx_id,count(*) AS native_events,sum(amount_atoms) AS known_atoms,
                CASE WHEN count(amount_atoms)=count(*) THEN sum(amount_atoms) END AS total_atoms
            FROM normalized_transfers SEMI JOIN chosen USING(tx_id)
            WHERE outcome='settled' AND asset_type='native'
                AND operation IN ({operations}) AND source_account IS NOT NULL
                AND destination_account IS NOT NULL GROUP BY tx_id
        )
        SELECT t.tx_id,t.node_id,n.fee_atoms,n.compute_units,n.signer_count,
            n.execution_status,ac.accounts,ac.signers,ac.unknown_signers,
            ins.instructions,ins.outer_count,ins.inner_count,ins.programs,ins.operations,
            money.native_events,money.known_atoms,money.total_atoms
        FROM chosen c JOIN transactions t USING(tx_id)
            JOIN normalized_transactions n USING(tx_id)
            LEFT JOIN ac USING(tx_id) LEFT JOIN ins USING(tx_id)
            LEFT JOIN money USING(tx_id)
        ORDER BY t.tx_id
    """))
    # Sort selected narrow event rows once, then stream one transaction at a time.
    # No list aggregation over the full event table and no per-object Parquet scan.
    edge_rows=batch_rows(db,"""
        SELECT tx_id,src,dst,edge_id,relation,asset,amount_atoms
        FROM edges SEMI JOIN chosen USING(tx_id) ORDER BY tx_id,edge_id
    """)
    groups=groupby(edge_rows,key=lambda e:e["tx_id"])
    current=next(groups,None)
    for row in baseline_rows:
        tx=row["tx_id"]
        if current is not None and current[0]<tx:
            raise ValueError("Selected edge has no matching transaction")
        if current is not None and current[0]==tx:
            row["event_rows"]=list(current[1])
            current=next(groups,None)
        else:
            row["event_rows"]=[]
        yield row
    if current is not None:
        raise ValueError("Unmatched selected graph edges")


def baseline(row):
    counts=Counter(operation_family(op) for op in (row["operations"] or []))
    signer=row["signer_count"]
    if signer is None and row["accounts"] is not None and row["unknown_signers"]==0:
        signer=row["signers"]
    status=row["execution_status"]
    result=dict(base_fee_atoms=row["fee_atoms"],base_compute_units=row["compute_units"],
        base_account_count=row["accounts"] or 0,base_signer_count=signer,
        base_instruction_count=row["instructions"] or 0,base_outer_count=row["outer_count"] or 0,
        base_inner_count=row["inner_count"] or 0,base_program_count=row["programs"] or 0,
        base_success=int(status=="success") if status in ("success","failed") else None,
        base_native_events=row["native_events"] or 0,base_native_known_atoms=row["known_atoms"],
        base_native_total_atoms=row["total_atoms"])
    result.update({"base_op_"+op:counts[op] for op in OPS})
    return result


@lru_cache(maxsize=32768)
def node_kind(node):
    return json.loads(node)[1]


def batch_local(row):
    """Single pass through events; graph libraries handle the simple projection."""
    nodes={row["node_id"]}
    pairs=set()
    indegree, outdegree = Counter(), Counter()
    relations = Counter()
    incoming, outgoing = defaultdict(Counter), defaultdict(Counter)
    programs = Counter()
    layers = defaultdict(list)
    loops=unknown_asset=0
    events=row["event_rows"] or []
    for e in events:
        u,v,r=e["src"],e["dst"],e["relation"]
        nodes.update((u,v))
        pairs.add((u,v))
        loops += u==v
        indegree[v]+=1
        outdegree[u]+=1
        relations[r]+=1
        incoming[r][v]+=1
        outgoing[r][u]+=1
        if r=="invokes":
            programs[v]+=1
        if r=="settled_transfer":
            if e["asset"] is None:
                unknown_asset+=1
            else:
                layers[e["asset"]].append((u,v,e["amount_atoms"]))
    simple=nx.DiGraph()
    # Sorted insertion order keeps floating computations reproducible.
    simple.add_nodes_from(sorted(nodes))
    simple.add_edges_from(sorted((u,v) for u,v in pairs if u!=v))
    return simple, indegree, outdegree, pairs, relations, incoming, outgoing, programs, (
        layers, loops, unknown_asset, len(events))


def batch_structural(state):
    s,indeg,outdeg,pairs,*_,extra=state
    _,loops,_,m=extra
    n=len(s)
    k=s.number_of_edges()
    return dict(
        struct_nodes=n,struct_edges=m,struct_pairs=k,
        struct_parallel_events=m-len(pairs),struct_loops=loops,
        struct_max_in_degree=max(indeg.values(),default=0),
        struct_max_out_degree=max(outdeg.values(),default=0),
        struct_max_in_centrality=max(dict(s.in_degree()).values(),default=0)/(n-1)
        if n>1 else None,
        struct_max_out_centrality=max(dict(s.out_degree()).values(),default=0)/(n-1)
        if n>1 else None,
        struct_max_neighbors=max((len(set(s.pred[v]) | set(s.succ[v]))
                                  for v in s),default=0),
        struct_density=k/(n*(n-1)) if n>1 else None,
        struct_reciprocity=sum((v,u) in pairs for u,v in s.edges())/k if k else None)


def batch_heterogeneous(state):
    s,_,_,_,relations,incoming,outgoing,programs,_=state
    kinds=Counter(node_kind(n) for n in s)
    result={"hetero_nodes_"+k:kinds[k] for k in NODE_TYPES}
    for r in RELATION_TYPES:
        result.update({"hetero_edges_"+r:relations[r],
                       "hetero_max_in_"+r:max(incoming[r].values(),default=0),
                       "hetero_max_out_"+r:max(outgoing[r].values(),default=0)})
    result["hetero_edge_entropy"]=shares(list(relations.values()))[0]
    result["hetero_program_hhi"]=shares(list(programs.values()))[1]
    return result

def temporal_batch(db, expensive_ids, windows):
    if not expensive_ids:
        return {}
    # Only scan observed history in the union of the bounded target slot windows.
    db.execute("CREATE TEMP TABLE anchors AS SELECT tx_id,slot FROM transactions "
               "WHERE tx_id IN (SELECT unnest(?))",[sorted(expensive_ids)])
    # Merged intervals prevent scanning unrelated history; SQL semi join avoids
    # multiplying history records when target windows overlap.
    slots=[r[0] for r in db.execute(
        "SELECT DISTINCT slot FROM anchors WHERE slot IS NOT NULL ORDER BY slot").fetchall()]
    intervals=[]
    for slot in slots:
        lower=max(0,slot-2*max(windows)+1)
        if intervals and lower<=intervals[-1][1]+1:
            intervals[-1]=(intervals[-1][0],slot)
        else:
            intervals.append((lower,slot))
    db.execute("CREATE TEMP TABLE intervals(lo BIGINT,hi BIGINT)")
    if intervals:
        db.executemany("INSERT INTO intervals VALUES (?,?)",intervals)
    db.execute("""
        CREATE TEMP TABLE historical_tx AS SELECT t.tx_id,t.slot,t.tx_index,t.block_time
        FROM transactions t
        WHERE EXISTS (SELECT 1 FROM intervals r WHERE t.slot BETWEEN r.lo AND r.hi)
    """)
    sql="""
        WITH events AS (
            SELECT tx_id,
                list(src) FILTER(WHERE relation='participates') AS participants,
                list(struct_pack(u:=src,v:=dst)) FILTER(
                    WHERE relation='settled_transfer') AS transfers
            FROM edges SEMI JOIN historical_tx USING(tx_id)
            WHERE relation IN ('participates','settled_transfer') GROUP BY tx_id
        )
        SELECT t.tx_id,t.slot,t.tx_index,t.block_time,e.participants,e.transfers
        FROM historical_tx t LEFT JOIN events e USING(tx_id)
        ORDER BY slot,tx_index NULLS LAST,tx_id
    """
    hist=History(windows)
    result={}
    for row in batch_rows(db,sql):
        slot,index,tx=row["slot"],row["tx_index"],row["tx_id"]
        participants=row["participants"] or []
        transfers=[(e["u"],e["v"]) for e in row["transfers"] or []]
        hist.expire(slot)
        if tx in expensive_ids:
            result[tx]=hist.features(slot,index,participants)
        hist.add(slot,index,tx,row["block_time"],participants,transfers)
    for name in ("historical_tx","intervals","anchors"):
        db.execute("DROP TABLE "+name)
    return result


def to_table(records, specs):
    schema=pa.schema([(r["name"],DTYPES[r["dtype"]]) for r in specs])
    arrays=[]
    for spec in specs:
        name=spec["name"]
        values=[row.get(name) for row in records]
        if spec["dtype"].startswith("decimal128"):
            values=[Decimal(v) if v is not None else None for v in values]
        elif spec["dtype"]=="float64":
            values=[float(v) if v is not None else None for v in values]
        arrays.append(pa.array(values,type=DTYPES[spec["dtype"]]))
    return pa.Table.from_arrays(arrays,schema=schema)


def write_table(table, path):
    pq.write_table(table,path,compression="zstd")


def coverage(table,specs,skipped,domain):
    result=[]
    for spec in specs:
        name=spec["name"]
        a=table[name]
        nan=inf=0
        if pa.types.is_floating(a.type):
            nan=pc.sum(pc.is_nan(a)).as_py() or 0
            inf=pc.sum(pc.is_inf(a)).as_py() or 0
        if nan or inf:
            raise ValueError("Nonfinite feature: "+name)
        nonnull=len(a)-a.null_count
        distinct=pc.count_distinct(a).as_py() if nonnull else 0
        not_applicable=len(a) if spec["applicability"] in ("real","synthetic") and (
            spec["applicability"]!=domain) else 0
        skipped_count=0 if not_applicable else skipped.get(name,0)
        if skipped_count+not_applicable>a.null_count:
            raise ValueError("Invalid coverage: "+name)
        result.append(dict(feature=name,group=spec["group"],table=spec["table"],rows=len(a),
            nonnull=nonnull,null=a.null_count,skipped=skipped_count,
            not_applicable=not_applicable,undefined=a.null_count-skipped_count-not_applicable,
            distinct=distinct,constant=nonnull>0 and distinct==1,nan=nan,infinity=inf))
    return result


def extract(source,graph_path,output,*,ids=None,limit=None,expensive_limit=256,
            windows=(8,32),domain="real"):
    output=Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    records={group:[] for group in GROUPS}
    keys,asset_keys,asset_rows=[],[],[]
    skipped=Counter()
    reasons=Counter()
    times=Counter()
    started=perf_counter()
    with GraphStore(graph_path) as store:
        db=store.db
        db.execute(f"SET temp_directory={quote(output/'spill')}")
        source_views(db,source)
        count=choose(db,ids,limit)
        # Stable hash sampling, independent of labels and feature values.
        expensive_ids={r[0] for r in db.execute("SELECT tx_id FROM chosen "
            "ORDER BY md5(tx_id),tx_id LIMIT ?",[expensive_limit]).fetchall()}
        t=perf_counter()
        histories=temporal_batch(db,expensive_ids,windows)
        times["temporal"]=perf_counter()-t
        t=perf_counter()
        for row in local_rows(db):
            tx=row["tx_id"]
            keys.append(tx)
            expensive=tx in expensive_ids
            st=perf_counter()
            records["baseline"].append(baseline(row))
            times["baseline"]+=perf_counter()-st
            st=perf_counter()
            state=batch_local(row)
            simple=state[0]
            times["assembly"]+=perf_counter()-st
            functions=(
                ("structural",lambda:batch_structural(state)),
                ("connectivity",lambda:connectivity(simple,expensive,simple)),
                ("heterogeneous",lambda:batch_heterogeneous(state)),
                ("motifs",lambda:motifs(simple,expensive,simple)),
                ("spectral",lambda:spectral(simple,expensive,simple)))
            for group,fn in functions:
                st=perf_counter()
                values=fn()
                records[group].append(values)
                times[group]+=perf_counter()-st
                bounded=group=="motifs" and len(simple)>MAX_MOTIF_N or (
                    group=="spectral" and len(simple)>MAX_SPECTRAL_N)
                if group in ("motifs","spectral") and (not expensive or bounded):
                    skipped.update(values.keys())
                    reasons[group+("_sample" if not expensive else "_size")]+=1
                if group=="connectivity" and (not expensive or len(simple)>MAX_PATH_N):
                    skipped.update(("conn_reachable_fraction","conn_mean_reachable_distance",
                                    "conn_max_radius1","conn_max_radius2"))
                    reasons[group+("_sample" if not expensive else "_size")]+=1
            st=perf_counter()
            layers=financial_layers(state[-1][0])
            native=layers.get("native",{})
            values={"fin_native_"+n:native.get(n) for n in FIN_NAMES}
            for n in ("event_count","known_count","unknown_count"):
                values["fin_native_"+n]=native.get(n,0)
            values["fin_unknown_asset_events"]=state[-1][2]
            records["financial"].append(values)
            for asset,values in sorted(layers.items()):
                asset_keys.append((tx,asset))
                asset_rows.append({"asset_"+k:v for k,v in values.items()})
            times["financial"]+=perf_counter()-st
            records["temporal"].append(histories.get(tx,{}))
            if not expensive:
                skipped.update(r["name"] for r in columns("temporal"))
                reasons["temporal_sample"]+=1
        times["batch_and_io"]=max(0,perf_counter()-t-sum(
            times[k] for k in times if k!="temporal"))
    if len(keys)!=count or len(set(keys))!=count:
        raise ValueError("Feature alignment error")
    # Keys and all predictor columns are physically separate; row order is explicit.
    write_table(pa.table({"row_id":pa.array(range(count),type=pa.int64()),
                          "tx_id":pa.array(keys,type=pa.string())}),output/"keys.parquet")
    write_table(pa.table({"row_id":pa.array(range(len(asset_keys)),type=pa.int64()),
                          "tx_id":pa.array([k[0] for k in asset_keys],type=pa.string()),
                          "asset":pa.array([k[1] for k in asset_keys],type=pa.string())}),
                output/"asset_keys.parquet")
    checks=[]
    for group in GROUPS:
        specs=columns(group)
        table=to_table(records[group],specs)
        checks.extend(coverage(table,specs,skipped,domain))
        write_table(table,output/(group+".parquet"))
    specs=columns("financial","asset")
    table=to_table(asset_rows,specs)
    checks.extend(coverage(table,specs,skipped,domain))
    write_table(table,output/"asset_financial.parquet")
    # Known mathematical duplicates are retained, measured, not selected away.
    duplicate_pairs=[("base_native_events","fin_native_event_count"),
                     ("base_native_known_atoms","fin_native_known_volume_atoms"),
                     ("base_native_total_atoms","fin_native_volume_atoms"),
                     ("base_instruction_count","hetero_edges_contains"),
                     ("base_account_count","hetero_max_in_participates")]
    flattened={k:[r.get(k) for r in rows] for group,rows in records.items()
               for k in (rows[0].keys() if rows else [])}
    duplicates=[dict(left=a,right=b,equal=flattened.get(a)==flattened.get(b))
                for a,b in duplicate_pairs]
    if not all(x["equal"] for x in duplicates[:4]):
        raise ValueError("Expected normalized/graph equivalence failed")
    size=sum(p.stat().st_size for p in output.glob("*.parquet"))
    return dict(objects=count,asset_objects=len(asset_keys),expensive_selected=len(expensive_ids),
                temporal_computed=len(histories),seconds=perf_counter()-started,bytes=size,
                group_seconds=dict(times),skip_reasons=dict(reasons),
                coverage=checks,duplicates=duplicates)

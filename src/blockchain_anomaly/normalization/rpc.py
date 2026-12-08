"""Stream RPC transactions into the Common Data Model."""
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field

from .decoders import (
    PROGRAM_NAMES, SUPPORTED, SYSTEM, Parsed, decode, exact, keys_for, outcomes,
)

from .encoding import unbase58


def json_text(value):
    return json.dumps(value,ensure_ascii=False,separators=(",",":"),
        sort_keys=True) if value is not None else None


def timestamp(seconds):
    return seconds*1_000_000 if seconds is not None else None


def at(items,index):
    return items[index] if isinstance(index,int) and 0<=index<len(items) else None


@dataclass(slots=True)
class Evidence:
    roles: set = field(default_factory=set)
    min_slot: int | None = None
    max_slot: int | None = None
    min_time: int | None = None
    max_time: int | None = None

    def add(self,role,slot,when):
        if role:
            self.roles.add(role)
        if slot is not None:
            self.min_slot=slot if self.min_slot is None else min(self.min_slot,slot)
            self.max_slot=slot if self.max_slot is None else max(self.max_slot,slot)
        if when is not None:
            self.min_time=when if self.min_time is None else min(self.min_time,when)
            self.max_time=when if self.max_time is None else max(self.max_time,when)

    def lifetime(self):
        return self.min_slot,self.max_slot,self.min_time,self.max_time


class Dimension:
    def __init__(self):
        self.accounts={}
        self.programs={}

    def account(self,address,role,slot,when):
        if address:
            item=self.accounts.get(address)
            if item is None:
                item=self.accounts[address]=Evidence()
            item.add(role,slot,when)

    def program(self,address,slot,when,executed):
        if address:
            item=self.programs.get(address)
            if item is None:
                item=self.programs[address]=Evidence()
            item.add(None,slot,when)
            self.account(address,"program" if executed or address in PROGRAM_NAMES else None,
                slot,when)

    def write(self,sink):
        for address,item in sorted(self.accounts.items()):
            roles=sorted(item.roles)
            classification=roles[0] if len(roles)==1 else "conflicting" if roles else "unknown"
            sink.put("accounts",address,classification,roles,*item.lifetime())
        for address,item in sorted(self.programs.items()):
            sink.put("programs",address,PROGRAM_NAMES.get(address),address in SUPPORTED,
                *item.lifetime())


@dataclass(slots=True)
class TransactionRef:
    slot: int | None
    time: int | None
    position: int | None
    outcome: str
    fee: int | None


def put_balance(sink,txid,bid,index,account,asset,mint,left,right,left_dec=None,right_dec=None,
                left_owner=None,right_owner=None,left_program=None,right_program=None,
                reported_pre=None,reported_post=None,evidence="rpc_exact"):
    delta=right-left if left is not None and right is not None else None
    sink.put("balance_changes",txid,bid,index,account,asset,mint,left,right,delta,left_dec,
        right_dec,left_owner,
             right_owner,left_program,right_program,reported_pre,reported_post,evidence)


def overlay_token_metadata(asset_mint,decimals,source,destination,token_specs):
    available=token_specs.get(source,set()) | token_specs.get(destination,set())
    mints={mint for mint,_ in available}
    mint=asset_mint if asset_mint is not None else next(iter(mints)) if len(mints)==1 else None
    known={d for m,d in available if m==mint and d is not None}
    if decimals is None and len(known)==1:
        decimals=next(iter(known))
    return mint,decimals


LOG_LINE=re.compile(r"^Program (\S+) (?:invoke \[(\d+)\]|(success)|failed: .*)$")


def cpi_outcomes(message,meta,addresses,cpi):
    """Exact sequence alignment. Incomplete log evidence never confirms a CPI."""
    if not cpi or meta.get("err") is not None:
        return {}
    expected=[]
    for outer,ix in enumerate(message.get("instructions") or []):
        expected.append(((outer,None),at(addresses,ix.get("programIdIndex")),1))
        for index,call in enumerate(cpi.get(outer,())):
            expected.append(((outer,index),at(addresses,call.get("programIdIndex")),
                call.get("stackHeight")))
    entries=[]
    stack=[]
    for line in meta.get("logMessages") or []:
        match=LOG_LINE.match(line)
        if not match:
            continue
        program,depth,success=match.groups()
        if depth:
            if int(depth)!=len(stack)+1:
                return {}
            stack.append(len(entries))
            entries.append([program,int(depth),None,stack[-2] if len(stack)>1 else None])
        else:
            if not stack or entries[stack[-1]][0]!=program:
                return {}
            entries[stack.pop()][2]="settled" if success else "attempted"
    if stack or len(entries)!=len(expected):
        return {}
    if any(p!=q or (height is not None and height!=depth) for (_,p,height),(q,depth,_,
        _) in zip(expected,entries,strict=True)):
        return {}
    result = {}
    for (key, _, _), (_, _, outcome, parent) in zip(expected, entries, strict=True):
        if key[1] is None:
            continue
        while parent is not None:
            if entries[parent][2] != "settled":
                outcome = "rolled_back" if outcome == "settled" else outcome
                break
            parent = entries[parent][3]
        result[key] = outcome
    return result


def parse_instruction(sink,dims,raw,txid,slot,when,outer,inner,parent,addresses,token_specs,err,
    known,stats,cpi_status):
    iid=f"{outer}:{'-' if inner is None else inner}"
    program_index=raw.get("programIdIndex")
    program=at(addresses,program_index)
    indices=raw.get("accounts") or []
    involved=[at(addresses,i) for i in indices]
    wire=raw.get("data")
    result=Parsed("unresolved_program" if program is None else "unsupported_program")
    if program in SUPPORTED:
        if wire is None:
            result=Parsed("missing_raw_data")
        else:
            try:
                result=decode(program,unbase58(wire),involved)
            except (TypeError,KeyError):
                result=Parsed("invalid_base58")
            if result.status.startswith("decoded") and any(address is None for address in involved):
                result=Parsed("unresolved_accounts",result.kind)
    outcome=outcomes(err,outer,inner is not None,known)
    if inner is not None and outcome=="settled":
        outcome=cpi_status.get((outer,inner),"unknown_cpi")
    dims.program(program,slot,when,inner is not None or outcome=="settled")
    sink.put("instructions",txid,iid,outer,inner,parent,raw.get("stackHeight"),program,
        program_index,wire,
             "base58" if wire is not None else None,json_text(raw.get("parsed")),result.status,
                 result.kind,outcome)
    for ordinal,(index,address) in enumerate(zip(indices,involved)):
        sink.put("instruction_accounts",txid,iid,ordinal,index,address)
        if address is None:
            stats["unresolved_instruction_accounts"]+=1
    if outcome=="settled":
        for addr,role in result.roles:
            dims.account(addr,role,slot,when)
    for number,transfer in enumerate(result.transfers):
        asset="native" if program==SYSTEM else "token"
        mint,decimals=transfer.mint,transfer.decimals
        if asset=="token":
            mint,decimals=overlay_token_metadata(mint,decimals,transfer.source,
                transfer.destination,token_specs)
        sink.put("transfers",txid,iid,number,program,transfer.kind,transfer.source,
            transfer.destination,mint,asset,
                 transfer.amount,decimals,transfer.authority,transfer.expected_fee,outcome)
    for number,change in enumerate(result.authorities):
        dims.account(change.new_authority,None,slot,when)
        sink.put("authority_changes",txid,iid,number,program,change.kind,change.target,
            change.old_authority,
                 change.new_authority,change.authority_type,change.allowance,change.decimals,
                     outcome)
    if result.swap:
        swap=result.swap
        sink.put("swaps",txid,iid,iid,program,swap.pool,None,result.kind,swap.mint_in,swap.mint_out,
                 swap.specified_in,swap.specified_out,swap.minimum_out,swap.maximum_in,None,
                     None,None,
                 outcome,"instruction_parameters",None)
    return iid


def write_rpc_tx(sink,dims,txid,value,ref,block_hash,stats):
    tx=value["transaction"]
    message=tx["message"]
    meta=value.get("meta") or {}
    err=meta.get("err")
    slot,when=ref.slot,ref.time
    keys,alt=keys_for(message,meta)
    if alt=="unresolved":
        stats["tx_unresolved_alt"]+=1
    addresses=[k.address for k in keys]
    sink.put("transactions",txid,slot,when,ref.position,
        str(value["version"]) if value.get("version") is not None else None,
             ref.outcome,json_text(err),ref.fee,meta.get("computeUnitsConsumed"),
                 meta.get("costUnits"),
             block_hash,message.get("recentBlockhash"),
                 (message.get("header") or {}).get("numRequiredSignatures"),
             tx.get("signatures"),meta.get("logMessages"),alt,
             "compiled" if "instructions" in message else "unavailable")
    for index,key in enumerate(keys):
        dims.account(key.address,None,slot,when)
        dims.account(key.lookup_table,"lookup_table",slot,when)
        sink.put("transaction_accounts",txid,index,key.address,key.signer,key.writable,
            key.source,key.lookup_table,key.lookup_index)
    pre,post=meta.get("preBalances") or [],meta.get("postBalances") or []
    for index in range(max(len(pre),len(post))):
        put_balance(sink,txid,f"sol:{index}",index,at(addresses,index),"native",None,
            exact(at(pre,index)),exact(at(post,index)),9,9)
    token_specs=defaultdict(set)
    def side(name):
        return {(item["accountIndex"],item.get("mint")):item for item in meta.get(name) or []}
    token_pre,token_post=side("preTokenBalances"),side("postTokenBalances")
    for index,mint in sorted(token_pre.keys() | token_post.keys(),key=lambda x:(x[0],x[1] or "")):
        a,b=token_pre.get((index,mint),{}),token_post.get((index,mint),{})
        p,q=a.get("uiTokenAmount") or {},b.get("uiTokenAmount") or {}
        addr=at(addresses,index)
        dims.account(addr,"token_account",slot,when)
        dims.account(mint,"mint",slot,when)
        dims.account(a.get("owner"),None,slot,when)
        dims.account(b.get("owner"),None,slot,when)
        for item in (a,b):
            if item.get("programId"):
                dims.program(item["programId"],slot,when,True)
        for amount in (p,q):
            if mint and amount:
                token_specs[addr].add((mint,amount.get("decimals")))
        put_balance(sink,txid,f"token:{index}:{mint or ''}",index,addr,"token",mint,
                    exact(p.get("amount")),exact(q.get("amount")),p.get("decimals"),
                        q.get("decimals"),
                    a.get("owner"),b.get("owner"),a.get("programId"),b.get("programId"))
    cpi={}
    for entry in meta.get("innerInstructions") or []:
        cpi.setdefault(entry["index"],[]).extend(entry["instructions"])
    outer_instructions=message.get("instructions") or []
    args=(addresses,token_specs,err,"err" in meta,stats,cpi_outcomes(message,meta,addresses,cpi))
    for outer in sorted(set(range(len(outer_instructions))) | cpi.keys()):
        top=at(outer_instructions,outer)
        root=parse_instruction(sink,dims,top,txid,slot,when,outer,None,None,
            *args) if top is not None else None
        stack={1:root}
        for inner,call in enumerate(cpi.get(outer,())):
            height=call.get("stackHeight")
            if isinstance(height,int) and height>=2:
                stack={h:i for h,i in stack.items() if h<height}
                parent=stack.get(height-1)
                iid=parse_instruction(sink,dims,call,txid,slot,when,outer,inner,parent,*args)
                stack[height]=iid
            else:
                parse_instruction(sink,dims,call,txid,slot,when,outer,inner,None,*args)
                stack={1:root}

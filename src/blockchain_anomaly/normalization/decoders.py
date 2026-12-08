"""Solana compiled-message adapter. Instruction amounts describe encoded intent."""
from dataclasses import dataclass, replace
from decimal import Decimal
from hashlib import sha256
from struct import error as StructError, unpack_from

from .encoding import DEX, SYSTEM, TOKEN, TOKEN_2022 as TOKEN22, base58

VOTE = "Vote111111111111111111111111111111111111111"
COMPUTE = "ComputeBudget111111111111111111111111111111"
ALT = "AddressLookupTab1e1111111111111111111111111"
ATA = "ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL"
PROGRAM_NAMES = {value: key for key, value in DEX.items()}
PROGRAM_NAMES.update({SYSTEM:"system",TOKEN:"spl_token",TOKEN22:"token_2022",VOTE:"vote",
                      COMPUTE:"compute_budget",ALT:"address_lookup_table",ATA:"associated_token"})
SUPPORTED = {SYSTEM,TOKEN,TOKEN22,ATA,COMPUTE} | {DEX[k] for k in
    ("raydium_v4","raydium_cpmm","raydium_clmm","orca_whirlpool","pump_amm","meteora_dlmm_v2")}


def exact(value):
    """Return original integral atoms, never coerce a float or truncate."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, str, Decimal)):
        raise ValueError("exact amount required")
    number = Decimal(value) if isinstance(value, str) else value
    if isinstance(number,
        Decimal) and (not number.is_finite() or number != number.to_integral_value()):
        raise ValueError("amount is not integral")
    integer = int(number)
    if abs(integer) >= 10**38:
        raise ValueError("amount outside DECIMAL(38,0)")
    return integer


def reported(value):
    return str(Decimal.from_float(value)) if isinstance(value,
        float) else str(value) if value is not None else None


@dataclass(frozen=True, slots=True)
class Key:
    address: str | None
    signer: bool | None
    writable: bool | None
    source: str
    lookup_table: str | None = None
    lookup_index: int | None = None


def keys_for(message, meta):
    keys = message.get("accountKeys", [])
    header = message.get("header") or {}
    signers = header.get("numRequiredSignatures")
    ro_signers = header.get("numReadonlySignedAccounts")
    ro_others = header.get("numReadonlyUnsignedAccounts")
    if all(isinstance(value, int) for value in (signers, ro_signers, ro_others)):
        result = [Key(address,i < signers,
            i < signers-ro_signers if i < signers else i < len(keys)-ro_others,
                      "static") for i,address in enumerate(keys)]
    else:
        result = [Key(address,None,None,"static") for address in keys]
    lookups = message.get("addressTableLookups") or []
    loaded = (meta or {}).get("loadedAddresses") or {}
    valid = True
    for side in ("writable","readonly"):
        expected = [(lookup["accountKey"],
            i) for lookup in lookups for i in lookup[f"{side}Indexes"]]
        actual = loaded.get(side) or []
        if len(expected) != len(actual):
            valid = False
        if not lookups and actual:
            result.extend(Key(address,False,side=="writable",
                "lookup_unmapped") for address in actual)
        elif len(expected) == len(actual):
            result.extend(Key(address,False,side=="writable","lookup",table,i)
                          for (table,i),address in zip(expected,actual))
        else:
            # A partial/malformed response cannot establish the mapping even for a prefix.
            result.extend(Key(None,False,side=="writable","lookup",table,i) for table,i in expected)
    return result, ("unresolved" if not valid else "resolved" if lookups else "not_applicable")


def outcomes(err, outer, inner, known):
    if not known:
        return "unknown"
    if err is None:
        return "settled"
    failure = err.get("InstructionError") if isinstance(err, dict) else None
    if isinstance(failure, list) and failure and isinstance(failure[0], int):
        if outer > failure[0]:
            return "not_reached"
        if outer == failure[0] and not inner:
            return "attempted"
        return "rolled_back"
    return "rolled_back" if inner else "unknown_failed"


@dataclass(frozen=True, slots=True)
class Transfer:
    kind: str
    source: str | None
    destination: str | None
    mint: str | None
    amount: int | None
    decimals: int | None
    authority: str | None = None
    expected_fee: int | None = None


@dataclass(frozen=True, slots=True)
class Authority:
    kind: str
    target: str | None
    old_authority: str | None
    new_authority: str | None
    authority_type: str
    allowance: int | None = None
    decimals: int | None = None


@dataclass(frozen=True, slots=True)
class Swap:
    pool: str | None
    mint_in: str | None
    mint_out: str | None
    specified_in: int | None
    specified_out: int | None
    minimum_out: int | None
    maximum_in: int | None


@dataclass(frozen=True, slots=True)
class Parsed:
    status: str
    kind: str | None = None
    transfers: tuple = ()
    authorities: tuple = ()
    swap: Swap | None = None
    roles: tuple = ()


def u64(data, offset):
    return unpack_from("<Q",data,offset)[0]


def operation(kind, roles=(), transfer=None, authority=None, swap=None):
    return Parsed("decoded",kind,(transfer,) if transfer else (), (authority,
        ) if authority else (),swap,tuple(roles))


def require(condition):
    if not condition:
        raise ValueError("invalid instruction layout")


def option_key(data):
    require(data == b"\0" or (len(data)==33 and data[0]==1))
    return base58(data[1:]) if data[0] else None


def system(data, a):
    tag = unpack_from("<I",data)[0]
    if tag in (0,2,5,11):
        if tag == 11:
            require(len(data)>=52 and len(data)==52+u64(data,12))
        else:
            require(len(data)=={0:52,2:12,5:12}[tag])
        dst = 2 if tag==11 else 1
        kind = {0:"create_account_funding",2:"sol_transfer",5:"nonce_withdraw",
            11:"sol_transfer_with_seed"}[tag]
        return operation(kind,transfer=Transfer(kind,a[0],a[dst],None,u64(data,4),9,
                         a[1] if tag==11 else a[4] if tag==5 else a[0]))
    if tag in (1,7):
        require(len(data)==36)
        kind = "assign" if tag==1 else "authorize_nonce"
        return operation(kind,authority=Authority(kind,a[0],a[1] if tag==7 else None,
            base58(data[4:]),
                         "program_owner" if tag==1 else "nonce_authority"))
    if tag==10:
        length=u64(data,36)
        require(len(data)==76+length)
        return operation("assign_with_seed",authority=Authority("assign_with_seed",a[0],None,
                         base58(data[44+length:]),"program_owner"))
    if tag==3:
        length=u64(data,36)
        require(len(data)==92+length)
        kind="create_account_with_seed_funding"
        return operation(kind,transfer=Transfer(kind,a[0],a[1],None,u64(data,44+length),9,a[0]))
    if tag==9:
        length=u64(data,36)
        require(len(data)==84+length)
        return operation("allocate_with_seed")
    simple={4:("advance_nonce",4),6:("initialize_nonce",36),8:("allocate",12),
        12:("upgrade_nonce",4)}
    if tag in simple:
        kind,size=simple[tag]
        require(len(data)==size)
        return operation(kind)
    return Parsed("unsupported_opcode")


AUTH_TYPES = {
    0:"mint_authority",1:"freeze_authority",2:"account_owner",3:"close_authority",
    4:"transfer_fee_config",5:"withheld_withdraw",6:"close_mint",7:"interest_rate",
    8:"permanent_delegate",9:"confidential_transfer_mint",10:"transfer_hook_program",
    11:"confidential_transfer_fee",12:"metadata_pointer",13:"group_pointer",
    14:"group_member_pointer",15:"scaled_ui_amount",16:"pause_authority",
}


def token(data, a, extended):
    tag = data[0]
    if tag in (3,7,8,12,14,15) or (extended and data[:2]==bytes((26,1))):
        fee = tag==26
        checked = tag in (12,14,15) or fee
        start=2 if fee else 1
        require(len(data)==start+8+int(checked)+8*int(fee))
        quantity=u64(data,start)
        decimals=data[start+8] if checked else None
        expected_fee=u64(data,start+9) if fee else None
        if tag in (7,14):
            return operation("mint_to",((a[0],"mint"),(a[1],"token_account")),
                             Transfer("mint_to",None,a[1],a[0],quantity,decimals,a[2]))
        if tag in (8,15):
            return operation("burn",((a[0],"token_account"),(a[1],"mint")),
                             Transfer("burn",a[0],None,a[1],quantity,decimals,a[2]))
        dst=2 if checked else 1
        mint=a[1] if checked else None
        roles=[(a[0],"token_account"),(a[dst],"token_account")]
        if mint:
            roles.append((mint,"mint"))
        kind = ("transfer_checked_with_fee" if fee else
                "spl_transfer_checked" if checked else "spl_transfer")
        return operation(kind,roles,Transfer(kind,a[0],a[dst],mint,quantity,decimals,a[dst+1],
            expected_fee))
    if tag==6:
        require(len(data)>=3 and data[1] in AUTH_TYPES and (extended or data[1]<=3))
        kind=AUTH_TYPES[data[1]]
        target="mint" if data[1] not in (2,3) else "token_account"
        return operation("set_authority",((a[0],target),),authority=Authority("set_authority",
            a[0],a[1],
                         option_key(data[2:]),kind))
    if tag in (4,13,5):
        require(len(data)=={4:9,13:10,5:1}[tag])
        checked=tag==13
        delegate=2 if checked else 1
        actor=1 if tag==5 else delegate+1
        kind="revoke" if tag==5 else "approve_checked" if checked else "approve"
        roles=[(a[0],"token_account")]
        if checked:
            roles.append((a[1],"mint"))
        return operation(kind,roles,authority=Authority(kind,a[0],None,
            None if tag==5 else a[delegate],"delegate", u64(data,1) if tag!=5 else None,
                data[9] if checked else None))
    if tag in (0,20):
        require(len(data)>=35)
        option_key(data[34:])
        return operation("initialize_mint",((a[0],"mint"),))
    if tag in (1,16,18):
        require(len(data)==(1 if tag==1 else 33))
        return operation("initialize_account",((a[0],"token_account"),(a[1],"mint")))
    if tag in (2,19):
        require(len(data)==2)
        return operation("initialize_multisig",((a[0],"multisig"),))
    if tag==21:
        require(len(data)%2==1)
        return operation("get_account_data_size")
    if tag==23:
        require(len(data)==9)
        return operation("amount_to_ui_amount")
    if tag==24:
        require(len(data)>1)
        data[1:].decode("utf8")
        return operation("ui_amount_to_amount")
    if tag in (9,10,11,17,22):
        require(len(data)==1)
        kind={9:"close_account",10:"freeze_account",11:"thaw_account",17:"sync_native",
            22:"initialize_immutable_owner"}[tag]
        roles=[(a[0],"token_account")] if tag!=9 else []
        if tag in (10,11):
            roles.append((a[1],"mint"))
        return operation(kind,roles)
    return Parsed("unsupported_opcode")


def discriminator(name):
    return sha256(("global:"+name).encode()).digest()[:8]


DEX_OPS = {}
def add_dex(key,names):
    DEX_OPS.setdefault(DEX[key],{}).update((discriminator(name),name) for name in names)
add_dex("pump_amm",("buy","sell","buy_exact_quote_in"))
add_dex("orca_whirlpool",("swap","swap_v2"))
add_dex("raydium_cpmm",("swap_base_input","swap_base_output"))
add_dex("raydium_clmm",("swap","swap_v2"))
add_dex("meteora_dlmm_v2",("swap","swap2","swap_exact_out","swap_exact_out2"))


def dex(program,data,a):
    inp=out=None
    if program==DEX["raydium_v4"]:
        if not data or data[0] not in (9,11):
            return Parsed("unsupported_opcode")
        require(len(data)==17)
        kind="swap_base_input" if data[0]==9 else "swap_base_output"
        pool=a[1]
        first,second=u64(data,1),u64(data,9)
        input_mode=data[0]==9
    else:
        kind=DEX_OPS.get(program,{}).get(data[:8])
        if kind is None:
            return Parsed("unsupported_opcode")
        first,second=u64(data,8),u64(data,16)
        input_mode=True
        if program==DEX["pump_amm"]:
            pool=a[0]
            inp,out=(a[3],a[4]) if kind=="sell" else (a[4],a[3])
            if kind=="buy":
                first,second=second,first
                input_mode=False
        elif program==DEX["raydium_cpmm"]:
            pool,inp,out=a[3],a[10],a[11]
            input_mode=kind=="swap_base_input"
        elif program==DEX["raydium_clmm"]:
            pool=a[2]
            require(data[40] in (0,1))
            input_mode=bool(data[40])
            if not input_mode:
                first,second=second,first
        elif program==DEX["orca_whirlpool"]:
            pool=a[4 if kind=="swap_v2" else 2]
            require(data[40] in (0,1) and data[41] in (0,1))
            input_mode=bool(data[40])
            if kind=="swap_v2":
                inp,out=(a[5],a[6]) if data[41] else (a[6],a[5])
            if not input_mode:
                first,second=second,first
        else:
            pool=a[0]
            input_mode="exact_out" not in kind
    # Exact-output families use first=max_in, second=amount_out after the swaps above.
    spec=Swap(pool,inp,out,first if input_mode else None,second if not input_mode else None,
              second if input_mode else None,first if not input_mode else None)
    return operation(kind,((pool,"pool"),(inp,"mint"),(out,"mint")),swap=spec)


COMPUTE_TAGS={0:("request_units",9),1:("request_heap_frame",5),2:("set_compute_unit_limit",5),
              3:("set_compute_unit_price",9),4:("set_loaded_accounts_data_size_limit",5)}


def known_prefix_size(program,data):
    """Lengths of supported envelopes where the program reads just the prefix."""
    if program==SYSTEM:
        tag=unpack_from("<I",data)[0]
        return {0:52,1:36,2:12,4:4,5:12,6:36,7:36,8:12,12:4}.get(tag,len(data))
    if program in (TOKEN,TOKEN22) and data:
        offset={0:34,20:34,6:2}.get(data[0])
        if offset is not None and len(data)>offset and data[offset] in (0,1):
            return offset+1+32*data[offset]
    if program==COMPUTE and data and data[0] in COMPUTE_TAGS:
        return COMPUTE_TAGS[data[0]][1]
    if program==DEX["raydium_v4"] and data and data[0] in (9,11):
        return 17
    return len(data)


def decode_prefix(program,data,accounts):
    if program==SYSTEM:
        return system(data,accounts)
    if program in (TOKEN,TOKEN22):
        return token(data,accounts,program==TOKEN22)
    if program==ATA:
        require(data in (b"",b"\0",b"\x01",b"\x02"))
        kind="recover_nested" if data==b"\x02" else "create_associated_token_account"
        return operation(kind,() if kind=="recover_nested" else ((accounts[1],"token_account"),
            (accounts[3],"mint")))
    if program==COMPUTE:
        if not data or data[0] not in COMPUTE_TAGS:
            return Parsed("unsupported_opcode")
        kind,size=COMPUTE_TAGS[data[0]]
        require(len(data)==size)
        return operation(kind)
    return dex(program,data,accounts)


def decode(program,data,accounts):
    if program is None:
        return Parsed("unresolved_program")
    if program not in SUPPORTED:
        return Parsed("unsupported_program")
    try:
        limit=known_prefix_size(program,data)
        parsed=decode_prefix(program,data[:limit],accounts)
    except (IndexError,ValueError,BufferError,StructError):
        return Parsed("malformed")
    if parsed.status=="decoded" and len(data)>limit:
        return replace(parsed,status="decoded_with_suffix")
    return parsed

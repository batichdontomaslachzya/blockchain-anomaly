"""Feature-level mathematical contract; references reuse graph_methods."""
from ..graph_methods.catalog import FIELDS, METHODS
from ..graphs.schema import RELATION_TYPES
from .local import FIN_NAMES, NODE_TYPES, TRIADS, MAX_MOTIF_N, MAX_PATH_N, MAX_SPECTRAL_N
from .temporal import TIME_NAMES

METHOD = {row[0]:dict(zip(FIELDS,row)) for row in METHODS}
# Real and simulated slot windows are independent observation scales.
WINDOWS = (8, 32, 4, 16)
REAL_WINDOWS = (8, 32)
SYNTHETIC_WINDOWS = (4, 16)
OPS = ("transfer","swap","authority","mint","burn","account","compute","other","unknown")
GROUPS = ("baseline","structural","connectivity","financial","heterogeneous",
          "temporal","motifs","spectral")
CATALOG = []


def add(name, group, formula, method, *, dtype="int64", units="count",
        graph="transaction typed multigraph", variables="n=vertices, m=observed edges",
        missing="Observed count; zero is not evidence of complete coverage.",
        complexity="O(n+m)", domain="real and synthetic; observed records only",
        level="completed transaction", table="transaction", bounds="[0,+inf)",
        observations="observed endpoints and event types", interpretation=None):
    ref = METHOD.get(method, {})
    CATALOG.append(dict(
        name=name, group=group, table=table, definition=formula, variables=variables,
        graph=graph, level=level, required_observations=observations, units=units,
        dtype=dtype, range=bounds, missing=missing, complexity=complexity,
        method=method, source=ref.get("source","Normalized transaction schema"),
        applicability=domain, interpretation=interpretation or formula))


def ratio(name, group, formula, method, **kwargs):
    add(name,group,formula,method,dtype="float64",units="fraction",bounds="[0,1]",
        missing="Null if denominator undefined or computation not performed.",**kwargs)


for name,formula,units,dtype in (
    ("fee_atoms","Observed fee","native atoms","decimal128"),
    ("compute_units","Observed execution compute units","compute units","int64"),
    ("account_count","Distinct observed transaction account identifiers","count","int64"),
    ("signer_count","Declared signer count, or all observed signer flags","count","int64"),
    ("instruction_count","Number of observed instruction records","count","int64"),
    ("outer_count","Number of instructions with null inner index","count","int64"),
    ("inner_count","Number of instructions with non-null inner index","count","int64"),
    ("program_count","Number of distinct observed invoked programs","count","int64"),
    ("success","1 for success, 0 for failed","binary","int64"),
):
    add("base_"+name,"baseline",formula,"normalized",units=units,dtype=dtype,
        graph="normalized transaction tables",observations="post-execution observations",
        missing="Null for unavailable measurement or unknown status; counts are observed.",
        bounds="[0,1]" if name=="success" else "[0,+inf)")
for op in OPS:
    add("base_op_"+op,"baseline","Observed instruction count in "+op+" operation family",
        "normalized",graph="normalized instructions",observations="decoded operation or null")
# Baseline finance uses normalized transfer observations, not graph topology.
for name,formula,dtype in (
    ("native_known_atoms","Sum of known settled native transfer amounts","decimal128"),
    ("native_total_atoms","Sum of settled native transfer amounts if all known","decimal128"),
    ("native_events","Number of observed settled native transfers","int64")):
    add("base_"+name,"baseline",formula,"weighted",dtype=dtype,
        units="count" if dtype=="int64" else "native atoms",
        graph="normalized transfer table",
        observations="confirmed transfer endpoints, outcome and asset",
        missing="Amounts null when no observed transfer or denominator incomplete.")
for name,definition,method in (
    ("nodes","|V|","multigraph"),("edges","|E|","multigraph"),
    ("pairs","Number of unique nonloop ordered pairs","directed"),
    ("parallel_events","m minus number of unique ordered pairs including loops","multigraph"),
    ("loops","Number of self-loop events","multigraph"),
    ("max_in_degree","max_v k_in(v) on multigraph","degree"),
    ("max_out_degree","max_v k_out(v) on multigraph","degree"),
    ("max_neighbors","max_v |N_in(v) union N_out(v)| on simple graph","degree")):
    add("struct_"+name,"structural",definition,method)
for name,formula,method in (
    ("max_in_centrality","max_v k_in_simple(v)/(n-1)","degree_centrality"),
    ("max_out_centrality","max_v k_out_simple(v)/(n-1)","degree_centrality"),
    ("density","Unique nonloop directed pairs / n(n-1)","density"),
    ("reciprocity","Reciprocated arcs / unique nonloop directed pairs","reciprocity")):
    ratio("struct_"+name,"structural",formula,method,graph="loop-free simple directed graph")
for name in ("weak","strong"):
    add("conn_"+name+"_components","connectivity","Number of "+name+" components",
        "components",graph="loop-free simple directed graph")
    ratio("conn_largest_"+name+"_fraction","connectivity",
          "Largest "+name+" component size / n","components")
ratio("conn_reachable_fraction","connectivity","Reachable ordered distinct pairs / n(n-1)",
      "shortest",complexity="O(n(n+m)); bounded n <= "+str(MAX_PATH_N))
add("conn_mean_reachable_distance","connectivity","Mean shortest directed path over reachable "
    "distinct ordered pairs","shortest",dtype="float64",units="arcs",
    missing="Null for no reachable distinct pair or skipped computation.",
    complexity="O(n(n+m)); bounded n <= "+str(MAX_PATH_N))
for r in (1,2):
    add("conn_max_radius"+str(r),"connectivity","Maximum count of other nodes within radius "
        +str(r),"shortest",graph="loop-free simple undirected projection",
        missing="Null if not computed.",complexity="O(n(n+m)); bounded local graph")
FIN_FORMULAS = {
    "event_count":"Number of confirmed observed transfer events for asset a",
    "known_count":"Number of events with known amount",
    "unknown_count":"Number of events with null amount",
    "known_volume_atoms":"Sum of known observed amounts",
    "volume_atoms":"Sum of all observed amounts, if all known",
    "max_in_strength_atoms":"Maximum over vertices of sum of incoming amounts",
    "max_out_strength_atoms":"Maximum over vertices of sum of outgoing amounts",
    "min_atoms":"Minimum event amount", "max_atoms":"Maximum event amount",
    "mean_atoms":"Arithmetic mean event amount (float64 approximation)",
    "median_atoms":"Exact median event amount (decimal with scale 1)",
    "amount_entropy":"-sum_i p_i log2(p_i), p_i=event amount / total",
    "amount_hhi":"sum_i p_i^2, p_i=event amount / total",
    "recipient_entropy":"Shannon entropy of received amount by destination / total",
    "recipient_hhi":"HHI of received amount by destination / total",
    "distinct_recipients":"Number of distinct observed destination accounts",
    "distinct_senders":"Number of distinct observed source accounts",
}
for table,prefix in (("transaction","fin_native_"),("asset","asset_")):
    for name in FIN_NAMES:
        dtype=("decimal128_1" if name=="median_atoms" else "float64"
               if name.endswith(("entropy","hhi")) or name=="mean_atoms"
               else "decimal128" if name.endswith("_atoms") else "int64")
        units=("bits" if name.endswith("entropy") else "fraction" if name.endswith("hhi")
               else "atoms of one asset" if name.endswith("_atoms") else "count")
        method=("entropy" if name.endswith("entropy") else "hhi" if name.endswith("hhi")
                else "strength" if "strength" in name else "flow_ecdf"
                if name in ("min_atoms","max_atoms","mean_atoms","median_atoms") else "weighted")
        add(prefix+name,"financial",FIN_FORMULAS[name],method,dtype=dtype,units=units,
            graph="single-asset settled transfer multigraph",table=table,
            level="transaction/asset" if table=="asset" else "completed transaction/native",
            variables="a=asset; w_i=amount in atoms; p_i=normalized share",
            bounds="[0,1]" if units=="fraction" else "[0,+inf)",
            observations="settled transfers, observed asset, endpoints, amounts if available",
            missing="Null for unavailable or incomplete totals/statistics; entropy and HHI null "
                    "for zero total. Known subtotal is separate.")
add("fin_unknown_asset_events","financial","Count of settled transfers with unknown asset",
    "weighted",observations="settled transfer events")
for kind in NODE_TYPES:
    add("hetero_nodes_"+kind,"heterogeneous","Number of observed "+kind+" vertices",
        "heterogeneous")
for relation in RELATION_TYPES:
    add("hetero_edges_"+relation,"heterogeneous","Number of observed "+relation+" arcs",
        "typed_distribution")
    for direction in ("in","out"):
        add("hetero_max_"+direction+"_"+relation,"heterogeneous",
            "Maximum "+direction+" degree for "+relation+" relation","typed_degree")
add("hetero_edge_entropy","heterogeneous","Shannon entropy of relation-type counts","entropy",
    dtype="float64",units="bits",missing="Null for no relation observations.")
ratio("hetero_program_hhi","heterogeneous","HHI of observed calls per invoked program","hhi")
TIME_FORMULAS = {
    "transactions":"Number of distinct prior observed transactions touching current participants",
    "events":"Number of prior settled transfer events touching current participants",
    "counterparties":"Number of distinct observed counterparties of current participants",
    "in_degree":"Number of prior transfer events entering current participant set (endpoint count)",
    "out_degree":"Number of prior transfer events leaving current participant set (endpoint count)",
    "mean_interval_seconds":"Mean interval between prior observed transaction timestamps",
    "activity_change":"Current window transaction count minus preceding equal-width window count",
}
for w in WINDOWS:
    for name in TIME_NAMES:
        add("time_w"+str(w)+"_"+name,"temporal",TIME_FORMULAS[name],
            "intervals" if "interval" in name else "degree_change" if name=="activity_change"
            else "snapshots",graph="prior observed account incidence and transfer history",
            level="current transaction participant set",variables="s=anchor slot; w=width; "
            "s-w < prior slot <= s; prior ledger position strictly smaller",
            dtype="float64" if "interval" in name else "int64",
            units="seconds (virtual for synthetic)" if "interval" in name else "count",
            bounds="(-inf,+inf)" if name=="activity_change" else "[0,+inf)",
            missing="Null if sample excluded, unknown anchor, no participants, or interval "
                    "unavailable; counts describe observed history only.",
            complexity="O(indexed observations within bounded windows)",
            domain="real" if w in REAL_WINDOWS else "synthetic",
            observations="observed slots, transaction order, participants and transfers")
for kind in TRIADS:
    add("motif_"+kind,"motifs","Number of induced vertex triples in triad class "+kind,"triads",
        graph="loop-free simple directed graph",complexity="Bounded local triadic census; n <= "
        +str(MAX_MOTIF_N),missing="Null when skipped; zero is observed absence of class.")
for name,formula,graph in (
    ("radius","max_i |lambda_i(A)|","loop-free simple directed adjacency"),
    ("algebraic_connectivity","Second smallest eigenvalue of D-A","simple undirected projection"),
    ("laplacian_max","Largest eigenvalue of D-A","simple undirected projection"),
    ("normalized_laplacian_max","Largest eigenvalue of normalized Laplacian",
     "simple undirected projection")):
    add("spectral_"+name,"spectral",formula,"laplacian" if name!="radius" else "adjacency",
        graph=graph,dtype="float64",units="eigenvalue",complexity="O(n^3); n <= "
        +str(MAX_SPECTRAL_N),missing="Null when skipped/undefined; disconnected lambda_2=0.")


def columns(group, table="transaction"):
    return [r for r in CATALOG if r["group"]==group and r["table"]==table]

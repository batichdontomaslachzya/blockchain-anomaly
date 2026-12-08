"""Research catalogue; no real records or predictive labels are loaded."""

FIELDS = ('method_id',
 'category',
 'method',
 'definition',
 'variables',
 'graph',
 'required_data',
 'interpretation',
 'hypothesis',
 'limitations',
 'complexity',
 'implementation',
 'priority',
 'source',
 'scope',
 'phishing',
 'sandwich')

METHODS = [
    (
        'directed',
        'representation',
        'Directed graph',
        'G=(V,E), E subset of V x V; (u,v) is ordered.',
        'V=accounts; E=settled transfer arcs; u,v=accounts',
        'directed',
        (
            'settled transfer endpoints, mint, time; 764 phishing and 455 sandwich-leg '
            'subjects'
        ),
        'Direction separates debit and credit.',
        'Asymmetric fan-in/fan-out may distinguish operations.',
        (
            'No direction inferred from balance changes alone; account is not a wallet '
            'owner.'
        ),
        'O(n+m) construction',
        'nx.DiGraph',
        'core',
        (
            'https://doi.org/10.1093/oso/9780198805090.003.0006; '
            'https://networkx.org/documentation/stable/reference/classes/index.html'
        ),
        'local transaction; observed neighborhood',
        '764/1046 normalized have transfer evidence; not complete.',
        '455 observed unique legs; no confirmed pool swaps.',
    ),
    (
        'weighted',
        'representation',
        'Weighted graph',
        'G=(V,E,w), w:E->R>=0; one asset per monetary layer.',
        'w(e)=settled amount in atoms for a fixed mint; V,E as above',
        'directed weighted multigraph',
        'settled transfers, mint, integer atoms, decimals if available',
        'Edge magnitude; zero amount is not absent edge.',
        'Concentration and asymmetry of same-asset transfers may be useful.',
        'Never sum different assets; unknown not zero; no use of reported profit.',
        'O(n+m) construction',
        'nx.MultiDiGraph',
        'core',
        (
            'https://doi.org/10.1093/oso/9780198805090.003.0006; '
            'https://networkx.org/documentation/stable/reference/classes/index.html'
        ),
        'local transaction; additional normalization',
        'Only settled amounts; 764 subjects have qualifying edge.',
        'Transfer amounts are not realized swaps; no verified all-leg swap totals.',
    ),
    (
        'multigraph',
        'representation',
        'Directed multigraph',
        'G=(V,E,s,t), s,t:E->V; distinct e may share endpoints.',
        (
            'e=instruction/event key; s,t=source/destination; key includes tx and '
            'instruction'
        ),
        'directed multigraph',
        'transfer events, instruction keys, asset and order',
        'Retains multiplicity and parallel events.',
        'Repeated operations may characterize local behavior.',
        (
            'Deduplicate observations, not distinct instructions; simple projections lose '
            'multiplicity.'
        ),
        'O(n+m) construction',
        'nx.MultiDiGraph',
        'core',
        (
            'https://doi.org/10.1093/oso/9780198805090.003.0006; '
            'https://networkx.org/documentation/stable/reference/classes/index.html'
        ),
        'local transaction; observed neighborhood',
        'Local transfer/instruction graphs for observed subjects.',
        'Keep each observed operation; multiple legs per role are possible.',
    ),
    (
        'bipartite',
        'representation',
        'Account-transaction bipartite graph',
        'G=(U disjoint union W,E), E subset of U x W (undirected incidence).',
        'U=accounts; W=transactions; edge=observed participation',
        'undirected bipartite',
        'account keys, tx signatures, signer/writable metadata if observed',
        'Participation without asserting funds flow.',
        'Unusual participant counts or repeated co-participation may help.',
        (
            'Transaction hubs induce artificial cliques in account projection; no owner '
            'inference.'
        ),
        'O(n+m) construction',
        'nx.Graph; nx.bipartite',
        'core',
        (
            'https://doi.org/10.1093/oso/9780198805090.003.0006; '
            'https://networkx.org/documentation/stable/reference/algorithms/bipartite.html'
        ),
        'local transaction; observed neighborhood',
        '1046 normalized; controls 5000; history incomplete.',
        '455 unique legs and 2262 DEX controls; controls are not episodes.',
    ),
    (
        'heterogeneous',
        'representation',
        'Typed heterogeneous graph',
        'G=(V,E,s,t,phi,psi); phi:V->A; psi:E->R.',
        'A=node types account, tx, instruction, program; R=observed relation types',
        'directed typed multigraph',
        'participation, program call, settled transfer and authority evidence; time',
        'Preserves semantics of relations and typed nodes.',
        'Different operation mixes may be discriminative.',
        (
            'Use namespace-qualified node IDs; actor/pool edges only with evidence; no '
            'attack roles.'
        ),
        'O(n+m) construction',
        'nx.MultiDiGraph with type attributes',
        'core',
        (
            'https://doi.org/10.1093/comnet/cnu016; '
            'https://networkx.org/documentation/stable/reference/classes/index.html'
        ),
        'local transaction; observed neighborhood; additional normalization',
        '1046 structural; 271 authority-ready; 394 to normalize.',
        '455 legs structural; only 3 authority-ready; no settled pool edge.',
    ),
    (
        'temporal',
        'representation',
        'Temporal event graph',
        'E subset of V x V x T x K; G(t)=(V_t,E_t) at cutoff t.',
        'T=observed ledger order (slot,index,instruction); K=event key; block_time UTC',
        'temporal directed multigraph',
        'observed slots, indices, block_time, ordered instructions',
        'Preserves event order and time.',
        'Ordered operation patterns may differ.',
        'Ties in block_time; slot gaps not inactivity; no post-cutoff events.',
        'O(m log m) sort; O(n+m) construction',
        'sorted; nx.MultiDiGraph',
        'core',
        'https://arxiv.org/abs/1108.1780; https://doi.org/10.1093/comnet/cnu016',
        'operation sequence; observed neighborhood; historical data',
        'Within observed tx; account history severely incomplete.',
        '72 complete structurally observed episodes; retrospective only at completion.',
    ),
    (
        'adjacency',
        'structure',
        'Adjacency matrix',
        'A_uv=sum_{e:s(e)=u,t(e)=v} 1 (or w(e) for one asset).',
        'u,v vertices; s,t endpoints; A count or weight; n=|V|; m=|E|',
        'directed multigraph',
        'edge endpoints, keys, weight if used',
        'Rows outgoing, columns incoming; multiplicity encoded.',
        'Useful reproducible basis for degree and projections.',
        (
            'Weight zero indistinguishable from absent in dense matrix; retain count '
            'matrix.'
        ),
        'O(n+m) COO assembly; CSR conversion worst O(m log m)',
        'nx.adjacency_matrix',
        'core',
        (
            'https://doi.org/10.1093/oso/9780198805090.003.0006; '
            'https://networkx.org/documentation/stable/reference/linalg.html'
        ),
        'local transaction; observed neighborhood',
        '1046 participation/call; 764 transfer subjects.',
        '455 observed legs; no label-derived edges.',
    ),
    (
        'incidence',
        'structure',
        'Oriented incidence matrix',
        'B_ve=-1 if v=s(e), +1 if v=t(e), 0 otherwise; loop column zero.',
        'v vertex; e unique event; B has n rows and m columns',
        'directed multigraph',
        'distinct edge keys and endpoints',
        'Each nonloop column sums to zero; preserves parallel edges.',
        'Retains per-event topology and supports consistency checks.',
        'Not a financial balance proof; self-loops cancel; keep event table.',
        'O(n+m) sparse assembly',
        'nx.incidence_matrix(oriented=True)',
        'core',
        (
            'https://doi.org/10.1093/oso/9780198805090.003.0006; https://networkx.org/docum'
            'entation/stable/reference/generated/networkx.linalg.graphmatrix.incidence_matr'
            'ix.html'
        ),
        'local transaction',
        'Available for observed relations; missing edges remain missing.',
        'Available for 455 observed legs.',
    ),
    (
        'degree',
        'structure',
        'In/out-degree',
        'k_in(v)=sum_u A_uv; k_out(v)=sum_u A_vu, A=count matrix.',
        'v vertex; u all vertices; parallel arcs count separately',
        'directed multigraph',
        'observed edge endpoints',
        'Number of incoming/outgoing events; isolate has zero.',
        'Fan-in/fan-out asymmetry is a candidate local feature.',
        'Separate relation types; no network-wide interpretation from sampled graph.',
        'O(n+m) all vertices',
        'G.in_degree; G.out_degree',
        'core',
        (
            'https://doi.org/10.1093/oso/9780198805090.003.0006; '
            'https://networkx.org/documentation/stable/reference/classes/index.html'
        ),
        'local transaction; observed neighborhood',
        'Observed account/program/transfer edges only.',
        'Observe transaction legs; episode-level aggregate only at cutoff.',
    ),
    (
        'strength',
        'structure',
        'Weighted in/out-degree',
        's_in(v)=sum_u A^w_uv; s_out(v)=sum_u A^w_vu.',
        'A^w=sum of weights for one mint; v vertex; u other vertices',
        'directed weighted multigraph',
        'settled amount, mint, endpoints',
        'Total same-asset incoming/outgoing amount.',
        'Large concentration may characterize unusual transfers.',
        'Do not equate with change of wallet balance or net profit; zeros valid.',
        'O(n+m) all vertices',
        "G.in_degree(weight='amount'); G.out_degree(weight='amount')",
        'core',
        (
            'https://doi.org/10.1093/oso/9780198805090.003.0006; '
            'https://networkx.org/documentation/stable/reference/classes/index.html'
        ),
        'local transaction; additional normalization',
        'Only 764 normalized transfer-ready subjects.',
        'Same-asset transfers only; swap amounts unavailable.',
    ),
    (
        'density',
        'structure',
        'Directed graph density',
        'd=m/[n(n-1)] for n>=2, on loop-free simple directed graph.',
        'm=unique ordered pairs; n=vertices',
        'simple directed projection',
        'distinct endpoint pairs; fixed node-set policy',
        'Fraction of possible ordered arcs observed.',
        'May distinguish star and dense local structures.',
        (
            'Undefined for n<2 in analysis (library returns 0); no multigraph density '
            'comparison.'
        ),
        'O(n+m) projection; O(n) library edge count',
        'nx.density',
        'core',
        (
            'https://doi.org/10.1093/oso/9780198805090.003.0006; https://networkx.org/docum'
            'entation/stable/reference/generated/networkx.classes.function.density.html'
        ),
        'local transaction; observed neighborhood',
        'Use same relation and vertex policy for cases/controls.',
        'Use per-leg or comparable window; not one episode versus one tx.',
    ),
    (
        'reciprocity',
        'structure',
        'Reciprocity',
        'r=|{(u,v) in E:(v,u) in E}|/|E|.',
        'E=unique nonloop directed arcs; r undefined if E empty',
        'simple directed projection',
        'observed transfer pairs',
        'Fraction of directed arcs with a reverse arc.',
        'Repeated two-way interactions may be informative.',
        (
            'Reverse arc need not be same asset/owner; restrict asset and time; empty graph'
            ' NA.'
        ),
        'O(n+m) projection and hash lookup',
        'nx.reciprocity',
        'core',
        (
            'https://academic.oup.com/book/27884/chapter-abstract/203815468; https://networ'
            'kx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms'
            '.reciprocity.reciprocity.html'
        ),
        'local transaction; observed neighborhood',
        'Transfer projection if edges present.',
        'Only observed transfer arcs, not inferred bot round trip.',
    ),
    (
        'components',
        'connectivity',
        'Weak/strong components',
        (
            'WCC: u~v iff path in undirected projection; SCC iff u reaches v and v reaches '
            'u.'
        ),
        'u,v vertices; path follows arcs for SCC',
        'directed graph',
        'observed endpoints; known isolate nodes',
        'Component sizes/counts; SCC distinguishes mutual reachability.',
        'Fragmentation or cycles may describe local patterns.',
        'Incomplete graph can split components; mixed edge types alter meaning.',
        'O(n+m) BFS (WCC), DFS Tarjan/Nuutila (SCC)',
        'nx.weakly_connected_components; nx.strongly_connected_components',
        'core',
        (
            'https://doi.org/10.1093/oso/9780198805090.003.0006; '
            'https://networkx.org/documentation/stable/reference/algorithms/component.html'
        ),
        'local transaction; observed neighborhood',
        'Use separate relation layers; local interpretation.',
        'Observed legs only; no global connectivity inference.',
    ),
    (
        'shortest',
        'connectivity',
        'Unweighted shortest paths',
        'd(u,v)=min number of arcs on directed u->v path; infinity if unreachable.',
        'u source, v target; d(u,u)=0',
        'directed graph',
        'observed arcs',
        'Minimum observed hop distance.',
        'Reachability and short routes may reveal local topology.',
        'Amount is not distance; unreachable is distinct from zero; no future events.',
        'O(n+m) per source BFS',
        'nx.single_source_shortest_path_length',
        'core',
        (
            'https://doi.org/10.1093/oso/9780198805090.003.0006; https://networkx.org/docum'
            'entation/stable/reference/algorithms/shortest_paths.html'
        ),
        'local transaction; observed neighborhood',
        'Only observed paths, no claim of complete money tracing.',
        'Structural paths; not economically verified swap paths.',
    ),
    (
        'clustering',
        'connectivity',
        'Local clustering',
        'C_v=2 T_v/[k_v(k_v-1)] for k_v>=2; otherwise 0.',
        'T_v=triangles containing v; k_v=degree in simple undirected projection',
        'simple undirected projection',
        'unique endpoint pairs of one relation',
        'Fraction of neighbor pairs connected.',
        'Triangular connectivity may distinguish local structures.',
        (
            'Explicitly drop direction, loops and multiplicity; bipartite graphs have no '
            'triangles.'
        ),
        'O(sum_v k_v^2) bound via neighbor intersections',
        'nx.clustering',
        'exploratory',
        (
            'https://academic.oup.com/book/27884/chapter-abstract/203815468; https://networ'
            'kx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms'
            '.cluster.clustering.html'
        ),
        'local transaction; observed neighborhood',
        'Sparse neighborhoods may yield mostly zero values.',
        '72 episodes too few for general claims; use comparable local graphs.',
    ),
    (
        'triads',
        'connectivity',
        'Directed triad census',
        (
            'C_j=sum_{S subset V, |S|=3} 1[G[S] is isomorphic to type j], j in 16 triad '
            'classes.'
        ),
        'S=three distinct vertices; j=directed triad isomorphism class',
        'simple directed loop-free projection',
        'unique directed arcs, fixed relation and vertex universe',
        'Counts induced three-node configurations.',
        'Chain, fan and cycle frequencies may characterize local operations.',
        (
            'Counts are not statistically significant motifs without null model; isolate '
            'policy matters.'
        ),
        'O(n+m+sum_v d_v^2) upper bound for sparse census; d_v=union neighbor count',
        'nx.triadic_census',
        'exploratory',
        (
            'https://pubmed.ncbi.nlm.nih.gov/12399590/; https://networkx.org/documentation/'
            'stable/reference/algorithms/generated/networkx.algorithms.triads.triadic_censu'
            's.html'
        ),
        'local transaction; observed neighborhood; future experimental environment',
        'Use small same-layer graphs and size normalization.',
        'No known attack roles; retrospective observed graph only.',
    ),
    (
        'degree_centrality',
        'centrality',
        'Directional degree centrality',
        'c_in(v)=k_in(v)/(n-1); c_out(v)=k_out(v)/(n-1), n>=2.',
        'n vertices; k_in/out distinct neighbors',
        'simple directed loop-free projection',
        'unique pairs, fixed node universe',
        'Normalized reach in one hop.',
        'Relative participant prominence may be useful.',
        'Undefined for n<2 by analysis; redundant with degree for fixed n.',
        'O(n+m) including projection',
        'nx.in_degree_centrality; nx.out_degree_centrality',
        'core',
        (
            'https://academic.oup.com/book/27884/chapter-abstract/203815468; '
            'https://networkx.org/documentation/stable/reference/algorithms/centrality.html'
        ),
        'local transaction; observed neighborhood',
        'Compare same graph semantics.',
        'Do not identify a bot from degree alone.',
    ),
    (
        'laplacian',
        'spectral',
        'Laplacian and algebraic connectivity',
        'L=D-A, D_ii=sum_j A_ij; lambda_2=second smallest eigenvalue of L.',
        'A binary symmetric adjacency; n>=2; eigenvalues ordered ascending',
        'simple undirected unweighted projection',
        'unique endpoint pairs; include observed isolates',
        'lambda_2=0 when disconnected; positive when connected.',
        'May summarize fragmentation beyond degree.',
        (
            'Exploratory; no direction or multiedges; size dependence; disconnected often '
            'trivial.'
        ),
        'O(n^3) dense symmetric eigensolve; O(n^2) memory',
        'nx.laplacian_matrix; numpy.linalg.eigvalsh',
        'exploratory',
        (
            'https://doi.org/10.1093/oso/9780198805090.003.0006; https://networkx.org/docum'
            'entation/stable/reference/generated/networkx.linalg.laplacianmatrix.laplacian_'
            'matrix.html'
        ),
        'local transaction; observed neighborhood; future experimental environment',
        'Only small comparable observed projections.',
        'Same limitations; not useful for raw publisher graph as predictive input.',
    ),
    (
        'entropy',
        'financial',
        'Shannon entropy',
        'H=-sum_i p_i log2(p_i), 0 log2(0)=0, p_i=x_i/sum_j x_j.',
        'x_i>=0 count or same-asset flow by recipient/type; positive total',
        'any graph; categorical distribution',
        'edge counts or settled same-mint amounts',
        'Diversity in bits; zero if one category carries all mass.',
        'Low diversity or unusual operation mix may be informative.',
        'Zero total undefined; fixed grouping; entropy not anomaly score.',
        'O(k) once grouped; k categories',
        'scipy.stats.entropy(base=2)',
        'core',
        (
            'https://onlinelibrary.wiley.com/doi/10.1002/j.1538-7305.1948.tb01338.x; '
            'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html'
        ),
        'local transaction; observed neighborhood',
        'Available for types and same-mint transfer amounts.',
        'Count-based now; no actual swap-flow entropy.',
    ),
    (
        'hhi',
        'financial',
        'Herfindahl-Hirschman concentration',
        'HHI=sum_i p_i^2, p_i=x_i/sum_j x_j.',
        'x_i>=0 category masses; total>0; k categories; fractional scale [1/k,1]',
        'any graph; categorical distribution',
        'counts or settled same-mint amounts',
        'Large HHI means concentrated distribution.',
        'Concentration of outgoing flows may characterize activity.',
        'Not a classifier; undefined for zero total; not DOJ market thresholds.',
        'O(k) grouped',
        'numpy.dot(p,p)',
        'core',
        'https://www.justice.gov/atr/herfindahl-hirschman-index',
        'local transaction; observed neighborhood',
        'Applicable on same-mint transfer-ready observations.',
        'No inference of realized swap profit.',
    ),
    (
        'flow_ecdf',
        'financial',
        'Empirical distribution of flows',
        'F(x)=q^-1 sum_{i=1}^q 1[a_i<=x].',
        'a_i=observed settled amounts in one mint; q>0 event count; x threshold',
        'weighted directed multigraph',
        'settled transfer amount and mint, fixed direction/group',
        'Empirical fraction at/below amount threshold.',
        'Amount distribution may differ between comparable samples.',
        (
            'No mixing assets; duplicates are events only; zero amounts kept; no '
            'imputation.'
        ),
        'O(q log q) sort',
        'scipy.stats.ecdf',
        'core',
        'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ecdf.html',
        'local transaction; observed neighborhood; additional normalization',
        'Only transfer-ready data; compare mint and sampling conditions.',
        'Transfer-only; actual swap distribution requires decoding.',
    ),
    (
        'typed_degree',
        'heterogeneous',
        'Typed degree',
        'k_out,r(v)=|{e:s(e)=v,psi(e)=r}|; analogous incoming.',
        'r relation type; psi edge type; v vertex; e event',
        'typed directed multigraph',
        'typed relations from normalized observations',
        'Counts per semantic relation.',
        'Operation profiles may distinguish abnormal behavior.',
        'Do not encode publisher labels, attack roles or selection source.',
        'O(n+m) scan across relations',
        'G.out_edges(data=True); collections.Counter',
        'core',
        (
            'https://doi.org/10.1093/comnet/cnu016; '
            'https://networkx.org/documentation/stable/reference/classes/index.html'
        ),
        'local transaction; observed neighborhood; additional normalization',
        '1046 structural; 394 pending; 271 authority-ready.',
        '455 structural legs; 3 authority-ready; no settled DEX pool relation.',
    ),
    (
        'typed_distribution',
        'heterogeneous',
        'Typed edge proportions',
        'p_r=m_r/sum_s m_s, m_r=|{e:psi(e)=r}|.',
        'r,s relation types; m_r counts; total>0',
        'typed directed multigraph',
        'typed events; consistent decoding scope',
        'Relative frequency of semantic relation types.',
        'Operation mix may differ even at equal transaction size.',
        'Empty graph undefined; missing decoder can mimic absence; no label types.',
        'O(m+k) count and normalize',
        'collections.Counter; numpy.asarray',
        'core',
        'https://doi.org/10.1093/comnet/cnu016',
        'local transaction; observed neighborhood; additional normalization',
        'Compare decoding opportunity and program strata.',
        'Do not combine transaction control with episode class.',
    ),
    (
        'snapshots',
        'temporal',
        'Causal temporal snapshots/sliding windows',
        'E_t^h={e:t-h<tau(e)<=t}; G_t^h=(V_t,E_t^h), h>0.',
        'tau event order/time; t decision cutoff; h window; V_t observed by t',
        'temporal multigraph',
        'observed timestamps and ledger order',
        'Events in a fixed trailing window.',
        'Activity regimes may change in local environment.',
        (
            'If cutoff in slot, filter by ledger order too; exclude future; sparse history '
            'censored.'
        ),
        'O(m log m) sort; O(m) two-pointer scan for membership updates',
        'sorted; bisect; nx.subgraph views',
        'core',
        'https://arxiv.org/abs/1108.1780',
        'operation sequence; historical data; future experimental environment',
        'Within tx ordered events now; broad windows require more history.',
        '72 completed sequences; no using later leg at earlier prediction.',
    ),
    (
        'degree_change',
        'temporal',
        'Degree change',
        'Delta k(v)=k_t^h(v)-k_(t-h)^h(v).',
        'k directional degree; v node; two adjacent trailing windows; h>0',
        'temporal directed graph',
        'two comparable windows with observed coverage',
        'Signed change in activity.',
        'Abrupt bursts may characterize abnormal activity.',
        'Absent history is unknown not zero; only compare equally observed windows.',
        'O(m+n) for two snapshots after sort',
        'G.in_degree; G.out_degree; subtraction',
        'deferred',
        (
            'https://arxiv.org/abs/1108.1780; '
            'https://academic.oup.com/book/27884/chapter-abstract/203815468'
        ),
        'historical data; future experimental environment',
        'History coverage insufficient for reliable wallet changes.',
        'Need surrounding slot/transaction history beyond labeled legs.',
    ),
    (
        'neighborhood_change',
        'temporal',
        'Jaccard neighborhood distance',
        'J_d=1-|N_a intersect N_b|/|N_a union N_b|, both empty -> 0.',
        'N_a,N_b=sets of observed same-direction neighbors in two windows',
        'temporal directed simple graph',
        'two comparable complete-enough windows and relation type',
        '0 same neighbor set; 1 disjoint nonempty union.',
        'Change in counterparties may characterize activity.',
        (
            'Missing observations invalidate comparison; both empty convention only with '
            'coverage.'
        ),
        'O(|N_a|+|N_b|) expected set operations',
        'scipy.spatial.distance.jaccard; set operations',
        'deferred',
        (
            'https://academic.oup.com/book/27884/chapter-abstract/203815468; https://docs.s'
            'cipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jaccard.html'
        ),
        'historical data; future experimental environment',
        'Insufficient history for real wallet claims.',
        'Requires prior context independent of publisher roles.',
    ),
    (
        'intervals',
        'temporal',
        'Inter-event intervals',
        'Delta_i=t_i-t_(i-1), ordered t_i>=t_(i-1).',
        't_i UTC event time for chosen stream; i index; n>=2',
        'temporal event sequence',
        'block_time and order; instruction order only ordinal',
        'Time between observed events (seconds).',
        'Burstiness and repeated interactions may be useful.',
        (
            'Equal timestamps allowed; within-block time resolution limited; gaps can be '
            'missing data.'
        ),
        'O(m log m) sort, O(m) diff',
        'numpy.diff',
        'conditional',
        'https://arxiv.org/abs/1108.1780',
        'operation sequence; historical data',
        'Local transaction has one block time; historical intervals censored.',
        'Observed 72 episode sequences; use observed intervals only.',
    ),
]

DEFERRED = [
    (
        'assortativity',
        'observed neighborhood; historical data',
        'deferred',
        'Degree mixing unstable on tiny/sampled graphs; undefined for constant degrees.',
    ),
    (
        'k_core',
        'observed neighborhood; historical data',
        'deferred',
        'Core membership depends on neighborhood completeness and projection.',
    ),
    (
        'pagerank',
        'historical data; future experimental environment',
        'deferred',
        'Rank depends on graph boundary and transitions; do not infer global rank.',
    ),
    (
        'betweenness',
        'historical data; future experimental environment',
        'deferred',
        'Path centrality unreliable with missing edges; expensive across large graphs.',
    ),
    (
        'closeness',
        'historical data; future experimental environment',
        'deferred',
        (
            'Reachability and disconnected normalization dominated by observation '
            'selection.'
        ),
    ),
    (
        'hits',
        'historical data; future experimental environment',
        'deferred',
        'Hub/authority eigenvectors confounded by program hubs and sample boundary.',
    ),
    (
        'adjacency_spectrum',
        'future experimental environment',
        'deferred',
        'Graph sizes and types differ; directed spectrum complex; no stable baseline.',
    ),
    (
        'normalized_laplacian',
        'future experimental environment',
        'deferred',
        (
            'Explicit isolate convention and matched projections needed; redundant '
            'initially.'
        ),
    ),
    (
        'spectral_radius',
        'future experimental environment',
        'deferred',
        'Sensitive to graph size, weights and projection; no comparable baseline.',
    ),
    (
        'louvain',
        'historical data; future experimental environment',
        'deferred',
        'Community structure and modularity require stable graph boundaries.',
    ),
    (
        'leiden',
        'historical data; future experimental environment',
        'deferred',
        'Community structure not defensible on sampled small local graphs.',
    ),
    (
        'node2vec',
        'future experimental environment',
        'deferred',
        'Embedding training excluded; requires graph and inductive leakage protocol.',
    ),
    (
        'deepwalk',
        'future experimental environment',
        'deferred',
        (
            'Embedding training excluded; random walks on incomplete graph misrepresent '
            'context.'
        ),
    ),
    (
        'publisher_relations',
        'publisher-only descriptive',
        'separate',
        (
            '439786 valid publisher-order episodes; bot/pool/mint/role labels excluded from'
            ' predictive graphs.'
        ),
    ),
    (
        'confirmed_swap_flows',
        'additional normalization; future experimental environment',
        'blocked',
        (
            '0 episodes have verified realized amounts for all legs; no economic sandwich '
            'graph yet.'
        ),
    ),
    (
        'motif_significance',
        'future experimental environment',
        'deferred',
        (
            'Need predefined null model preserving type/degree/time constraints, not just '
            'triad counts.'
        ),
    ),
]


def catalog():
    """Return one row per selected method or representation."""
    return [dict(zip(FIELDS, row, strict=True)) for row in METHODS]


def feasibility():
    """Include selected methods and explicit decisions about excluded candidates."""
    rows = [
        {key: row[key] for key in ("method_id", "scope", "priority", "phishing",
                                  "sandwich", "limitations")}
        for row in catalog()
    ]
    rows.extend(
        dict(method_id=name, scope=scope, priority=priority,
             phishing="Not selected for the primary experiment.",
             sandwich="Not selected for the primary experiment.", limitations=reason)
        for name, scope, priority, reason in DEFERRED
    )
    return rows

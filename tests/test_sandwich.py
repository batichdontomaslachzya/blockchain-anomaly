import pandas as pd
from blockchain_anomaly.sandwich.windows import windows, features, match_windows


def events():
    return pd.DataFrame(dict(tx_id=['a','b','c','d'], slot=[1,1,1,40],
        tx_index=[0,1,2,0], program_id=['p']*4, pool=['q']*4,
        execution_status=['success']*4))


def test_windows_observation_only():
    a=events()
    result=windows(a)
    assert [w.tx_ids for w in result] == [('a','b','c')]
    assert windows(a.assign(label=[1,0,1,0])) == result
    assert windows(a.sample(frac=1,random_state=42)) == result


def test_features_and_match():
    w=windows(events())[0]
    signers={'a':{'x'},'b':{'y'},'c':{'x'}}
    accounts={'a':{'x','q'},'b':{'y','q'},'c':{'x','q'}}
    f=features(w,signers,accounts)
    assert f['rule_outer_signer'] == 1
    assert f['graph_accounts'] == 3
    assert f['graph_edges'] == 6
    assert match_windows([w],{'e':frozenset(['a','b','c'])})['e'] == [0]
    assert match_windows([w],{'e':frozenset(['a','d'])})['e'] == []


def test_direction_rule_distinct_middle_same_event():
    from blockchain_anomaly.sandwich.windows import direction_rule
    a=events().assign(slot=[1]*4,tx_index=[0,1,2,3])
    w=windows(a)[1]
    signers={'a':{'x'},'b':{'x'},'c':{'y'},'d':{'x'}}
    accounts={k:v|{'q'} for k,v in signers.items()}
    f=features(w,signers,accounts)
    pairs={('p','q','a'):('x','y'),('p','q','b'):('x','y'),
           ('p','q','c'):('y','x'),('p','q','d'):('y','x')}
    assert f['rule_outer_signer']==1
    assert direction_rule(w,f,pairs,signers)==0
    pairs['p','q','c']=('x','y')
    assert direction_rule(w,f,pairs,signers)==1
    del pairs['p','q','c']
    assert pd.isna(direction_rule(w,f,pairs,signers))


def test_control_matching_no_known_legs_or_reused_transactions():
    from blockchain_anomaly.sandwich.experiment import match_controls
    from blockchain_anomaly.sandwich.windows import Window
    def w(ids,program='p'):
        return Window(program,'q',tuple(ids),(1,1,1),(0,1,2),(True,True,True))
    candidates=[w('abc'),w('def'),w('ghi'),w('hij'),w('klm','other')]
    assert match_controls(candidates,{'e1':0,'e2':1},set('abcdef'))=={'e1':2}

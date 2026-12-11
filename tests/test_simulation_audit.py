import pandas as pd

from blockchain_anomaly.simulation_audit.experiment import (
    collision_rows, observed_profile, signer_history, TABLES,
)


def test_collision_count_and_empirical_lower_bound():
    f = pd.DataFrame({"family":["ISA"]*5, "label":["anomaly","control","control","anomaly","control"],
                      "p":["a","a","a","b",None]})
    row = collision_rows(f,["p"],["family"])[0]
    assert row["objects"] == 5 and row["measured"] == 4
    assert row["mixed_profiles"] == 1 and row["cross_label_pairs"] == 2
    assert row["unavoidable_errors_in_sample"] == 1


def test_observed_projection_remaps_ids_but_preserves_amounts():
    def data(tx, account, amount):
        d = {name:{} for name in TABLES}
        d["transaction_accounts"][tx] = [{"account_id":account,"account_index":0,"signer":True}]
        d["transfers"][tx] = [{"source_account":account,"amount_atoms":amount}]
        return d
    a,b,c = data("x","a",5),data("y","b",5),data("z","c",6)
    assert observed_profile(["x"],a,True)==observed_profile(["y"],b,True)
    assert observed_profile(["x"],a)==observed_profile(["z"],c)
    assert observed_profile(["x"],a,True)!=observed_profile(["z"],c,True)


def test_signer_history_is_causal_and_bounded():
    t = pd.DataFrame({"tx_id":["a","b","c","d"],"slot":[0,0,1,33],"tx_index":[0,1,0,0]})
    a = pd.DataFrame({"tx_id":["a","b","c","d"],"account_id":["x"]*4,"signer":[True]*4})
    assert signer_history(t,a)=={"a":0,"b":1,"c":2,"d":0}

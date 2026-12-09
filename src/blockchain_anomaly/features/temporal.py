"""Bounded causal histories, indexed by observed participating account."""
from collections import defaultdict, deque

TIME_NAMES = ("transactions","events","counterparties","in_degree","out_degree",
              "mean_interval_seconds","activity_change")


class History:
    def __init__(self, windows):
        self.windows = tuple(windows)
        self.accounts = defaultdict(deque)
        self.queue = deque()

    def expire(self, slot):
        if slot is None:
            return
        limit = slot-2*max(self.windows)
        while self.queue and self.queue[0][0] <= limit:
            _, accounts = self.queue.popleft()
            for account in accounts:
                self.accounts[account].popleft()
                if not self.accounts[account]:
                    del self.accounts[account]

    def add(self, slot, index, tx_id, timestamp, accounts, transfers):
        if slot is None:
            return
        accounts = set(accounts)
        # Index only observed participants; retain transfer endpoint evidence.
        accounts.update(u for u,v in transfers)
        accounts.update(v for u,v in transfers)
        item = (slot,index,tx_id,timestamp,tuple(transfers))
        for account in accounts:
            self.accounts[account].append(item)
        self.queue.append((slot,accounts))

    def features(self, slot, index, accounts):
        result = {"time_w"+str(w)+"_"+n:None for w in self.windows for n in TIME_NAMES}
        accounts = set(accounts)
        if slot is None or not accounts:
            return result
        observed = {}
        # Slot+transaction index strictly precede anchor. Unknown same-slot positions
        # are excluded; earlier slots are ordered without inventing their positions.
        for account in accounts:
            for item in self.accounts.get(account, ()):
                s,i,tx,_,_ = item
                if s<=slot-2*max(self.windows) or s>slot:
                    continue
                if s==slot and (i is None or index is None or i>=index):
                    continue
                observed[tx] = item
        for w in self.windows:
            current = [v for v in observed.values() if v[0]>slot-w]
            previous = sum(slot-2*w<v[0]<=slot-w for v in observed.values())
            inc = out = events = 0
            peers = set()
            for _,_,_,_,transfers in current:
                for u,v in transfers:
                    if u in accounts or v in accounts:
                        events += 1
                    if u in accounts:
                        out += 1
                        peers.add(v)
                    if v in accounts:
                        inc += 1
                        peers.add(u)
            times = [v[3] for v in current]
            interval = None
            if len(times)>1 and all(t is not None for t in times):
                times.sort()
                interval=(times[-1]-times[0]).total_seconds()/(len(times)-1)
            values=(len(current),events,len(peers),inc,out,interval,len(current)-previous)
            result.update({"time_w"+str(w)+"_"+n:v for n,v in zip(TIME_NAMES,values)})
        return result

"""
aft/agentic.py -- fog orchestration simulator and schedulers.

Each round every client's local update is executed on one of J fog nodes (hospital
edge servers). A node shares its compute among the clients assigned to it and its
link among their model transfers:

    T_kj = n_j * W / c_j(t)  +  2 * S * n_j / b_j(t)          (latency, Eq. 3 revised)
    E_kj = kappa_j * W  +  P_tx * (2 * S * n_j / b_j(t))       (energy,  Eq. 4 revised)

W = local work per round (local_steps x batch x 3 x model FLOPs), S = model size.
c_j(t), b_j(t) fluctuate (log-normal, 20%). A client whose update is not back by the
round deadline D is a straggler and is NOT aggregated in that round -- so scheduling
changes which updates reach FuzzyFedAgg and therefore the accuracy.

Scenarios
  normal   : fluctuations only
  drift    : hospital servers also run other workloads: each node's available share of
             its nominal capacity follows a slow random walk in [0.3, 1.0] (unknown to
             the schedulers), so the spec sheet is no longer accurate
  failures : the fastest node crashes for rounds [50, 80); each other node has a 5%
             chance per round of a 5-round overload (capacity x 0.3)

Schedulers
  random      : uniform random node per client
  round_robin : node (k + t) mod J
  greedy      : static, uses the nominal (spec-sheet) capacities; no health monitoring
  agent       : the AgentFuzzyTwin orchestrator. Starts with NO knowledge of the nodes;
                learns capacity/bandwidth online from observed completion times
                (exponential averaging + UCB-style optimism for exploration), assigns
                clients one by one to the node with the smallest predicted finish time
                (load-aware) with deadline-aware admission control: a client is
                scheduled only if its predicted finish time is <= 0.9 D, otherwise it
                is deferred to a later round (clients that participated least go
                first, so deferral rotates fairly); and it self-heals: a node that misses its heartbeat
                (timeout 0.3 D) is marked down, its clients are re-dispatched in the same
                round to the best healthy node, and the down node is probed every 5
                rounds until it answers again.
"""
from __future__ import annotations

import numpy as np

NOMINAL_C = np.array([60.0, 120.0, 240.0, 480.0])      # GFLOP/s
NOMINAL_B = np.array([20.0, 40.0, 80.0, 160.0])        # Mbit/s
KAPPA = np.array([1.2, 0.9, 0.7, 0.5])                 # J per GFLOP
P_TX = 2.0                                             # W while transmitting


class FogSim:
    def __init__(self, K, rounds, scheduler, scenario="normal", seed=0,
                 model_mflops=8.83, local_steps=50, batch=64, model_mb=1.03, margin=0.85):
        self.K, self.T, self.sched, self.scen, self.margin = K, rounds, scheduler, scenario, margin
        self.rng = np.random.default_rng(10_000 + seed)
        self.J = len(NOMINAL_C)
        self.W = local_steps * batch * 3 * model_mflops / 1000.0          # GFLOP per client-round
        self.Smb = model_mb * 8                                            # Mbit
        # deadline: 1.25 x the balanced optimum with nominal capacities
        share = NOMINAL_C / NOMINAL_C.sum()
        n_opt = share * K
        t_opt = (n_opt * self.W / NOMINAL_C + 2 * self.Smb * n_opt / NOMINAL_B).max()
        self.D = 1.25 * t_opt
        self._make_environment()

    def _make_environment(self):
        T, J = self.T, self.J
        self.up = np.ones((T, J), bool)
        self.cap = NOMINAL_C[None] * np.exp(self.rng.normal(0, 0.2, (T, J)))
        self.bw = NOMINAL_B[None] * np.exp(self.rng.normal(0, 0.2, (T, J)))
        if self.scen == "drift":
            share = np.empty((T, J)); share[0] = self.rng.uniform(0.5, 1.0, J)
            for t in range(1, T):
                share[t] = np.clip(share[t - 1] + self.rng.normal(0, 0.06, J), 0.3, 1.0)
            self.cap = self.cap * share
        if self.scen == "failures":
            fast = int(np.argmax(NOMINAL_C))
            self.up[50:80, fast] = False
            for j in range(J):
                if j == fast:
                    continue
                t = 0
                while t < T:
                    if self.rng.random() < 0.05:
                        self.cap[t:t + 5, j] *= 0.3; t += 5
                    else:
                        t += 1

    def _finish_times(self, assign, t):
        n = np.bincount(assign[assign >= 0], minlength=self.J)
        comp = n * self.W / self.cap[t]
        comm = 2 * self.Smb * n / self.bw[t]
        return comp + comm, comp, comm, n

    def run(self):
        T, K, J, D = self.T, self.K, self.J, self.D
        mask = np.zeros((T, K), bool)
        lat, energy, n_down_assigned = np.zeros(T), np.zeros(T), np.zeros(T)
        c_hat = np.full(J, NOMINAL_C.mean()); b_hat = np.full(J, NOMINAL_B.mean())
        cnt = np.zeros(J); healthy = np.ones(J, bool); last_probe = np.zeros(J)
        part_count = np.zeros(K)
        for t in range(T):
            if self.sched == "random":
                assign = self.rng.integers(0, J, K)
            elif self.sched == "round_robin":
                assign = (np.arange(K) + t) % J
            elif self.sched == "greedy":
                assign = self._greedy(NOMINAL_C, NOMINAL_B, np.ones(J, bool))
            elif self.sched == "agent":
                for j in np.where(~healthy)[0]:                      # periodic probe of down nodes
                    if t - last_probe[j] >= 5:
                        last_probe[j] = t
                        if self.up[t, j]:
                            healthy[j] = True
                bonus = 1 + 0.5 / np.sqrt(cnt + 1)                   # optimism -> exploration
                order = np.lexsort((self.rng.random(K), part_count))  # least-served clients first
                # optimistic estimates pick the node (exploration); admission uses the
                # plain estimates with a safety margin for the ~20% capacity fluctuation
                assign = self._greedy(c_hat * bonus, b_hat * bonus, healthy, order=order,
                                      limit=self.margin * D, c_adm=c_hat, b_adm=b_hat)
            else:
                raise ValueError(self.sched)
            fin, comp, comm, n = self._finish_times(assign, t)
            done = np.zeros(K, bool); tk = np.full(K, np.inf); ek = np.zeros(K)
            for k in range(K):
                j = assign[k]
                if j >= 0 and self.up[t, j]:
                    tk[k] = fin[j]; ek[k] = KAPPA[j] * self.W + P_TX * comm[j]
            if self.sched == "agent":
                down = [j for j in range(J) if n[j] > 0 and not self.up[t, j]]
                if down:                                              # self-healing re-dispatch
                    for j in down:
                        healthy[j] = False; last_probe[j] = t
                    moved = np.where(np.isin(assign, down))[0]
                    alive = np.where(healthy & self.up[t])[0]
                    tau = 0.3 * D
                    assign2 = assign.copy(); assign2[moved] = -1
                    for k in moved:                              # re-dispatch only into spare capacity
                        if not len(alive):
                            break
                        load = np.bincount(assign2[assign2 >= 0], minlength=J)[alive]
                        pred = (load + 1) * self.W / c_hat[alive] + 2 * self.Smb * (load + 1) / b_hat[alive]
                        i = int(np.argmin(pred))
                        if tau + pred[i] <= self.margin * D:
                            assign2[k] = alive[i]
                    fin2, _, comm2, _ = self._finish_times(assign2, t)
                    tk[:] = np.inf; ek[:] = 0
                    for k in range(K):
                        j = assign2[k]
                        if j >= 0 and self.up[t, j]:
                            tk[k] = (tau if k in moved else 0.0) + fin2[j]
                            ek[k] = KAPPA[j] * self.W + P_TX * comm2[j]
                    assign = assign2
                # learn from what was observed this round (only nodes that answered)
                for j in range(J):
                    if n[j] > 0 and self.up[t, j]:
                        obs_c = n[j] * self.W / max(comp[j], 1e-9)
                        obs_b = 2 * self.Smb * n[j] / max(comm[j], 1e-9)
                        a = 0.3 if cnt[j] > 0 else 1.0
                        c_hat[j] = (1 - a) * c_hat[j] + a * obs_c
                        b_hat[j] = (1 - a) * b_hat[j] + a * obs_b
                        cnt[j] += 1
            n_down_assigned[t] = sum(1 for k in range(K) if assign[k] >= 0 and not self.up[t, assign[k]])
            mask[t] = tk <= D
            part_count += mask[t]
            lat[t] = min(np.max(np.where(np.isfinite(tk), tk, D)), D) if mask[t].any() else D
            energy[t] = ek.sum()
        self.mask, self.latency, self.energy = mask, lat, energy
        return self

    def _greedy(self, c, b, ok, order=None, limit=None, c_adm=None, b_adm=None):
        """Load-aware assignment; with `limit`, a client is placed on the best node
        whose predicted finish (with c_adm/b_adm) stays <= limit, else deferred (-1)."""
        assign = np.full(self.K, -1, int); load = np.zeros(self.J)
        idx = np.where(ok)[0] if ok.any() else np.arange(self.J)
        c_adm = c if c_adm is None else c_adm; b_adm = b if b_adm is None else b_adm
        for k in (order if order is not None else range(self.K)):
            pred = (load[idx] + 1) * self.W / c[idx] + 2 * self.Smb * (load[idx] + 1) / b[idx]
            if limit is not None:
                adm = (load[idx] + 1) * self.W / c_adm[idx] + 2 * self.Smb * (load[idx] + 1) / b_adm[idx]
                pred = np.where(adm <= limit, pred, np.inf)
                if not np.isfinite(pred).any():
                    continue
            i = int(np.argmin(pred))
            assign[k] = idx[i]; load[idx[i]] += 1
        return assign

    def summary(self):
        part = self.mask.mean(1)
        n_upd = self.mask.sum()
        out = dict(scheduler=self.sched, scenario=self.scen, deadline_s=float(self.D),
                   mean_round_latency_s=float(self.latency.mean()),
                   mean_energy_J_per_round=float(self.energy.mean()),
                   mean_participation=float(part.mean()),
                   rounds_with_participation_below_50pct=int((part < 0.5).sum()),
                   energy_J_per_aggregated_update=float(self.energy.sum() / max(n_upd, 1)))
        if self.scen == "failures":
            win = part[50:80]
            rec = next((i for i, p in enumerate(win) if p >= 0.9), len(win))
            out.update(participation_during_crash=float(win.mean()), recovery_rounds_after_crash=int(rec))
        return out

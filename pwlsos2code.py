import math
import random
import gurobipy as gp
from gurobipy import GRB
import networkx as nx
import matplotlib.pyplot as plt

# CDF function
def Phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

# ---------------------------
# 1) SIMULATE A RANDOM GRAPH (for shortest path)
# ---------------------------
def simulate_directed_graph(n_nodes=10, edge_prob=0.25, seed=0):
    """
    Build a random directed graph with nodes {0,...,n_nodes-1}.
    Ensure at least one s->t path by explicitly creating a backbone path.
    """
    rng = random.Random(seed)
    V = list(range(n_nodes))
    s, t = 0, n_nodes - 1

    G = nx.DiGraph()
    G.add_nodes_from(V)

    # (A) Add a guaranteed backbone path 0->1->2->...->t
    for i in range(n_nodes - 1):
        G.add_edge(i, i + 1)

    # (B) Add random extra edges
    for i in V:
        for j in V:
            if i != j and rng.random() < edge_prob:
                G.add_edge(i, j)

    # Convert to edge list
    E = list(G.edges())

    return G, V, E, s, t

# ----------------------------------------------
# 2) SIMULATE MIXTURE PARAMETERS ON EACH EDGE
# ----------------------------------------------
def simulate_mixture_edge_params(E, K=3, seed=0):
    """
    For each directed edge e and mixture component k, simulate:
      mu[e][k]     = mean travel time
      sigma2[e][k] = variance travel time (diagonal/independent edge assumption)

    Also returns weights w[k] that sum to 1.
    """
    rng = random.Random(seed)

    # Mixture weights (random positive, normalized)
    raw = [rng.random() + 0.2 for _ in range(K)]
    total = sum(raw)
    w = [r / total for r in raw]

    mu = {}
    sigma2 = {}

    for e in E:
        mu_e = []
        sig2_e = []
        # You can tune these ranges to match your application scale
        base_mean = rng.uniform(2.0, 12.0)  # baseline edge travel time
        base_var = rng.uniform(0.5, 4.0)    # baseline edge variance

        for k in range(K):
            # component-specific scaling
            mean_k = base_mean * rng.uniform(0.7, 1.6)
            var_k = base_var * rng.uniform(0.6, 2.0)

            mu_e.append(mean_k)
            sig2_e.append(var_k)

        mu[e] = mu_e
        sigma2[e] = sig2_e

    return w, mu, sigma2

# -------------------------------------------
# 3) BUILD + SOLVE THE MILP
# -------------------------------------------
def solve_chance_constrained_shortest_path(
    V, E, s, t,
    K, w, b, theta,
    mu, sigma2,
    alpha_breaks=None,
    M_beta=12,
    eps=1e-6,
    output_flag=1
):
    """
    Builds and solves the MILP described above.

    Modeling pieces:
      - shortest path unit-flow constraints on x[e] (binary)
      - v[k] defined linearly from x
      - u[k] approximated by PWL u = 1/sqrt(v)
      - z[e,k] = x[e]*u[k] linearized
      - t[k] defined as b*u[k] - sum_e mu[e,k]*z[e,k]
      - y[k] approximated by PWL y = Phi(t) via addGenConstrPWL
      - chance constraint: sum_k w[k]*y[k] >= theta
      - objective: minimize mixture-mean travel time
    """
    E = list(E)
    V = list(V)

    m = gp.Model("cc_shortest_path_pwl")

    # -------------------------
    # Decision vars: x[e] in {0,1}
    # -------------------------
    x = m.addVars(E, vtype=GRB.BINARY, name="x")

    # -------------------------
    # Shortest path flow constraints
    # -------------------------
    out_edges = {i: [] for i in V}
    in_edges = {i: [] for i in V}
    for (i, j) in E:
        out_edges[i].append((i, j))
        in_edges[j].append((i, j))

    # Unit flow from s to t:
    #   sum_out - sum_in = 1 at s
    #   sum_out - sum_in = -1 at t
    #   sum_out - sum_in = 0 otherwise
    for node in V:
        flow_balance = gp.quicksum(x[e] for e in out_edges[node]) - gp.quicksum(x[e] for e in in_edges[node])
        if node == s:
            m.addConstr(flow_balance == 1, name=f"flow_{node}")
        elif node == t:
            m.addConstr(flow_balance == -1, name=f"flow_{node}")
        else:
            m.addConstr(flow_balance == 0, name=f"flow_{node}")

    # -------------------------
    # Risk-model vars per mixture k
    # -------------------------
    v = m.addVars(K, lb=0.0, vtype=GRB.CONTINUOUS, name="v")                 # v_k = sum sigma2 x
    u = m.addVars(K, lb=0.0, vtype=GRB.CONTINUOUS, name="u")                 # approx 1/sqrt(v_k)
    tvar = m.addVars(K, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="t")    # t_k = b*u - sum mu*z
    y = m.addVars(K, lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name="y")         # approx Phi(t_k)

    # -------------------------
    # Step 1: Define v_k exactly (linear in x)
    # v_k = sum_e sigma2[e,k] * x_e
    # -------------------------
    for k in range(K):
        m.addConstr(
            v[k] == gp.quicksum(sigma2[e][k] * x[e] for e in E),
            name=f"def_v_{k}"
        )

        # Avoid v_k = 0 (since 1/sqrt(0) is infinite).
        # For shortest path, you pick edges, but in degenerate settings variance could be ~0.
        m.addConstr(v[k] >= eps, name=f"v_lb_{k}")

    # -------------------------
    # Step 2: PWL u_k ≈ 1/sqrt(v_k)
    # We'll build breakpoints beta_m per k over [eps, v_max_k].
    # -------------------------
    u_bounds = {}  # store (L,U) bounds for each u_k for McCormick later

    for k in range(K):
        # Loose but safe upper bound on v_k:
        # if all edges were chosen (not possible under flow), v_k <= sum sigma2[e,k].
        v_max_k = sum(sigma2[e][k] for e in E)
        v_min_k = eps

        # Choose M_beta breakpoints (log-spaced) so we resolve behavior near v_min (where 1/sqrt(v) changes fast).
        # If you have better bounds, use them: tighter breakpoints => stronger MILP.
        lo = v_min_k
        hi = max(lo * 10.0, v_max_k)

        betas = [lo * ((hi / lo) ** (i / (M_beta - 1))) for i in range(M_beta)]
        fvals = [1.0 / math.sqrt(bi) for bi in betas]

        # Gurobi PWL constraint:
        # u[k] is forced to lie on the piecewise-linear interpolation of (betas, fvals).
        # Internally, Gurobi uses an SOS2 representation.
        m.addGenConstrPWL(v[k], u[k], betas, fvals, name=f"pwl_u_{k}")

        # Bounds for u_k over breakpoint range (needed for McCormick z = x*u).
        uL = min(fvals)
        uU = max(fvals)
        u_bounds[k] = (uL, uU)

    # -------------------------
    # Step 3: Linearize z_e,k = x_e * u_k
    # z is continuous
    # -------------------------
    EK = gp.tuplelist([(e[0], e[1], k) for e in E for k in range(K)])
    z = m.addVars(EK, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="z")

    for k in range(K):
        uL, uU = u_bounds[k]
        for (i, j) in E:
            m.addConstr(z[i, j, k] <= uU * x[i, j], name=f"mcc1_{i}_{j}_{k}")
            m.addConstr(z[i, j, k] >= uL * x[i, j], name=f"mcc2_{i}_{j}_{k}")
            m.addConstr(z[i, j, k] <= u[k] - uL * (1 - x[i, j]), name=f"mcc3_{i}_{j}_{k}")
            m.addConstr(z[i, j, k] >= u[k] - uU * (1 - x[i, j]), name=f"mcc4_{i}_{j}_{k}")

    # -------------------------
    # Step 4: Define t_k = (b - mu_k^T x)/sqrt(v_k)
    # Using u_k and z_e,k:
    #   t_k = b*u_k - sum_e mu[e,k] * z_e,k
    # -------------------------
    for k in range(K):
        m.addConstr(
            tvar[k] == b * u[k] - gp.quicksum(mu[(i, j)][k] * z[i, j, k] for (i, j) in E),
            name=f"def_t_{k}"
        )

    # -------------------------
    # Step 5: PWL y_k ≈ Phi(t_k)
    # Breakpoints in t-space
    # -------------------------
    if alpha_breaks is None:
        alpha_breaks = [-6, -4, -3, -2, -1, -0.5, 0.0, 0.5, 1, 2, 3, 4, 6]

    alphas = list(alpha_breaks)
    gvals = [Phi(a) for a in alphas]

    for k in range(K):
        m.addGenConstrPWL(tvar[k], y[k], alphas, gvals, name=f"pwl_Phi_{k}")

    # -------------------------
    # Step 6: Chance constraint surrogate
    # sum_k w_k * y_k >= theta
    # -------------------------
    m.addConstr(gp.quicksum(w[k] * y[k] for k in range(K)) >= theta, name="chance")

    # -------------------------
    # Objective: minimize mixture-mean travel time
    # c_e = sum_k w_k * mu[e,k]
    # -------------------------
    mean_cost = {e: sum(w[k] * mu[e][k] for k in range(K)) for e in E}
    m.setObjective(gp.quicksum(mean_cost[e] * x[e] for e in E), GRB.MINIMIZE)

    m.Params.OutputFlag = output_flag
    m.optimize()

    if m.Status != GRB.OPTIMAL:
        print("Solve ended with status:", m.Status)
        return None

    # Extract chosen edges
    chosen_edges = [e for e in E if x[e].X > 0.5]
    lhs = sum(w[k] * y[k].X for k in range(K))

    return {
        "model": m,
        "chosen_edges": chosen_edges,
        "lhs": lhs,
        "x": {e: x[e].X for e in E},
        "v": [v[k].X for k in range(K)],
        "u": [u[k].X for k in range(K)],
        "t": [tvar[k].X for k in range(K)],
        "y": [y[k].X for k in range(K)],
        "obj": m.ObjVal,
    }

# -------------------------------------------
# 4) TURN CHOSEN EDGES INTO AN ORDERED PATH
# -------------------------------------------
def edges_to_path(chosen_edges, s, t):
    """
    Given chosen edges that (should) form an s->t path,
    reconstruct the node sequence by following outgoing edges from s.
    """
    out_map = {}
    for (i, j) in chosen_edges:
        out_map.setdefault(i, []).append(j)

    path = [s]
    cur = s
    seen = set([s])

    # Follow until reach t or get stuck
    while cur != t:
        nxts = out_map.get(cur, [])
        if not nxts:
            break
        # In a clean path there should be exactly one outgoing
        nxt = nxts[0]
        path.append(nxt)
        if nxt in seen:
            # cycle detected
            break
        seen.add(nxt)
        cur = nxt

    return path

# TRUE p(x) CHECK (no approximation)
def true_p_of_x(chosen_edges, K, w, b, mu, sigma2):
    """
    Compute the true (non-PWL) chance probability for a chosen path.
    """
    p = 0.0
    per_k = []
    for k in range(K):
        mu_sum = sum(mu[e][k] for e in chosen_edges)
        v = sum(sigma2[e][k] for e in chosen_edges)
        t_true = (b - mu_sum) / math.sqrt(v)
        y_true = Phi(t_true)
        per_k.append((mu_sum, v, t_true, y_true))
        p += w[k] * y_true
    return p, per_k
# -------------------------------------------
# 5) RUN A SIMULATION
# -------------------------------------------
if __name__ == "__main__":
    # Simulate
    G, V, E, s, t = simulate_directed_graph(n_nodes=12, edge_prob=0.22, seed=1)

    # Mixture params
    K = 3
    w, mu, sigma2 = simulate_mixture_edge_params(E, K=K, seed=2)

    # Chance constraint settings
    theta = 0.90

    # Choose a "deadline" b.
    # Rough heuristic: something like 1.2 * expected travel time along the backbone path
    backbone_edges = [(i, i + 1) for i in range(len(V) - 1)]
    backbone_mean = sum(sum(w[k] * mu[e][k] for k in range(K)) for e in backbone_edges if e in mu)
    b = 1.2 * backbone_mean

    print("Mixture weights w:", w)
    print("s,t:", s, t)
    print("Using b:", b, "theta:", theta)

    # Solve
    sol = solve_chance_constrained_shortest_path(
        V, E, s, t,
        K, w, b, theta,
        mu, sigma2,
        output_flag=1
    )

    if sol is None:
        raise RuntimeError("No solution.")

    chosen_edges = sol["chosen_edges"]
    path_nodes = edges_to_path(chosen_edges, s, t)

    print("\nChosen edges:", chosen_edges)
    print("Path nodes:", path_nodes)
    print("Objective (mean travel time):", sol["obj"])
    print("Chance surrogate LHS:", sol["lhs"])
    print("Per-k t:", sol["t"])
    print("Per-k y:", sol["y"])

    # Plot graph + highlight path edges
    pos = nx.spring_layout(G, seed=3)
    plt.figure()
    nx.draw_networkx_nodes(G, pos, node_size=400)
    nx.draw_networkx_labels(G, pos)
    nx.draw_networkx_edges(G, pos, alpha=0.25, arrows=True)

    # Highlight chosen edges
    nx.draw_networkx_edges(G, pos, edgelist=chosen_edges, width=3.0, arrows=True)

    plt.title("Chance-Constrained Shortest Path (highlighted)")
    plt.axis("off")
    plt.show()

    # ------------- TRUE p(x) evaluation (no PWL) -------------
    p_true, per_k = true_p_of_x(chosen_edges, K, w, b, mu, sigma2)
    print("\nTRUE p(x) =", p_true)
    for k, (mu_sum, v, t_true, y_true) in enumerate(per_k):
        print(f"  k={k}: mu_sum={mu_sum:.3f}, v={v:.3f}, t_true={t_true:.3f}, Phi(t_true)={y_true:.6f}")

    # ------------- Plot PWL breakpoints for u(v)=1/sqrt(v) -------------
    eps = 1e-6
    M_beta = 12

    plt.figure()
    for k in range(K):
        v_max_k = sum(sigma2[e][k] for e in E)
        lo = eps
        hi = max(lo * 10.0, v_max_k)
        betas = [lo * ((hi / lo) ** (i / (M_beta - 1))) for i in range(M_beta)]
        fvals = [1.0 / math.sqrt(bi) for bi in betas]
        plt.plot(betas, fvals, marker="o", label=f"k={k}")

    plt.xscale("log")
    plt.xlabel("v")
    plt.ylabel("u = 1/sqrt(v)")
    plt.title("PWL breakpoints for u(v) = 1/sqrt(v)")
    plt.legend()
    plt.show()

    # ------------- Plot PWL breakpoints for Phi(t) -------------
    alpha_breaks = [-6, -4, -3, -2, -1, -0.5, 0.0, 0.5, 1, 2, 3, 4, 6]
    phi_vals = [Phi(a) for a in alpha_breaks]

    plt.figure()
    plt.plot(alpha_breaks, phi_vals, marker="o")
    plt.xlabel("t")
    plt.ylabel("Phi(t)")
    plt.title("PWL breakpoints for y(t) = Phi(t)")
    plt.show()
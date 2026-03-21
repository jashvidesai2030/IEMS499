import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import gurobipy as gp
from gurobipy import GRB
import networkx as nx
import matplotlib.pyplot as plt
from shapely.geometry import Point
import osmnx as ox

# Section 0. Basic math helpers
def Phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def phi_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

def u_func(v: float) -> float:
    return 1.0 / math.sqrt(v)

def u_prime(v: float) -> float:
    return -0.5 * v ** (-1.5)

# Section 1. Build real road graph (Collectivo -> Tech)
def set_constant_speed_travel_time(G, mph: float = 25.0):
    """
    Overwrite each edge's travel_time using a constant speed.
    Assumes edge lengths are in meters.
    """
    speed_mps = mph * 1609.344 / 3600.0
    for u, v, k, data in G.edges(keys=True, data=True):
        length_m = data.get("length", None)
        if length_m is None:
            continue
        data["speed_mph"] = mph
        data["speed_kph"] = mph * 1.609344
        data["travel_time"] = length_m / speed_mps
    return G


def build_real_route_subgraph_collectivo_to_tech(
    network_type: str = "drive",
    dist_m: int = 2200,
    buffer_m: int = 500,
    mph: float = 25.0,
):
    """
    Build a directed road subgraph around the route from Collectivo Coffee
    to Northwestern Technological Institute.
    """
    ox.settings.use_cache = True
    ox.settings.log_console = False

    center_latlon = (42.05307825, -87.67882035)
    G = ox.graph_from_point(center_latlon, dist=dist_m, network_type=network_type, simplify=True)

    G = ox.add_edge_speeds(G)
    G = ox.add_edge_travel_times(G)

    # Project to meters and overwrite times consistently there
    G_proj = ox.project_graph(G)
    G_proj = set_constant_speed_travel_time(G_proj, mph=mph)

    collectivo_latlon = (42.0483269, -87.6815834)
    tech_latlon = (42.0578296, -87.6760573)

    collectivo_pt_proj = ox.projection.project_geometry(
        Point(collectivo_latlon[1], collectivo_latlon[0]),
        to_crs=G_proj.graph["crs"]
    )[0]
    tech_pt_proj = ox.projection.project_geometry(
        Point(tech_latlon[1], tech_latlon[0]),
        to_crs=G_proj.graph["crs"]
    )[0]

    s_node = ox.distance.nearest_nodes(G_proj, X=collectivo_pt_proj.x, Y=collectivo_pt_proj.y)
    t_node = ox.distance.nearest_nodes(G_proj, X=tech_pt_proj.x, Y=tech_pt_proj.y)

    route_nodes = nx.shortest_path(G_proj, s_node, t_node, weight="travel_time")

    xs = [G_proj.nodes[n]["x"] for n in route_nodes]
    ys = [G_proj.nodes[n]["y"] for n in route_nodes]
    xmin, xmax = min(xs) - buffer_m, max(xs) + buffer_m
    ymin, ymax = min(ys) - buffer_m, max(ys) + buffer_m

    keep_nodes = [
        n for n in G_proj.nodes()
        if xmin <= G_proj.nodes[n]["x"] <= xmax and ymin <= G_proj.nodes[n]["y"] <= ymax
    ]

    G_clip = G_proj.subgraph(keep_nodes).copy()

    # Collapse parallel edges by keeping the fastest edge for each (u,v)
    best = {}
    for u, v, data in G_clip.edges(data=True):
        wgt = float(data.get("travel_time", data.get("length", 1.0)))
        if (u, v) not in best or wgt < best[(u, v)][0]:
            best[(u, v)] = (wgt, data)

    G_simple = nx.DiGraph()
    G_simple.graph.update(G_clip.graph)
    G_simple.add_nodes_from(G_clip.nodes(data=True))
    for (u, v), (_, data) in best.items():
        G_simple.add_edge(u, v, **data)

    # Convert back to lat/lon graph for plotting
    G_latlon = ox.project_graph(G_clip, to_latlong=True)

    nodes = list(G_simple.nodes())
    node2id = {n: i for i, n in enumerate(nodes)}
    id2node = {i: n for n, i in node2id.items()}

    V = list(range(len(nodes)))
    E = [(node2id[u], node2id[v]) for (u, v) in G_simple.edges()]

    tt_base = {}
    for (u, v), (_, data) in best.items():
        i, j = node2id[u], node2id[v]
        tt_base[(i, j)] = float(data.get("travel_time", 1.0))

    s = node2id[s_node]
    t = node2id[t_node]

    return G_latlon, G_simple, V, E, s, t, node2id, id2node, tt_base


# Section 2. Simulate Gaussian mixture parameters
def simulate_mu_around_baseline(
    E: List[Tuple[int, int]],
    tt_base: Dict[Tuple[int, int], float],
    K: int = 2,
    seed: int = 0,
    rel_jitter=(0.85, 1.25),
):
    rng = random.Random(seed)

    raw = [rng.random() + 0.2 for _ in range(K)]
    total = sum(raw)
    w = [r / total for r in raw]

    mu = {}
    for e in E:
        base = tt_base[e]
        mu[e] = [base * rng.uniform(*rel_jitter) for _ in range(K)]

    return w, mu

def simulate_general_cov_params_factor(
    E,
    K=2,
    seed=0,
    rank=1,
    high_risk_edges=None,
    base_A_range=(-0.5, 0.5),
    base_d_range=(0.2, 2.0),
    risk_A_range=(1.0, 2.0),
    risk_d_range=(3.0, 8.0),
):
    """
    Factor covariance form:
        Q_k = A_k^T A_k + diag(d_k)

    If high_risk_edges is provided, those edges are assigned much larger
    covariance loadings / diagonal terms so that routes using them become
    riskier.
    """
    rng = random.Random(seed)

    if high_risk_edges is None:
        high_risk_edges = set()
    else:
        high_risk_edges = set(high_risk_edges)

    E_list = list(E)
    mE = len(E_list)
    e2idx = {e: i for i, e in enumerate(E_list)}

    A = []
    d = []

    for _ in range(K):
        Ak = []
        for _r in range(rank):
            row = []
            for e in E_list:
                if e in high_risk_edges:
                    val = rng.uniform(*risk_A_range)
                    if rng.random() < 0.5:
                        val = -val
                else:
                    val = rng.uniform(*base_A_range)
                row.append(val)
            Ak.append(row)

        dk = []
        for e in E_list:
            if e in high_risk_edges:
                dk.append(rng.uniform(*risk_d_range))
            else:
                dk.append(rng.uniform(*base_d_range))

        A.append(Ak)
        d.append(dk)

    return A, d, e2idx, E_list

def inflate_mu_on_hot_edges(mu, hot_edges, K, bump_factors=None):
    """
    Make hot edges slower in selected mixture components.
    Example:
      component 0 unchanged
      component 1 moderately worse
      component 2 much worse
      ...
    """
    if bump_factors is None:
        bump_factors = [1.0, 1.15, 1.35, 1.55]

    for e in hot_edges:
        for k in range(min(K, len(bump_factors))):
            mu[e][k] *= bump_factors[k]

    return mu

# Section 3. Flow helpers
def build_flow_edge_maps(V, E):
    out_edges = {i: [] for i in V}
    in_edges = {i: [] for i in V}
    for (i, j) in E:
        out_edges[i].append((i, j))
        in_edges[j].append((i, j))
    return out_edges, in_edges


def add_unit_flow_constraints(m, V, E, s, t, x, out_edges, in_edges):
    for node in V:
        flow_balance = (
            gp.quicksum(x[e] for e in out_edges[node]) -
            gp.quicksum(x[e] for e in in_edges[node])
        )
        if node == s:
            m.addConstr(flow_balance == 1, name=f"flow_{node}")
        elif node == t:
            m.addConstr(flow_balance == -1, name=f"flow_{node}")
        else:
            m.addConstr(flow_balance == 0, name=f"flow_{node}")


# Section 4. Bounds
def compute_v_bounds_factor_paper(V, E, s, t, Ak, dk, e2idx, eps=1e-6, output_flag=0):
    """
    Bounds for the general case in the paper using the path polytope P_st.

    We solve

        v(x) = sum_r (A_r^T x)^2 + d^T x

    Lower bound:
        min_{x in P_st} v(x)
    which is a convex QP.

    Upper bound:
        max_{x in P_st} v(x)
    which is a nonconvex QP, but by the paper's argument its optimum
    is attained at an extreme point of P_st.

    Here P_st is the continuous flow relaxation:
        flow balance constraints
        0 <= x_e <= 1
    """
    V = list(V)
    E = list(E)
    rank = len(Ak)

    out_edges, in_edges = build_flow_edge_maps(V, E)

    # Lower bound
    mL = gp.Model("vmin_paper")
    mL.Params.OutputFlag = output_flag

    xL = mL.addVars(E, lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name="x")
    add_unit_flow_constraints(mL, V, E, s, t, xL, out_edges, in_edges)

    rL = mL.addVars(rank, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="r")
    for r in range(rank):
        mL.addConstr(
            rL[r] == gp.quicksum(Ak[r][e2idx[e]] * xL[e] for e in E),
            name=f"def_rL_{r}"
        )

    objL = gp.QuadExpr()
    for r in range(rank):
        objL.add(rL[r] * rL[r])
    objL.add(gp.quicksum(dk[e2idx[e]] * xL[e] for e in E))

    mL.setObjective(objL, GRB.MINIMIZE)
    mL.optimize()

    if mL.Status != GRB.OPTIMAL:
        raise RuntimeError(f"Lower-bound QP for v failed with status {mL.Status}")

    vmin = max(eps, mL.ObjVal)

    # Upper bound
    mU = gp.Model("vmax_paper")
    mU.Params.OutputFlag = output_flag
    mU.Params.NonConvex = 2

    xU = mU.addVars(E, lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name="x")
    add_unit_flow_constraints(mU, V, E, s, t, xU, out_edges, in_edges)

    rU = mU.addVars(rank, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="r")
    for r in range(rank):
        mU.addConstr(
            rU[r] == gp.quicksum(Ak[r][e2idx[e]] * xU[e] for e in E),
            name=f"def_rU_{r}"
        )

    objU = gp.QuadExpr()
    for r in range(rank):
        objU.add(rU[r] * rU[r])
    objU.add(gp.quicksum(dk[e2idx[e]] * xU[e] for e in E))

    mU.setObjective(objU, GRB.MAXIMIZE)
    mU.optimize()

    if mU.Status != GRB.OPTIMAL:
        raise RuntimeError(f"Upper-bound QP for v failed with status {mU.Status}")

    vmax = max(vmin + eps, mU.ObjVal)

    return vmin, vmax

def compute_a_bounds_path_based(V, E, s, t, mu_k):
    """
    Compute tight bounds for a_k(x) = b - mu_k^T x
    using shortest and longest s-t paths.
    """

    G = nx.DiGraph()
    G.add_nodes_from(V)

    for e in E:
        G.add_edge(e[0], e[1], weight=float(mu_k[e]))

    # shortest path
    mu_min = nx.shortest_path_length(G, source=s, target=t, weight="weight")

    # longest path (approximation)
    # negate weights → shortest path becomes longest
    G_neg = nx.DiGraph()
    G_neg.add_nodes_from(V)
    for e in E:
        G_neg.add_edge(e[0], e[1], weight=-float(mu_k[e]))

    try:
        mu_max = -nx.shortest_path_length(G_neg, source=s, target=t, weight="weight")
    except:
        # fallback if something weird happens
        mu_max = mu_min * 2.0

    return mu_min, mu_max


# Section 5. Breakpoints for u(v)=1/sqrt(v)
def breakpoints_u_recursive(v_lo, v_hi, tau, max_pts=500):
    """
    Outer breakpoints:
      beta_{m+1} = min{v_hi, beta_m + beta_m^(5/4) * sqrt(32 tau / 3)}
    """
    if v_lo <= 0:
        raise ValueError("v_lo must be > 0")
    if v_hi <= v_lo:
        return [v_lo, v_hi]

    c = math.sqrt(32.0 * tau / 3.0)
    betas = [float(v_lo)]
    cur = float(v_lo)

    for _ in range(max_pts):
        step = (cur ** 1.25) * c
        nxt = cur + step
        if nxt >= v_hi:
            betas.append(float(v_hi))
            break
        betas.append(float(nxt))
        cur = nxt

    if betas[-1] != v_hi:
        betas[-1] = float(v_hi)

    return betas


def breakpoints_u_recursive_inner(v_lo, v_hi, tau, max_pts=500):
    """
    Inner breakpoints:
      beta_{m+1} = min{v_hi, beta_m + beta_m^(5/4) * sqrt(8 tau / 3)}
    """
    if v_lo <= 0:
        raise ValueError("v_lo must be > 0")
    if v_hi <= v_lo:
        return [v_lo, v_hi]

    c = math.sqrt(8.0 * tau / 3.0)
    betas = [float(v_lo)]
    cur = float(v_lo)

    for _ in range(max_pts):
        step = (cur ** 1.25) * c
        nxt = cur + step
        if nxt >= v_hi:
            betas.append(float(v_hi))
            break
        betas.append(float(nxt))
        cur = nxt

    if betas[-1] != v_hi:
        betas[-1] = float(v_hi)

    return betas


def build_u_outer_pwl(v_lo, v_hi, tau_u):
    """
    Upper PWL approximation via secant interpolation on breakpoints.
    """
    betas = breakpoints_u_recursive(v_lo, v_hi, tau=tau_u)
    vals = [u_func(b) for b in betas]
    return betas, vals


def build_u_inner_pwl(v_lo, v_hi, tau_u):
    """
    Lower PWL approximation via the tangent envelope.
    """
    tangency = breakpoints_u_recursive_inner(v_lo, v_hi, tau=tau_u)
    tangency = sorted(tangency)

    slopes = [u_prime(b) for b in tangency]
    intercepts = [u_func(tangency[i]) - slopes[i] * tangency[i] for i in range(len(tangency))]

    v_breaks = [tangency[0]]
    u_breaks = [u_func(tangency[0])]

    for i in range(len(tangency) - 1):
        m1, c1 = slopes[i], intercepts[i]
        m2, c2 = slopes[i + 1], intercepts[i + 1]
        x_int = (c2 - c1) / (m1 - m2)
        x_int = max(tangency[i], min(tangency[i + 1], x_int))
        y_int = m1 * x_int + c1

        v_breaks.append(float(x_int))
        u_breaks.append(float(y_int))

    v_breaks.append(tangency[-1])
    u_breaks.append(u_func(tangency[-1]))

    clean_v = [v_breaks[0]]
    clean_u = [u_breaks[0]]
    for j in range(1, len(v_breaks)):
        if v_breaks[j] > clean_v[-1] + 1e-10:
            clean_v.append(v_breaks[j])
            clean_u.append(u_breaks[j])

    return clean_v, clean_u


def add_active_u_branch_sos2(m, name, active_expr, v_breaks, u_breaks):
    """
    Active SOS2 representation:
      sum lambda = active_expr
      u = sum u_breaks[m] lambda_m
      vexpr = sum v_breaks[m] lambda_m
    """
    M = len(v_breaks)
    lam = m.addVars(M, lb=0.0, vtype=GRB.CONTINUOUS, name=f"{name}_lam")
    m.addSOS(GRB.SOS_TYPE2, [lam[i] for i in range(M)])

    m.addConstr(gp.quicksum(lam[i] for i in range(M)) == active_expr, name=f"{name}_sum")

    uvar = m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"{name}_u")
    m.addConstr(
        uvar == gp.quicksum(u_breaks[i] * lam[i] for i in range(M)),
        name=f"{name}_u_interp"
    )

    vexpr = gp.quicksum(v_breaks[i] * lam[i] for i in range(M))
    return uvar, lam, vexpr

# Section 6. Phi approximation helpers (curvature-based, per writeup)
def _safe_curvature_term(z: float) -> float:
    """
    Returns |z| * phi(z), which appears in the spacing formulas.
    Clipped away from 0 to avoid numerical blowups.
    """
    return max(abs(z) * phi_pdf(z), 1e-12)


def _positive_tangent_breakpoints(z_hi: float, tau_phi: float, max_pts: int = 200):
    """
    Positive-side breakpoints for tangent-based approximation on [0, z_hi].
    Used for OUTER approximation of Phi on the positive side
    (since Phi is concave on [0, infinity), tangents are upper bounds).

    Spacing rule:
        Delta(z) = sqrt(2 tau / (z phi(z)))
    """
    if z_hi <= 0:
        return [0.0]

    # choose a seed strictly inside (0, z_hi]
    seed = min(1.0, z_hi)
    if seed <= 1e-8:
        return [0.0, z_hi]

    pts = {0.0, z_hi, seed}

    # march inward toward 0
    cur = seed
    for _ in range(max_pts):
        step = math.sqrt(2.0 * tau_phi / _safe_curvature_term(cur))
        nxt = cur - step
        if nxt <= 0.0:
            break
        pts.add(nxt)
        cur = nxt

    # march outward toward z_hi
    cur = seed
    for _ in range(max_pts):
        step = math.sqrt(2.0 * tau_phi / _safe_curvature_term(cur))
        nxt = cur + step
        if nxt >= z_hi:
            break
        pts.add(nxt)
        cur = nxt

    return sorted(pts)


def _negative_secant_breakpoints(z_lo: float, tau_phi: float, max_pts: int = 200):
    """
    Negative-side breakpoints for secant-based approximation on [z_lo, 0].
    Used for OUTER approximation of Phi on the negative side
    (since Phi is convex on (-infinity, 0], secants are upper bounds).

    Spacing rule:
        Delta(z) = 2 sqrt(2 tau / (|z| phi(z)))
    """
    if z_lo >= 0:
        return [0.0]

    seed = max(-1.0, z_lo)
    if seed >= -1e-8:
        return [z_lo, 0.0]

    pts = {z_lo, 0.0, seed}

    # march inward toward 0
    cur = seed
    for _ in range(max_pts):
        step = 2.0 * math.sqrt(2.0 * tau_phi / _safe_curvature_term(cur))
        nxt = cur + step
        if nxt >= 0.0:
            break
        pts.add(nxt)
        cur = nxt

    # go outward toward z_lo
    cur = seed
    for _ in range(max_pts):
        step = 2.0 * math.sqrt(2.0 * tau_phi / _safe_curvature_term(cur))
        nxt = cur - step
        if nxt <= z_lo:
            break
        pts.add(nxt)
        cur = nxt

    return sorted(pts)


def _negative_tangent_breakpoints(z_lo: float, tau_phi: float, max_pts: int = 200):
    """
    Negative-side breakpoints for tangent-based approximation on [z_lo, 0].
    Used for INNER approximation of Phi on the negative side
    (since Phi is convex on (-infinity, 0], tangents are lower bounds).

    Spacing rule:
        Delta(z) = sqrt(2 tau / (|z| phi(z)))
    """
    if z_lo >= 0:
        return [0.0]

    seed = max(-1.0, z_lo)
    if seed >= -1e-8:
        return [z_lo, 0.0]

    pts = {z_lo, 0.0, seed}

    # go inward toward 0
    cur = seed
    for _ in range(max_pts):
        step = math.sqrt(2.0 * tau_phi / _safe_curvature_term(cur))
        nxt = cur + step
        if nxt >= 0.0:
            break
        pts.add(nxt)
        cur = nxt

    # go outward toward z_lo
    cur = seed
    for _ in range(max_pts):
        step = math.sqrt(2.0 * tau_phi / _safe_curvature_term(cur))
        nxt = cur - step
        if nxt <= z_lo:
            break
        pts.add(nxt)
        cur = nxt

    return sorted(pts)


def _positive_secant_breakpoints(z_hi: float, tau_phi: float, max_pts: int = 200):
    """
    Positive-side breakpoints for secant-based approximation on [0, z_hi].
    Used for INNER approximation of Phi on the positive side
    (since Phi is concave on [0, infinity), secants are lower bounds).

    Spacing rule:
        Delta(z) = 2 sqrt(2 tau / (z phi(z)))
    """
    if z_hi <= 0:
        return [0.0]

    seed = min(1.0, z_hi)
    if seed <= 1e-8:
        return [0.0, z_hi]

    pts = {0.0, z_hi, seed}

    # go inward toward 0
    cur = seed
    for _ in range(max_pts):
        step = 2.0 * math.sqrt(2.0 * tau_phi / _safe_curvature_term(cur))
        nxt = cur - step
        if nxt <= 0.0:
            break
        pts.add(nxt)
        cur = nxt

    # go outward toward z_hi
    cur = seed
    for _ in range(max_pts):
        step = 2.0 * math.sqrt(2.0 * tau_phi / _safe_curvature_term(cur))
        nxt = cur + step
        if nxt >= z_hi:
            break
        pts.add(nxt)
        cur = nxt

    return sorted(pts)


def generate_alpha_breaks_outer(z_lo: float, z_hi: float, tau_phi: float, max_pts: int = 80):
    """
    Breakpoints for OUTER approximation of Phi:
      - negative side: secants
      - positive side: tangents
    """
    if not (z_lo < 0 < z_hi):
        raise ValueError("Need z_lo < 0 < z_hi")

    neg = _negative_secant_breakpoints(z_lo, tau_phi)
    pos = _positive_tangent_breakpoints(z_hi, tau_phi)

    alphas = sorted(set(neg + pos))

    if len(alphas) > max_pts:
        idx = [round(i * (len(alphas) - 1) / (max_pts - 1)) for i in range(max_pts)]
        alphas = [alphas[i] for i in idx]
        alphas = sorted(set(alphas))

    return alphas


def generate_alpha_breaks_inner(z_lo: float, z_hi: float, tau_phi: float, max_pts: int = 80):
    """
    Breakpoints for INNER approximation of Phi:
      - negative side: tangents
      - positive side: secants
    """
    if not (z_lo < 0 < z_hi):
        raise ValueError("Need z_lo < 0 < z_hi")

    neg = _negative_tangent_breakpoints(z_lo, tau_phi)
    pos = _positive_secant_breakpoints(z_hi, tau_phi)

    alphas = sorted(set(neg + pos))

    if len(alphas) > max_pts:
        idx = [round(i * (len(alphas) - 1) / (max_pts - 1)) for i in range(max_pts)]
        alphas = [alphas[i] for i in idx]
        alphas = sorted(set(alphas))

    return alphas

def split_breakpoints(z_breaks):
    z_breaks = sorted(z_breaks)
    if 0.0 not in z_breaks:
        raise ValueError("alpha breakpoints must contain 0.0")
    neg = [z for z in z_breaks if z <= 0.0]
    pos = [z for z in z_breaks if z >= 0.0]
    return neg, pos

def add_phi_outer_constraints(m, zvar, yvar, alpha_breaks, name):
    """
    Outer approximation:
      - z<0 : secant interpolation
      - z>=0: tangent constraints
    """
    neg, pos = split_breakpoints(alpha_breaks)

    g = []
    g0 = []
    for z in pos:
        slope = phi_pdf(z)
        intercept = Phi(z) - slope * z
        g.append(slope)
        g0.append(intercept)

    r = m.addVars(3, vtype=GRB.BINARY, name=f"{name}_r")
    zpart = m.addVars(3, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name=f"{name}_zpart")

    m.addConstr(r[0] + r[1] + r[2] == 1, name=f"{name}_partition")
    m.addConstr(zvar == zpart[0] + zpart[1] + zpart[2], name=f"{name}_zsum")

    z_lo = min(alpha_breaks)
    z_hi = max(alpha_breaks)
    phi_left = Phi(neg[0])

    # left tail
    m.addConstr(zpart[0] >= z_lo * r[0], name=f"{name}_tail_lb")
    m.addConstr(zpart[0] <= neg[0] * r[0], name=f"{name}_tail_ub")

    # negative interpolation region
    lam_neg = m.addVars(len(neg), lb=0.0, vtype=GRB.CONTINUOUS, name=f"{name}_lamneg")
    m.addSOS(GRB.SOS_TYPE2, [lam_neg[i] for i in range(len(neg))])
    m.addConstr(gp.quicksum(lam_neg[i] for i in range(len(neg))) == r[1], name=f"{name}_lamneg_sum")
    m.addConstr(
        zpart[1] == gp.quicksum(neg[i] * lam_neg[i] for i in range(len(neg))),
        name=f"{name}_neg_interp_z"
    )

    # positive region
    m.addConstr(zpart[2] >= 0.0, name=f"{name}_pos_lb")
    m.addConstr(zpart[2] <= z_hi * r[2], name=f"{name}_pos_ub")

    # Outer upper bound on Phi
    m.addConstr(
        phi_left * r[0]
        + gp.quicksum(Phi(neg[i]) * lam_neg[i] for i in range(len(neg)))
        + r[2]
        >= yvar,
        name=f"{name}_neg_piece"
    )

    for i in range(len(pos)):
        m.addConstr(
            phi_left * r[0]
            + r[1]
            + g[i] * zpart[2]
            + g0[i] * r[2]
            >= yvar,
            name=f"{name}_pos_tan_{i}"
        )

def add_phi_inner_constraints(m, zvar, yvar, alpha_breaks, name):
    """
    Inner approximation:
      - z<0 : tangent constraints
      - z>=0: secant interpolation
    """
    neg, pos = split_breakpoints(alpha_breaks)

    h = []
    h0 = []
    for z in neg:
        slope = phi_pdf(z)
        intercept = Phi(z) - slope * z
        h.append(slope)
        h0.append(intercept)

    r = m.addVars(3, vtype=GRB.BINARY, name=f"{name}_r")
    zpart = m.addVars(3, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name=f"{name}_zpart")

    m.addConstr(r[0] + r[1] + r[2] == 1, name=f"{name}_partition")
    m.addConstr(zvar == zpart[0] + zpart[1] + zpart[2], name=f"{name}_zsum")

    z_lo = min(alpha_breaks)
    z_hi = max(alpha_breaks)
    phi_right = Phi(pos[-1])

    # negative region
    m.addConstr(zpart[0] >= z_lo * r[0], name=f"{name}_neg_lb")
    m.addConstr(zpart[0] <= 0.0, name=f"{name}_neg_ub")

    # positive interpolation region
    lam_pos = m.addVars(len(pos), lb=0.0, vtype=GRB.CONTINUOUS, name=f"{name}_lampos")
    m.addSOS(GRB.SOS_TYPE2, [lam_pos[i] for i in range(len(pos))])
    m.addConstr(gp.quicksum(lam_pos[i] for i in range(len(pos))) == r[1], name=f"{name}_lampos_sum")
    m.addConstr(
        zpart[1] == gp.quicksum(pos[i] * lam_pos[i] for i in range(len(pos))),
        name=f"{name}_pos_interp_z"
    )

    # right tail
    m.addConstr(zpart[2] >= pos[-1] * r[2], name=f"{name}_tail_lb")
    m.addConstr(zpart[2] <= z_hi * r[2], name=f"{name}_tail_ub")

    # Inner lower bound on Phi: enforce y <= lower approximation
    m.addConstr(
        r[0]
        + gp.quicksum(Phi(pos[i]) * lam_pos[i] for i in range(len(pos)))
        + phi_right * r[2]
        >= yvar,
        name=f"{name}_pos_piece"
    )

    for i in range(len(neg)):
        m.addConstr(
            h[i] * zpart[0]
            + h0[i] * r[0]
            + r[1]
            + phi_right * r[2]
            >= yvar,
            name=f"{name}_neg_tan_{i}"
        )

# Section 7. Sign-split MILP matching the paper

@dataclass
class SolveResult:
    chosen_edges: List[Tuple[int, int]]
    obj: float
    lhs: float
    a: List[float]
    delta: List[float]
    v: List[float]
    u_plus: List[float]
    u_minus: List[float]
    u_total: List[float]
    t: List[float]
    y: List[float]
    v_bounds: Dict[int, Tuple[float, float]]
    a_bounds: Dict[int, Tuple[float, float]]
    t_bounds: Dict[int, Tuple[float, float]]


def solve_ccsp_signsplit(
    V, E, s, t,
    K, w, b, theta,
    mu, A, d, e2idx,
    tau_u=0.10,
    tau_phi=0.10,
    model_mode="outer", # "outer" or "inner"
    eps=1e-6,
    output_flag=1,
):
    if model_mode not in {"outer", "inner"}:
        raise ValueError("model_mode must be 'outer' or 'inner'")

    m = gp.Model(f"ccsp_{model_mode}")
    m.Params.OutputFlag = output_flag
    m.Params.NonConvex = 2

    E = list(E)
    V = list(V)
    rank = len(A[0])

    # x variables + flow
    x = m.addVars(E, vtype=GRB.BINARY, name="x")
    out_edges, in_edges = build_flow_edge_maps(V, E)
    add_unit_flow_constraints(m, V, E, s, t, x, out_edges, in_edges)

    # anti-cycle constraints
    M_flow = len(V)
    pi = m.addVars(V, lb=0.0, ub=M_flow - 1, vtype=GRB.CONTINUOUS, name="pi")
    m.addConstr(pi[s] == 0.0, name="pi_source")
    for (i, j) in E:
        m.addConstr(pi[j] >= pi[i] + 1 - M_flow * (1 - x[i, j]), name=f"order_{i}_{j}")

    # Exact v_k = x^T Q_k x
    v = m.addVars(K, lb=eps, vtype=GRB.CONTINUOUS, name="v")
    rvar = m.addVars(K, rank, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="r")

    v_bounds = {}
    for k in range(K):
        for r in range(rank):
            m.addConstr(
                rvar[k, r] == gp.quicksum(A[k][r][e2idx[e]] * x[e] for e in E),
                name=f"def_r_{k}_{r}"
            )

        quad = gp.QuadExpr()
        for r in range(rank):
            quad.add(rvar[k, r] * rvar[k, r])

        lin = gp.quicksum(d[k][e2idx[e]] * x[e] for e in E)
        m.addQConstr(v[k] == quad + lin, name=f"def_v_{k}")

        vmin_k, vmax_k = compute_v_bounds_factor_paper(
            V, E, s, t,
            Ak=A[k],
            dk=d[k],
            e2idx=e2idx,
            eps=eps,
            output_flag=0,
        )
        v_bounds[k] = (vmin_k, vmax_k)

    # a_k and delta_k
    a = m.addVars(K, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="a")
    delta = m.addVars(K, vtype=GRB.BINARY, name="delta")
    a_bounds = {}

    for k in range(K):
        mu_k = {e: mu[e][k] for e in E}
        mu_min, mu_max = compute_a_bounds_path_based(V, E, s, t, mu_k)

        aL = b - mu_max
        aU = b - mu_min
        a_bounds[k] = (aL, aU)

        m.addConstr(
            a[k] == b - gp.quicksum(mu[e][k] * x[e] for e in E),
            name=f"def_a_{k}"
        )
        m.addConstr(a[k] >= aL * (1 - delta[k]), name=f"a_lb_switch_{k}")
        m.addConstr(a[k] <= aU * delta[k], name=f"a_ub_switch_{k}")

    # u_k^+, u_k^- with branch-specific SOS2
    u_plus = {}
    u_minus = {}
    u_bounds = {}

    for k in range(K):
        vmin_k, vmax_k = v_bounds[k]
        uL_global = 1.0 / math.sqrt(vmax_k)
        uU_global = 1.0 / math.sqrt(vmin_k)
        u_bounds[k] = (uL_global, uU_global)

        v_breaks_U, u_breaks_U = build_u_outer_pwl(vmin_k, vmax_k, tau_u)
        v_breaks_L, u_breaks_L = build_u_inner_pwl(vmin_k, vmax_k, tau_u)

        if model_mode == "inner":
            vp, up = v_breaks_L, u_breaks_L
            vm, um = v_breaks_U, u_breaks_U
        else:
            vp, up = v_breaks_U, u_breaks_U
            vm, um = v_breaks_L, u_breaks_L

        u_plus[k], _, vexpr_plus = add_active_u_branch_sos2(m, f"uplus_{k}", delta[k], vp, up)
        u_minus[k], _, vexpr_minus = add_active_u_branch_sos2(m, f"uminus_{k}", 1 - delta[k], vm, um)

        # active branch must reproduce v_k
        m.addConstr(v[k] == vexpr_plus + vexpr_minus, name=f"def_v_from_branches_{k}")

    # z^+ = x*u^+, z^- = x*u^-
    z_plus = m.addVars([(i, j, k) for (i, j) in E for k in range(K)],
                       lb=0.0, vtype=GRB.CONTINUOUS, name="zplus")
    z_minus = m.addVars([(i, j, k) for (i, j) in E for k in range(K)],
                        lb=0.0, vtype=GRB.CONTINUOUS, name="zminus")

    for k in range(K):
        _, uU_global = u_bounds[k]
        for (i, j) in E:
            # z_plus
            m.addConstr(z_plus[i, j, k] <= uU_global * x[i, j], name=f"zp1_{i}_{j}_{k}")
            m.addConstr(z_plus[i, j, k] <= u_plus[k], name=f"zp2_{i}_{j}_{k}")
            m.addConstr(
                z_plus[i, j, k] >= u_plus[k] - uU_global * (1 - x[i, j]),
                name=f"zp3_{i}_{j}_{k}"
            )

            # z_minus
            m.addConstr(z_minus[i, j, k] <= uU_global * x[i, j], name=f"zm1_{i}_{j}_{k}")
            m.addConstr(z_minus[i, j, k] <= u_minus[k], name=f"zm2_{i}_{j}_{k}")
            m.addConstr(
                z_minus[i, j, k] >= u_minus[k] - uU_global * (1 - x[i, j]),
                name=f"zm3_{i}_{j}_{k}"
            )

    # t_k, y_k, Phi approximation
    tvar = m.addVars(K, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="t")
    y = m.addVars(K, lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name="y")
    t_bounds = {}

    for k in range(K):
        aL, aU = a_bounds[k]
        uL, uU = u_bounds[k]

        tL = min(aL * uL, aL * uU, aU * uL, aU * uU)
        tU = max(aL * uL, aL * uU, aU * uL, aU * uU)
        t_bounds[k] = (tL, tU)

        m.addConstr(
            tvar[k] == b * (u_plus[k] + u_minus[k])
                     - gp.quicksum(mu[e][k] * (z_plus[e[0], e[1], k] + z_minus[e[0], e[1], k]) for e in E),
            name=f"def_t_{k}"
        )
        m.addConstr(tvar[k] >= tL, name=f"t_lb_{k}")
        m.addConstr(tvar[k] <= tU, name=f"t_ub_{k}")

        z_lo = min(tL, -1e-3)
        z_hi = max(tU, 1e-3)

        if model_mode == "outer":
            alphas_k = generate_alpha_breaks_outer(z_lo, z_hi, tau_phi=tau_phi, max_pts=60)
            add_phi_outer_constraints(m, tvar[k], y[k], alphas_k, name=f"phi_outer_{k}")
        else:
            alphas_k = generate_alpha_breaks_inner(z_lo, z_hi, tau_phi=tau_phi, max_pts=60)
            add_phi_inner_constraints(m, tvar[k], y[k], alphas_k, name=f"phi_inner_{k}")

        print(
            f"[{model_mode}] k={k}: t_bounds=({tL:.3f}, {tU:.3f}), "
            f"#alphas={len(alphas_k)}"
        )

    # Chance constraint
    m.addConstr(gp.quicksum(w[k] * y[k] for k in range(K)) >= theta, name="chance")

    # Objective: mean travel time
    mean_cost = {e: sum(w[k] * mu[e][k] for k in range(K)) for e in E}
    m.setObjective(gp.quicksum(mean_cost[e] * x[e] for e in E), GRB.MINIMIZE)

    m.optimize()

    if m.Status != GRB.OPTIMAL:
        return {
            "status": m.Status,
            "result": None,
        }

    chosen_edges = [e for e in E if x[e].X > 0.5]
    lhs = sum(w[k] * y[k].X for k in range(K))

    return {
        "status": m.Status,
        "result": SolveResult(
            chosen_edges=chosen_edges,
            obj=m.ObjVal,
            lhs=lhs,
            a=[a[k].X for k in range(K)],
            delta=[delta[k].X for k in range(K)],
            v=[v[k].X for k in range(K)],
            u_plus=[u_plus[k].X for k in range(K)],
            u_minus=[u_minus[k].X for k in range(K)],
            u_total=[u_plus[k].X + u_minus[k].X for k in range(K)],
            t=[tvar[k].X for k in range(K)],
            y=[y[k].X for k in range(K)],
            v_bounds=v_bounds,
            a_bounds=a_bounds,
            t_bounds=t_bounds,
        )
    }


# Section 8. Refinement algorithm
def solve_outer_inner_pair(
    V, E, s, t,
    K, w, b, theta,
    mu, A, d, e2idx,
    tau_u,
    tau_phi,
    output_flag=0,
):
    outer = solve_ccsp_signsplit(
        V, E, s, t,
        K, w, b, theta,
        mu, A, d, e2idx,
        tau_u=tau_u,
        tau_phi=tau_phi,
        model_mode="outer",
        output_flag=output_flag,
    )
    inner = solve_ccsp_signsplit(
        V, E, s, t,
        K, w, b, theta,
        mu, A, d, e2idx,
        tau_u=tau_u,
        tau_phi=tau_phi,
        model_mode="inner",
        output_flag=output_flag,
    )
    return outer, inner


def iterative_tau_refinement(
    V, E, s, t,
    K, w, b, theta,
    mu, A, d, e2idx,
    tau_u0=0.10,
    tau_phi0=0.10,
    refine_factor=0.5,
    max_iters=10,
    obj_tol=1e-5,
    output_flag=0,
):
    history = []
    tau_u = tau_u0
    tau_phi = tau_phi0

    outer = inner = None

    for it in range(max_iters):
        print(f"\n=== Iteration {it+1} ===")
        print(f"tau_u={tau_u:.3e}, tau_phi={tau_phi:.3e}")

        outer_pack, inner_pack = solve_outer_inner_pair(
            V, E, s, t,
            K, w, b, theta,
            mu, A, d, e2idx,
            tau_u=tau_u,
            tau_phi=tau_phi,
            output_flag=output_flag,
        )

        outer_status = outer_pack["status"]
        inner_status = inner_pack["status"]
        outer = outer_pack["result"]
        inner = inner_pack["result"]

        print(f"outer status = {outer_status}")
        print(f"inner status = {inner_status}")

        if outer is None:
            raise RuntimeError("Outer model became infeasible; cannot continue refinement.")

        p_outer_true, _ = true_p_of_x_factor(outer.chosen_edges, K, w, b, mu, A, d, e2idx)

        if inner is None:
            print("Inner model infeasible at this tolerance; refining further.")
            history.append({
                "iter": it + 1,
                "tau_u": tau_u,
                "tau_phi": tau_phi,
                "obj_outer": outer.obj,
                "obj_inner": float("nan"),
                "gap": float("nan"),
                "p_outer_true": p_outer_true,
                "p_inner_true": float("nan"),
                "outer_edges": outer.chosen_edges,
                "inner_edges": [],
                "outer_status": outer_status,
                "inner_status": inner_status,
            })

            tau_u *= refine_factor
            tau_phi *= refine_factor
            continue

        p_inner_true, _ = true_p_of_x_factor(inner.chosen_edges, K, w, b, mu, A, d, e2idx)
        gap = abs(inner.obj - outer.obj)

        print(f"outer obj = {outer.obj:.6f}")
        print(f"inner obj = {inner.obj:.6f}")
        print(f"obj gap   = {gap:.6e}")
        print(f"true p(outer path) = {p_outer_true:.8f}")
        print(f"true p(inner path) = {p_inner_true:.8f}")
        print("outer edges:", outer.chosen_edges)
        print("inner edges:", inner.chosen_edges)

        history.append({
            "iter": it + 1,
            "tau_u": tau_u,
            "tau_phi": tau_phi,
            "obj_outer": outer.obj,
            "obj_inner": inner.obj,
            "gap": gap,
            "p_outer_true": p_outer_true,
            "p_inner_true": p_inner_true,
            "outer_edges": outer.chosen_edges,
            "inner_edges": inner.chosen_edges,
            "outer_status": outer_status,
            "inner_status": inner_status,
        })

        if gap <= obj_tol:
            print("Stopping: objectives match within tolerance.")
            break

        tau_u *= refine_factor
        tau_phi *= refine_factor

    return {
        "history": history,
        "outer": outer,
        "inner": inner,
        "tau_u": tau_u,
        "tau_phi": tau_phi,
    }

# Section 9. Diagnostics / evaluation
def edges_to_path(chosen_edges, s, t):
    out_map = {}
    for (i, j) in chosen_edges:
        out_map.setdefault(i, []).append(j)

    path = [s]
    cur = s
    seen = {s}

    while cur != t:
        nxts = out_map.get(cur, [])
        if not nxts:
            break
        nxt = nxts[0]
        path.append(nxt)
        if nxt in seen:
            break
        seen.add(nxt)
        cur = nxt

    return path


def true_p_of_x_factor(chosen_edges, K, w, b, mu, A, d, e2idx):
    xvec = [0.0] * len(e2idx)
    for e in chosen_edges:
        xvec[e2idx[e]] = 1.0

    p = 0.0
    per_k = []
    for k in range(K):
        mu_sum = sum(mu[e][k] for e in chosen_edges)

        rank = len(A[k])
        v = 0.0
        for r in range(rank):
            dot = 0.0
            for i in range(len(xvec)):
                if xvec[i] != 0.0:
                    dot += A[k][r][i] * xvec[i]
            v += dot * dot

        v += sum(d[k][i] * xvec[i] for i in range(len(xvec)))

        t_true = (b - mu_sum) / math.sqrt(v)
        y_true = Phi(t_true)
        per_k.append((mu_sum, v, t_true, y_true))
        p += w[k] * y_true

    return p, per_k


def print_expected_travel_time(chosen_edges, K, w, mu):
    per_k = []
    for k in range(K):
        mk = sum(mu[e][k] for e in chosen_edges)
        per_k.append(mk)

    mix_mean = sum(w[k] * per_k[k] for k in range(K))

    print("\n--- Expected travel time along chosen path ---")
    for k in range(K):
        print(f"  Component k={k}: E[T | k] = {per_k[k]:.3f}")
    print(f"  Mixture mean:     E[T]     = {mix_mean:.3f}")
    return mix_mean, per_k


def plot_route_with_basemap(G_latlon, route_osm_nodes, title="CCSP route"):
    import geopandas as gpd
    import contextily as ctx
    from shapely.geometry import LineString

    G_3857 = ox.project_graph(G_latlon, to_crs=3857)
    edges = ox.graph_to_gdfs(G_3857, nodes=False, edges=True)
    node_xy = {n: (data["x"], data["y"]) for n, data in G_3857.nodes(data=True)}

    coords = [node_xy[n] for n in route_osm_nodes if n in node_xy]
    if len(coords) < 2:
        raise ValueError("Route has fewer than 2 projected nodes.")

    route_line = LineString(coords)
    route_gdf = gpd.GeoDataFrame(geometry=[route_line], crs=3857)

    fig, ax = plt.subplots(figsize=(7, 9))
    edges.plot(ax=ax, linewidth=1, alpha=0.6)
    route_gdf.plot(ax=ax, linewidth=5, alpha=0.9)
    ctx.add_basemap(ax, source=ctx.providers.CartoDB.Positron)
    ax.set_axis_off()
    ax.set_title(title)
    plt.show()

def plot_refinement_history(history):
    iters = [h["iter"] for h in history]
    outer_obj = [h["obj_outer"] for h in history]
    inner_obj = [h["obj_inner"] for h in history]
    gaps = [h["gap"] for h in history]
    p_outer = [h["p_outer_true"] for h in history]
    p_inner = [h["p_inner_true"] for h in history]

    plt.figure()
    plt.plot(iters, outer_obj, marker="o", label="Outer objective")
    inner_pairs = [(i, v) for i, v in zip(iters, inner_obj) if not math.isnan(v)]
    if inner_pairs:
        plt.plot([p[0] for p in inner_pairs], [p[1] for p in inner_pairs], marker="o", label="Inner objective")
    plt.xlabel("Iteration")
    plt.ylabel("Objective value")
    plt.title("Outer and Inner Objectives Across Refinement")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

    gap_pairs = [(i, v) for i, v in zip(iters, gaps) if not math.isnan(v)]
    if gap_pairs:
        plt.figure()
        plt.plot([p[0] for p in gap_pairs], [p[1] for p in gap_pairs], marker="o")
        plt.xlabel("Iteration")
        plt.ylabel(r"$|z_I^t - z_O^t|$")
        plt.title("Objective Gap Across Refinement")
        if all(v > 0 for _, v in gap_pairs):
            plt.yscale("log")
        plt.grid(True, alpha=0.3)
        plt.show()

    plt.figure()
    plt.plot(iters, p_outer, marker="o", label="True p(x) of outer solution")
    p_inner_pairs = [(i, v) for i, v in zip(iters, p_inner) if not math.isnan(v)]
    if p_inner_pairs:
        plt.plot([p[0] for p in p_inner_pairs], [p[1] for p in p_inner_pairs], marker="o", label="True p(x) of inner solution")
    plt.xlabel("Iteration")
    plt.ylabel("True chance probability")
    plt.title("True Feasibility of Outer and Inner Solutions")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def print_refinement_history_table(history):
    print("\n=== Refinement History ===")
    print(f"{'it':>3} {'tau_u':>10} {'tau_phi':>10} {'obj_outer':>12} {'obj_inner':>12} {'gap':>12} {'p_outer':>12} {'p_inner':>12}")
    for h in history:
        obj_inner = h["obj_inner"]
        gap = h["gap"]
        p_inner = h["p_inner_true"]

        obj_inner_str = f"{obj_inner:>12.4f}" if not math.isnan(obj_inner) else f"{'infeas':>12}"
        gap_str = f"{gap:>12.4e}" if not math.isnan(gap) else f"{'---':>12}"
        p_inner_str = f"{p_inner:>12.6f}" if not math.isnan(p_inner) else f"{'---':>12}"

        print(
            f"{h['iter']:>3} "
            f"{h['tau_u']:>10.3e} "
            f"{h['tau_phi']:>10.3e} "
            f"{h['obj_outer']:>12.4f} "
            f"{obj_inner_str} "
            f"{gap_str} "
            f"{h['p_outer_true']:>12.6f} "
            f"{p_inner_str}"
        )

def plot_final_component_diagnostics(per_k):
    ks = list(range(len(per_k)))
    mu_sums = [x[0] for x in per_k]
    v_vals = [x[1] for x in per_k]
    t_vals = [x[2] for x in per_k]
    phi_vals = [x[3] for x in per_k]

    plt.figure()
    plt.bar(ks, mu_sums)
    plt.xlabel("Mixture component k")
    plt.ylabel(r"$\sum_e \mu_{ek} x_e$")
    plt.title("Component-wise Mean Travel Time Along Final Route")
    plt.show()

    plt.figure()
    plt.bar(ks, v_vals)
    plt.xlabel("Mixture component k")
    plt.ylabel(r"$v_k(\mathbf{x})$")
    plt.title("Component-wise Variance Along Final Route")
    plt.show()

    plt.figure()
    plt.bar(ks, t_vals)
    plt.xlabel("Mixture component k")
    plt.ylabel(r"$t_k$")
    plt.title("Component-wise Standardized Slack")
    plt.show()

    plt.figure()
    plt.bar(ks, phi_vals)
    plt.xlabel("Mixture component k")
    plt.ylabel(r"$\Phi(t_k)$")
    plt.title("Component-wise Chance Terms")
    plt.show()

# Section 10. Testing (2 ex, comment whichever you are testing)
if __name__ == "__main__":
    # Build road graph
    G_latlon, G_simple, V, E, s, t, node2id, id2node, tt_base = \
        build_real_route_subgraph_collectivo_to_tech(
            network_type="drive",
            dist_m=2200,
            buffer_m=250,
            mph=25.0,
        )

    print(f"Graph size: |V|={len(V)}, |E|={len(E)}, s={s}, t={t}")

    K = 4
    rank = 1

    # Step 1: simulate means
    w, mu = simulate_mu_around_baseline(E, tt_base, K=K, seed=2)

    # Step 2: compute current mean-cost shortest path
    G_cost = nx.DiGraph()
    G_cost.add_nodes_from(V)

    mean_cost = {e: sum(w[k] * mu[e][k] for k in range(K)) for e in E}
    for e in E:
        G_cost.add_edge(e[0], e[1], weight=mean_cost[e])

    sp_nodes = nx.shortest_path(G_cost, source=s, target=t, weight="weight")
    sp_edges = list(zip(sp_nodes[:-1], sp_nodes[1:]))

    print("\nBaseline shortest path (mean-optimal):", sp_edges)

    # Step 3: Flag hot edges
    mid_start = max(0, len(sp_edges)//2 - 2)
    mid_end = min(len(sp_edges), mid_start + 4)
    hot_edges = set(sp_edges[mid_start:mid_end])

    print("Hot edges:", hot_edges)
    # Step 4: NOW inflate means on hot edges
    mu = inflate_mu_on_hot_edges(
        mu,
        hot_edges,
        K=K,
        bump_factors=[1.0, 1.30, 1.70, 2.20]
    )

    # Step 5: simulate covariance with those edges made risky
    A, d, e2idx, E_list = simulate_general_cov_params_factor(
        E,
        K=K,
        seed=2,
        rank=rank,
        high_risk_edges=hot_edges,
        base_A_range=(-0.15, 0.15),
        base_d_range=(0.05, 0.2),
        risk_A_range=(4.0, 7.0),
        risk_d_range=(10.0, 50.0),
    )

    theta = 0.90

    # Recompute mean-cost shortest path after inflating hot-edge means
    G_cost = nx.DiGraph()
    G_cost.add_nodes_from(V)
    mean_cost = {e: sum(w[k] * mu[e][k] for k in range(K)) for e in E}
    for e in E:
        G_cost.add_edge(e[0], e[1], weight=mean_cost[e])

    sp_nodes = nx.shortest_path(G_cost, source=s, target=t, weight="weight")
    sp_edges = list(zip(sp_nodes[:-1], sp_nodes[1:]))
    sp_mean = sum(mean_cost[e] for e in sp_edges)

    b = 1.25 * sp_mean

    print("Mixture weights w:", w)
    print("Using b:", b, "theta:", theta)

    p_sp, per_k_sp = true_p_of_x_factor(sp_edges, K, w, b, mu, A, d, e2idx)
    print("\nTrue p(x) of mean-cost shortest path =", p_sp)
    for k, (mu_sum, v_val, t_true, y_true) in enumerate(per_k_sp):
        print(f"  k={k}: mu_sum={mu_sum:.3f}, v={v_val:.3f}, t={t_true:.3f}, Phi={y_true:.6f}")

    result = iterative_tau_refinement(
        V, E, s, t,
        K, w, b, theta,
        mu, A, d, e2idx,
        tau_u0=0.25,
        tau_phi0=0.25,
        refine_factor=0.5,
        max_iters=5,
        obj_tol=1e-6,
        output_flag=0,
    )

    print_refinement_history_table(result["history"])
    plot_refinement_history(result["history"])

    # Inspect final outer solution
    sol = result["outer"]
    chosen_edges = sol.chosen_edges
    path_nodes = edges_to_path(chosen_edges, s, t)
    route_osm_nodes = [id2node[i] for i in path_nodes]

    print(f"\nFinal outer objective = {sol.obj:.3f}")
    print(f"Chance surrogate LHS  = {sol.lhs:.6f}")
    print("Chosen edges:", chosen_edges)
    print("Path nodes:", path_nodes)
    print("a:", sol.a)
    print("delta:", sol.delta)
    print("t:", sol.t)
    print("y:", sol.y)

    mix_mean_check, _ = print_expected_travel_time(chosen_edges, K, w, mu)
    print(f"Mixture mean (minutes) = {mix_mean_check / 60:.2f}")

    p_true, per_k = true_p_of_x_factor(chosen_edges, K, w, b, mu, A, d, e2idx)
    plot_final_component_diagnostics(per_k)
    print("\nTRUE p(x) =", p_true)
    for k, (mu_sum, v_val, t_true, y_true) in enumerate(per_k):
        print(f"  k={k}: mu_sum={mu_sum:.3f}, v={v_val:.3f}, t={t_true:.3f}, Phi={y_true:.6f}")

    plot_route_with_basemap(G_latlon, route_osm_nodes, title="Chance-Constrained Shortest Path")

'''
### Synthetic layered random graph experiment
def build_two_corridor_graph(seed=0):
    """
    Build a synthetic DAG with two main s-t corridors:

      top corridor    = faster in mean, riskier
      bottom corridor = slower in mean, safer

    Plus a few cross-links so the optimizer has options.
    """
    rng = random.Random(seed)
    G = nx.DiGraph()

    # Node layout
    # source
    s = 0

    # top path nodes
    top = [1, 2, 3, 4]

    # bottom path nodes
    bot = [5, 6, 7, 8]

    # sink
    t = 9

    nodes = [s] + top + bot + [t]
    G.add_nodes_from(nodes)

    # top corridor
    G.add_edges_from([
        (s, 1), (1, 2), (2, 3), (3, 4), (4, t)
    ])

    # bottom corridor
    G.add_edges_from([
        (s, 5), (5, 6), (6, 7), (7, 8), (8, t)
    ])

    # cross-links
    extra = [
        (1, 6), (2, 7), (3, 8),
        (5, 2), (6, 3), (7, 4)
    ]
    for e in extra:
        if rng.random() < 0.9:
            G.add_edge(*e)

    V = list(G.nodes())
    E = list(G.edges())

    pos = {
        s: (0, 0),
        1: (1, 1), 2: (2, 1), 3: (3, 1), 4: (4, 1),
        5: (1, -1), 6: (2, -1), 7: (3, -1), 8: (4, -1),
        t: (5, 0),
    }

    return G, V, E, s, t, pos

def simulate_tradeoff_parameters(E, K=3, seed=0):
    """
    Create a deliberate mean-risk tradeoff:

    - top corridor edges: lower mean, higher variance
    - bottom corridor edges: higher mean, lower variance
    - cross-links: intermediate

    Returns:
      w, mu, A, d, e2idx, tt_base
    """
    rng = random.Random(seed)

    raw = [rng.random() + 0.2 for _ in range(K)]
    total = sum(raw)
    w = [r / total for r in raw]

    e2idx = {e: i for i, e in enumerate(E)}
    mE = len(E)

    # identify edge types from node numbers
    top_edges = {(0,1), (1,2), (2,3), (3,4), (4,9)}
    bot_edges = {(0,5), (5,6), (6,7), (7,8), (8,9)}

    mu = {}
    tt_base = {}

    for e in E:
        if e in top_edges:
            base = rng.uniform(7.0, 9.0)     # faster
        elif e in bot_edges:
            base = rng.uniform(10.0, 12.0)   # slower
        else:
            base = rng.uniform(8.5, 11.0)    # intermediate

        tt_base[e] = base

        # mixture means
        if e in top_edges:
            # more volatile means across components
            mu[e] = [
                base * rng.uniform(0.75, 1.45)
                for _ in range(K)
            ]
        elif e in bot_edges:
            # more stable means
            mu[e] = [
                base * rng.uniform(0.95, 1.10)
                for _ in range(K)
            ]
        else:
            mu[e] = [
                base * rng.uniform(0.85, 1.20)
                for _ in range(K)
            ]

    # factor covariance data
    rank = 1
    A = []
    d = []

    for k in range(K):
        Ak = [[0.0 for _ in range(mE)]]
        dk = [0.0 for _ in range(mE)]

        for e in E:
            idx = e2idx[e]

            if e in top_edges:
                # risky
                Ak[0][idx] = rng.uniform(0.9, 1.4)
                dk[idx] = rng.uniform(1.0, 2.0)
            elif e in bot_edges:
                # safer
                Ak[0][idx] = rng.uniform(0.2, 0.5)
                dk[idx] = rng.uniform(0.1, 0.4)
            else:
                # intermediate
                Ak[0][idx] = rng.uniform(0.4, 0.9)
                dk[idx] = rng.uniform(0.3, 0.9)

        A.append(Ak)
        d.append(dk)

    return w, mu, A, d, e2idx, tt_base


def plot_synthetic_graph_solution(G, pos, chosen_edges=None, title="Synthetic graph"):
    plt.figure(figsize=(10, 5))
    nx.draw_networkx_nodes(G, pos, node_size=400)
    nx.draw_networkx_labels(G, pos, font_size=9)
    nx.draw_networkx_edges(G, pos, alpha=0.25, arrows=True)

    if chosen_edges:
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=chosen_edges,
            width=3.0,
            alpha=0.9,
            arrows=True
        )

    plt.title(title)
    plt.axis("off")
    plt.show()

def run_tradeoff_experiment(
    seed=0,
    K=3,
    theta=0.90,
    alpha=1.02,
    tau_u0=0.5,
    tau_phi0=0.5,
    refine_factor=0.5,
    max_iters=6,
    obj_tol=1e-6,
    output_flag=0,
):
    G, V, E, s, t, pos = build_two_corridor_graph(seed=seed)
    w, mu, A, d, e2idx, tt_base = simulate_tradeoff_parameters(E, K=K, seed=seed+10)

    mean_cost = {e: sum(w[k] * mu[e][k] for k in range(K)) for e in E}

    G_cost = nx.DiGraph()
    G_cost.add_nodes_from(V)
    for e in E:
        G_cost.add_edge(e[0], e[1], weight=mean_cost[e])

    sp_nodes = nx.shortest_path(G_cost, source=s, target=t, weight="weight")
    sp_edges = list(zip(sp_nodes[:-1], sp_nodes[1:]))
    sp_mean = sum(mean_cost[e] for e in sp_edges)

    b = alpha * sp_mean

    p_sp, per_k_sp = true_p_of_x_factor(sp_edges, K, w, b, mu, A, d, e2idx)

    print("\n=== Two-corridor tradeoff experiment ===")
    print(f"K={K}, theta={theta}, alpha={alpha}, b={b:.4f}")
    print("Mixture weights w:", w)
    print("Baseline shortest path:", sp_edges)
    print(f"Baseline mean = {sp_mean:.4f}")
    print(f"True p(baseline shortest path) = {p_sp:.6f}")

    result = iterative_tau_refinement(
        V, E, s, t,
        K, w, b, theta,
        mu, A, d, e2idx,
        tau_u0=tau_u0,
        tau_phi0=tau_phi0,
        refine_factor=refine_factor,
        max_iters=max_iters,
        obj_tol=obj_tol,
        output_flag=output_flag,
    )

    print_refinement_history_table(result["history"])
    plot_refinement_history(result["history"])

    if result["outer"] is not None:
        outer_edges = result["outer"].chosen_edges
        plot_synthetic_graph_solution(
            G, pos, chosen_edges=outer_edges,
            title="Two-corridor tradeoff: chosen route"
        )

    return {
        "graph": G,
        "V": V,
        "E": E,
        "s": s,
        "t": t,
        "pos": pos,
        "w": w,
        "mu": mu,
        "A": A,
        "d": d,
        "e2idx": e2idx,
        "result": result,
    }

if __name__ == "__main__":
    trade = run_tradeoff_experiment(
        seed=5,
        K=3,
        theta=0.75,
        alpha=1.15,
        tau_u0=0.50,
        tau_phi0=0.50,
        refine_factor=0.5,
        max_iters=6,
        obj_tol=1e-6,
        output_flag=0,
    )
'''
# to run the code type this: 
# conda activate ccpath
# python /Users/jashvidesai/iems499/ccsp_clean.py
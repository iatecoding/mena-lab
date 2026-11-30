"""Pure-NumPy/ASE molecular graph, stereochemistry, symmetry-aware Kabsch RMSD, and geometry perturbation helpers."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

from ase import Atoms
from ase.data import covalent_radii
import numpy as np

TRANSITION_METALS: frozenset[int] = frozenset({*range(21, 31), *range(39, 49), *range(57, 81)})
_MAX_VALENCE: dict[int, int] = {1: 1, 6: 4, 7: 4, 9: 1, 17: 1, 35: 1, 53: 1}
_NONMETAL_Z: frozenset[int] = frozenset({1, 6, 7, 8, 9, 15, 16, 17, 34, 35, 53})
_RCOV_LUT = np.pad(np.asarray(covalent_radii, dtype=np.float64), (0, 20), constant_values=1.5)


def cov_radii(z: np.ndarray) -> np.ndarray:
    """Return Cordero covalent radii (Angstrom) for atomic numbers `z`."""
    z_i = np.clip(np.asarray(z, dtype=np.int64), 0, len(_RCOV_LUT) - 1)
    return np.where(z_i == 0, 1.5, _RCOV_LUT[z_i])


def _tet_vol(pos: np.ndarray, nbrs: tuple[int, int, int, int]) -> float:
    p0 = pos[nbrs[0]]; v1, v2, v3 = pos[nbrs[1]] - p0, pos[nbrs[2]] - p0, pos[nbrs[3]] - p0
    d = float(np.linalg.norm(v1) * np.linalg.norm(v2) * np.linalg.norm(v3))
    return 0.0 if d < 1e-12 else float(np.dot(np.cross(v1, v2), v3) / d)


@dataclass(frozen=True)
class MolGraph:
    """Immutable topological, stereochemical, and symmetry summary of a reference molecule."""

    z: np.ndarray; r_cov: np.ndarray; bonds: tuple[tuple[int, int], ...]; adj: tuple[tuple[int, ...], ...]
    n_components: int; n_rings: int; ring_bonds: frozenset[tuple[int, int]]; rings: tuple[tuple[int, ...], ...]
    flexible_rings: tuple[tuple[int, ...], ...]; rotatable_bonds: tuple[tuple[int, int, tuple[int, ...]], ...]
    wl_classes: np.ndarray; chiral_centers: tuple[tuple[int, tuple[int, int, int, int], int], ...]
    ez_bonds: tuple[tuple[int, int, int, int, int], ...]; heavy_indices: np.ndarray; heavy_perms: np.ndarray
    nonbonded_pairs: tuple[np.ndarray, np.ndarray, np.ndarray]; bond_ref_lengths: np.ndarray


def detect_bonds(z: np.ndarray, pos: np.ndarray) -> tuple[tuple[tuple[int, int], ...], np.ndarray]:
    """Detect covalent bonds via Cordero radii with valence pruning to reject steric-clash false bonds."""
    n = len(z)
    if n < 2:
        return (), np.empty((0, 0), dtype=np.float64)
    p = np.asarray(pos, dtype=np.float64)
    dist = np.sqrt(np.sum((p[:, None, :] - p[None, :, :]) ** 2, axis=-1))
    rc = cov_radii(z)
    is_nm = np.array([int(zi) in _NONMETAL_Z for zi in z.tolist()], dtype=bool)
    rsum = rc[:, None] + rc[None, :]
    iu, iv = np.triu_indices(n, k=1)
    mask = (dist[iu, iv] > 0.35) & (dist[iu, iv] <= np.where(is_nm[:, None] & is_nm[None, :], 1.20, 1.25)[iu, iv] * rsum[iu, iv])
    edges: set[tuple[int, int]] = {(int(u), int(v)) for u, v in zip(iu[mask].tolist(), iv[mask].tolist())}
    while True:
        adj_t: list[list[int]] = [[] for _ in range(n)]
        for u, v in edges:
            adj_t[u].append(v); adj_t[v].append(u)
        drop, worst = None, -1.0
        for i in range(n):
            mv = _MAX_VALENCE.get(int(z[i]))
            if mv is None or len(adj_t[i]) <= mv or any(int(z[w]) not in _NONMETAL_Z for w in adj_t[i]):
                continue
            for w in adj_t[i]:
                ratio = float(dist[i, w] / max(float(rsum[i, w]), 1e-6))
                if ratio > worst:
                    worst, drop = ratio, ((i, w) if i < w else (w, i))
        if drop is None:
            break
        edges.remove(drop)
    return tuple(sorted(edges)), dist


def _bfs_collect(start: int, adj: tuple[tuple[int, ...], ...], blocked: int = -1) -> list[int]:
    seen, q, out = {blocked, start}, deque([start]), []
    while q:
        for v in adj[q.popleft()]:
            if v not in seen:
                seen.add(v); out.append(v); q.append(v)
    return sorted(out)


def _find_ring_bonds(n: int, bonds: tuple[tuple[int, int], ...], adj: tuple[tuple[int, ...], ...]) -> frozenset[tuple[int, int]]:
    """Return all edges belonging to at least one cycle (complement of Tarjan bridges)."""
    disc, low, bridges, timer = [-1] * n, [0] * n, set(), 0
    for root in range(n):
        if disc[root] != -1:
            continue
        stack = [(root, -1, 0)]
        disc[root] = low[root] = timer; timer += 1
        while stack:
            u, parent, idx = stack[-1]
            if idx < len(adj[u]):
                v = adj[u][idx]; stack[-1] = (u, parent, idx + 1)
                if v == parent:
                    continue
                if disc[v] == -1:
                    disc[v] = low[v] = timer; timer += 1; stack.append((v, u, 0))
                else:
                    low[u] = min(low[u], disc[v])
            else:
                stack.pop()
                if parent != -1:
                    low[parent] = min(low[parent], low[u])
                    if low[u] > disc[parent]:
                        bridges.add((u, parent) if u < parent else (parent, u))
    return frozenset(e for e in bonds if e not in bridges)


def _find_rings(adj: tuple[tuple[int, ...], ...], ring_bonds: frozenset[tuple[int, int]], pos: np.ndarray, max_ring: int = 18) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    """Enumerate shortest cycles through each ring bond and classify flexible (non-aromatic) rings."""
    unique: set[tuple[int, ...]] = set()
    for u, v in ring_bonds:
        prev, depth, q, found = {u: -1}, {u: 0}, deque([u]), False
        while q and not found:
            cur = q.popleft()
            if depth[cur] >= max_ring - 1:
                continue
            for nxt in adj[cur]:
                if (cur == u and nxt == v) or (cur == v and nxt == u) or nxt in prev:
                    continue
                prev[nxt], depth[nxt] = cur, depth[cur] + 1
                if nxt == v:
                    found = True; break
                q.append(nxt)
        if not found:
            continue
        cyc, cur = [], v
        while cur != -1:
            cyc.append(cur); cur = prev[cur]
        if len(cyc) <= max_ring:
            mi = min(range(len(cyc)), key=cyc.__getitem__)
            cyc = cyc[mi:] + cyc[:mi]
            unique.add(tuple([cyc[0], *reversed(cyc[1:])] if len(cyc) > 2 and cyc[-1] < cyc[1] else cyc))
    rings = tuple(sorted(unique, key=lambda r: (len(r), r)))
    flex = []
    for ring in rings:
        L = len(ring)
        if 5 <= L <= max_ring:
            if L >= 7 or any(len(adj[a]) >= 4 for a in ring):
                flex.append(ring)
            else:
                pts = pos[list(ring)]; centered = pts - pts.mean(axis=0, keepdims=True)
                if float(np.max(np.abs(centered @ np.linalg.svd(centered, full_matrices=False)[2][-1]))) >= 0.08:
                    flex.append(ring)
    return rings, tuple(flex)


def _wl_classes(z: np.ndarray, adj: tuple[tuple[int, ...], ...], ring_bonds: frozenset[tuple[int, int]]) -> np.ndarray:
    """Deterministic Weisfeiler-Lehman graph-invariant vertex classes."""
    n = len(z)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    rb = [0] * n
    for u, v in ring_bonds:
        rb[u] += 1; rb[v] += 1
    raw = [(int(z[i]), len(adj[i]), rb[i]) for i in range(n)]
    lut = {k: i for i, k in enumerate(sorted(set(raw)))}
    cls = [lut[x] for x in raw]
    for _ in range(min(n, 10)):
        nxt = [(cls[i], tuple(sorted(cls[j] for j in adj[i]))) for i in range(n)]
        ulut = {k: i for i, k in enumerate(sorted(set(nxt)))}
        if len(ulut) == len(lut):
            break
        cls, lut = [ulut[x] for x in nxt], ulut
    return np.asarray(cls, dtype=np.int64)


def _classify_bond(u: int, v: int, z: np.ndarray, rc: np.ndarray, adj: tuple[tuple[int, ...], ...], dist: np.ndarray) -> tuple[bool, bool]:
    """Return `(is_double_or_triple, is_amide_like)` for a non-ring bond `(u, v)`."""
    zu, zv, du, dv, r = int(z[u]), int(z[v]), len(adj[u]), len(adj[v]), float(dist[u, v])
    if (zu == 6 and zv == 6 and du <= 3 and dv <= 3 and r < 1.41) or (zu == 7 and zv == 7 and du <= 2 and dv <= 2 and r < 1.32):
        return True, False
    if {zu, zv} == {6, 7}:
        ci, ni = (u, v) if zu == 6 else (v, u)
        if len(adj[ci]) <= 3 and len(adj[ni]) <= 2 and r < 1.36:
            return True, False
        if len(adj[ci]) == 3 and len(adj[ni]) == 3 and r < 1.55 and any(int(z[w]) == 8 and len(adj[w]) == 1 and float(dist[ci, w]) < 1.32 for w in adj[ci]):
            return False, True
    return (zu > 1 and zv > 1 and du <= 3 and dv <= 3 and r < 0.88 * float(rc[u] + rc[v])), False


def _is_trivial_end(atom: int, other: int, z: np.ndarray, adj: tuple[tuple[int, ...], ...]) -> bool:
    """True for 3-fold symmetric terminal groups (-CH3, -NH3+, -CF3, -CCl3, -tBu)."""
    nbrs = [w for w in adj[atom] if w != other]
    if len(nbrs) != 3:
        return False
    if all(len(adj[w]) == 1 for w in nbrs) and len({int(z[w]) for w in nbrs}) == 1:
        return True
    return int(z[atom]) == 6 and all(int(z[w]) == 6 and len(adj[w]) == 4 and sum(1 for h in adj[w] if int(z[h]) == 1 and len(adj[h]) == 1) == 3 for w in nbrs)


def dihedral_rad(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Signed dihedral angle in radians in `[-pi, pi]`."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    nb1 = float(np.linalg.norm(b1))
    if nb1 < 1e-12:
        return 0.0
    b1u = b1 / nb1
    v, w = b0 - float(np.dot(b0, b1u)) * b1u, b2 - float(np.dot(b2, b1u)) * b1u
    return float(math.atan2(float(np.dot(np.cross(b1u, v), w)), float(np.dot(v, w))))


def _heavy_automorphisms(heavy: np.ndarray, adj: tuple[tuple[int, ...], ...], wl: np.ndarray, max_perms: int = 64) -> np.ndarray:
    """Enumerate color-preserving heavy-atom graph automorphisms (capped at `max_perms`)."""
    m = len(heavy)
    if m <= 1:
        return np.arange(m, dtype=np.int64)[None, :]
    loc = {int(g): i for i, g in enumerate(heavy.tolist())}
    h_adj = [frozenset(loc[nb] for nb in adj[int(g)] if nb in loc) for g in heavy.tolist()]
    cols = [int(wl[int(g)]) for g in heavy.tolist()]
    by_col: dict[int, list[int]] = {}
    for i, c in enumerate(cols):
        by_col.setdefault(c, []).append(i)
    if all(len(v) == 1 for v in by_col.values()):
        return np.arange(m, dtype=np.int64)[None, :]
    perm, inv, used, placed = [-1] * m, [-1] * m, [False] * m, set()
    for idxs in by_col.values():
        if len(idxs) == 1:
            i = idxs[0]; perm[i] = inv[i] = i; used[i] = True; placed.add(i)
    rem, order = {i for i in range(m) if perm[i] == -1}, []
    while rem:
        u = max(rem, key=lambda x: (sum(1 for w in h_adj[x] if w in placed), -len(by_col[cols[x]]), -x))
        order.append(u); rem.remove(u); placed.add(u)
    perms: list[list[int]] = []

    def _bt(d: int) -> None:
        if len(perms) >= max_perms:
            return
        if d == len(order):
            perms.append(perm.copy()); return
        u, un = order[d], h_adj[order[d]]
        for v in by_col[cols[u]]:
            if used[v]:
                continue
            vn = h_adj[v]
            if any(perm[w] != -1 and perm[w] not in vn for w in un) or any(inv[wi] != -1 and inv[wi] not in un for wi in vn):
                continue
            perm[u] = v; inv[v] = u; used[v] = True; _bt(d + 1); used[v] = False; inv[v] = -1; perm[u] = -1

    _bt(0)
    return np.asarray(perms or [list(range(m))], dtype=np.int64)


def build_mol_graph(atoms: Atoms) -> MolGraph:
    """Build covalent graph, rings, rotatable bonds, stereocenters, and heavy-atom symmetry group."""
    z, pos = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64), np.asarray(atoms.get_positions(), dtype=np.float64)
    n, rc = len(z), cov_radii(z)
    bonds, dist = detect_bonds(z, pos)
    adj_l: list[list[int]] = [[] for _ in range(n)]
    for u, v in bonds:
        adj_l[u].append(v); adj_l[v].append(u)
    adj = tuple(tuple(sorted(x)) for x in adj_l)
    seen, n_comp = [False] * n, 0
    for s in range(n):
        if not seen[s]:
            n_comp += 1
            for node in [s, *_bfs_collect(s, adj)]:
                seen[node] = True
    ring_bonds = _find_ring_bonds(n, bonds, adj)
    rings, flex_rings = _find_rings(adj, ring_bonds, pos)
    wl = _wl_classes(z, adj, ring_bonds)

    def _is_lin(i: int) -> bool:
        if len(adj[i]) != 2:
            return False
        v1, v2 = pos[adj[i][0]] - pos[i], pos[adj[i][1]] - pos[i]
        dn = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        return dn > 1e-12 and math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(v1, v2)) / dn)))) > 160.0

    rotatable, ez_bonds = [], []
    for u, v in bonds:
        if (u, v) in ring_bonds or len(adj[u]) < 2 or len(adj[v]) < 2 or _is_lin(u) or _is_lin(v):
            continue
        is_mult, is_amide = _classify_bond(u, v, z, rc, adj, dist)
        if is_mult:
            nu, nv = [w for w in adj[u] if w != v], [w for w in adj[v] if w != u]
            if (len(nu) == 1 or (len(nu) == 2 and wl[nu[0]] != wl[nu[1]])) and (len(nv) == 1 or (len(nv) == 2 and wl[nv[0]] != wl[nv[1]])):
                a, b = max(nu, key=lambda x: int(wl[x])), max(nv, key=lambda x: int(wl[x]))
                cphi = math.cos(dihedral_rad(pos[a], pos[u], pos[v], pos[b]))
                if abs(cphi) > 0.5:
                    ez_bonds.append((a, u, v, b, 1 if cphi > 0.0 else -1))
            continue
        if is_amide or _is_trivial_end(u, v, z, adj) or _is_trivial_end(v, u, z, adj):
            continue
        su, sv = _bfs_collect(u, adj, v), _bfs_collect(v, adj, u)
        rotatable.append((v, u, tuple(su)) if len(su) < len(sv) else (u, v, tuple(sv)))

    chiral = []
    for c in range(n):
        if len(adj[c]) == 4 and len({int(wl[w]) for w in adj[c]}) == 4:
            ord4 = tuple(sorted(adj[c], key=lambda w: int(wl[w])))
            svol = _tet_vol(pos, ord4)  # type: ignore[arg-type]
            if abs(svol) > 0.15:
                chiral.append((c, ord4, 1 if svol > 0.0 else -1))  # type: ignore[arg-type]

    heavy = np.nonzero(z > 1)[0].astype(np.int64)
    if len(heavy) < 3:
        heavy = np.arange(n, dtype=np.int64)
    bond_set, (iu, iv) = set(bonds), np.triu_indices(n, k=1)
    nb_m = np.array([(int(a), int(b)) not in bond_set for a, b in zip(iu.tolist(), iv.tolist())], dtype=bool)
    nb_i, nb_j = iu[nb_m], iv[nb_m]
    return MolGraph(
        z=z, r_cov=rc, bonds=bonds, adj=adj, n_components=n_comp, n_rings=max(0, len(bonds) - n + n_comp),
        ring_bonds=ring_bonds, rings=rings, flexible_rings=flex_rings, rotatable_bonds=tuple(rotatable),
        wl_classes=wl, chiral_centers=tuple(chiral), ez_bonds=tuple(ez_bonds), heavy_indices=heavy,
        heavy_perms=_heavy_automorphisms(heavy, adj, wl),
        nonbonded_pairs=(nb_i, nb_j, np.maximum(0.75 * (rc[nb_i] + rc[nb_j]), 0.80)),
        bond_ref_lengths=np.array([dist[u, v] for u, v in bonds], dtype=np.float64) if bonds else np.empty(0, dtype=np.float64),
    )


def same_topology(graph: MolGraph, pos: np.ndarray) -> bool:
    """Return True iff the covalent bond graph at `pos` matches `graph.bonds` identically."""
    return detect_bonds(graph.z, pos)[0] == graph.bonds


def same_stereo(graph: MolGraph, pos: np.ndarray) -> bool:
    """Return True iff every chiral center and E/Z double bond preserves its reference sign."""
    if any(_tet_vol(pos, nbrs) * s <= 0.10 for _, nbrs, s in graph.chiral_centers):
        return False
    return not any(math.cos(dihedral_rad(pos[a], pos[u], pos[v], pos[b])) * s <= 0.30 for a, u, v, b, s in graph.ez_bonds)


def symmetry_kabsch_rmsd(graph: MolGraph, pos_a: np.ndarray, pos_b: np.ndarray) -> float:
    """Proper-rotation (`det(R)=+1`) symmetry-aware heavy-atom Kabsch RMSD in Angstrom."""
    idx = graph.heavy_indices
    m = len(idx)
    if m <= 1:
        return 0.0
    pa = np.asarray(pos_a[idx], dtype=np.float64); pa0 = pa - pa.mean(axis=0, keepdims=True)
    pb = np.asarray(pos_b[idx], dtype=np.float64); pb0 = pb - pb.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(np.einsum("kmi,mj->kij", pa0[graph.heavy_perms], pb0))
    sign = np.where(np.linalg.det(np.matmul(vt.transpose(0, 2, 1), u.transpose(0, 2, 1))) < 0.0, -1.0, 1.0)
    msd = np.maximum(0.0, (float(np.sum(pa0 * pa0) + np.sum(pb0 * pb0)) - 2.0 * (s[:, 0] + s[:, 1] + sign * s[:, 2])) / float(m))
    return float(np.sqrt(float(np.min(msd))))


def rotate_about_axis(pos: np.ndarray, indices: tuple[int, ...] | list[int], origin: np.ndarray, axis: np.ndarray, angle_rad: float) -> None:
    """In-place Rodrigues rotation of `pos[indices]` around `(origin, axis)` by `angle_rad`."""
    n_ax = float(np.linalg.norm(axis))
    if not indices or n_ax < 1e-12:
        return
    k, c, s = axis / n_ax, math.cos(angle_rad), math.sin(angle_rad)
    idx = np.asarray(indices, dtype=np.int64)
    v = pos[idx] - origin
    pos[idx] = origin + v * c + np.cross(k, v) * s + np.outer(v @ k, k) * (1.0 - c)


def apply_ring_flap(pos: np.ndarray, ring: tuple[int, ...], adj: tuple[tuple[int, ...], ...], rng: np.random.Generator, *, angle_deg: float | None = None) -> bool:
    """Perturb a flexible ring by rotating a non-fused arc + exocyclic substituents around its hinge."""
    L = len(ring)
    if L < 5:
        return False
    ks, ring_set = ([2] if L == 5 else ([2, 3] if L <= 7 else list(range(2, min(5, L // 2 + 1))))), set(ring)
    for _ in range(8):
        i, k = int(rng.integers(0, L)), int(ks[int(rng.integers(0, len(ks)))])
        a, b = ring[i], ring[(i + k) % L]
        arc = {ring[(i + t) % L] for t in range(1, k)}
        other, visited, q, fused = ring_set - arc - {a, b}, set(arc), deque(arc), False
        while q and not fused:
            for w in adj[q.popleft()]:
                if w == a or w == b or w in visited:
                    continue
                if w in other:
                    fused = True; break
                visited.add(w); q.append(w)
        if not fused:
            ang = float(rng.uniform(35.0, 120.0) * (1.0 if rng.random() < 0.5 else -1.0)) if angle_deg is None else float(angle_deg)
            rotate_about_axis(pos, sorted(visited), pos[a].copy(), pos[b] - pos[a], math.radians(ang))
            return True
    return False


def relieve_steric_clashes(pos: np.ndarray, graph: MolGraph, *, max_iter: int = 30) -> np.ndarray:
    """Fast pure-NumPy repulsive push-apart for severe non-bonded clashes with 1-2 bond springs."""
    nb_i, nb_j, nb_min = graph.nonbonded_pairs
    if len(nb_i) == 0:
        return pos
    p = pos.copy()
    b_u = np.array([u for u, _ in graph.bonds], dtype=np.int64) if graph.bonds else np.empty(0, dtype=np.int64)
    b_v = np.array([v for _, v in graph.bonds], dtype=np.int64) if graph.bonds else np.empty(0, dtype=np.int64)
    for it in range(max_iter):
        dv = p[nb_i] - p[nb_j]; dist = np.sqrt(np.sum(dv * dv, axis=-1)); clash = dist < nb_min
        if not bool(np.any(clash)):
            break
        ci, cj, cdv, cd = nb_i[clash], nb_j[clash], dv[clash], dist[clash]
        tiny = cd < 1e-6
        if bool(np.any(tiny)):
            cdv[tiny] = np.array([1.0, 0.37 * ((it % 3) - 1), 0.23], dtype=np.float64); cd = np.sqrt(np.sum(cdv * cdv, axis=-1))
        push = (0.55 * (nb_min[clash] - cd) / np.maximum(cd, 1e-6))[:, None] * cdv
        disp = np.zeros_like(p); np.add.at(disp, ci, push); np.add.at(disp, cj, -push)
        if len(b_u) > 0:
            bdv = p[b_u] - p[b_v]; bd = np.maximum(np.sqrt(np.sum(bdv * bdv, axis=-1)), 1e-6)
            restore = (0.35 * (bd - graph.bond_ref_lengths) / bd)[:, None] * bdv
            np.add.at(disp, b_u, -restore); np.add.at(disp, b_v, restore)
        p += disp * np.minimum(1.0, 0.25 / np.maximum(np.sqrt(np.sum(disp * disp, axis=-1, keepdims=True)), 1e-12))
    return p

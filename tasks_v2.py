"""
Diagnostic v2 tasks targeting the specific capabilities where wave-space geometry
should diverge from point-based Transformers:
  - role_bind   (causal): non-commutative directed object-transfer tracking (A -> B != B -> A)
  - contradict  (causal): signed evidence cancellation (+A, -A cancel; late flips)
  - group_s3    (causal): non-abelian S_3 running composition (exact algebraic test for U(2))
  - graph2color (bidirectional): bipartite graph 2-coloring from pinned seed (tests K-step settling)

Every task returns (x, y, mask, vocab_size).
"""

from __future__ import annotations

import itertools
import torch


# ---------------------------------------------------------------------------
# 1. role_bind — Non-commutative multi-hop role-filler transfer (causal)
# ---------------------------------------------------------------------------

def make_role_bind_batch(
    batch_size: int,
    seq_len: int,
    device: torch.device,
    n_entities: int = 6,
    n_items: int = 2,
):
    """
    Causal non-commutative transfer tracking:
      Vocab layout:
        0 .. n_entities-1                  : entity tokens (Alice, Bob, ...)
        n_entities .. n_entities+n_items-1 : item tokens (key, ring, ...)
        n_entities+n_items                 : TRANSFER marker ('>')
        n_entities+n_items+1               : QUERY marker ('?')
        n_entities+n_items+2               : PAD
      Initial bindings: for each item r, [r, holder_r]
      Then transfer triples: [>, src, dst, item] -> ONLY moves item if holder[item] == src!
        (Notice '>' is directed: src -> dst != dst -> src!)
      Final query pairs: [?, item] -> predict current holder[item] (in 0..n_entities-1).
    """
    mark_tx = n_entities + n_items
    mark_q = mark_tx + 1
    pad = mark_q + 1
    vocab_size = pad + 1

    init_len = 2 * n_items
    q_len = 2 * n_items
    n_tx = (seq_len - init_len - q_len) // 4
    assert n_tx >= 1, f"seq_len={seq_len} too short for n_items={n_items}"

    x = torch.full((batch_size, seq_len), pad, dtype=torch.long, device=device)
    y = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
    mask = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)

    for b in range(batch_size):
        holders = torch.randint(0, n_entities, (n_items,), device=device).tolist()
        pos = 0
        for r in range(n_items):
            x[b, pos] = n_entities + r
            x[b, pos + 1] = holders[r]
            pos += 2

        for _ in range(n_tx):
            r = int(torch.randint(0, n_items, (1,), device=device).item())
            # 60% active transfer from true holder, 40% distractor / reversed edge!
            if torch.rand(1, device=device).item() < 0.6:
                src = holders[r]
                dst = (src + int(torch.randint(1, n_entities, (1,), device=device).item())) % n_entities
                holders[r] = dst
            else:
                # Explicitly bias toward reversed transfers (dst=holder, src!=holder) to punish commutative models
                dst = holders[r]
                src = (dst + int(torch.randint(1, n_entities, (1,), device=device).item())) % n_entities
            x[b, pos] = mark_tx
            x[b, pos + 1] = src
            x[b, pos + 2] = dst
            x[b, pos + 3] = n_entities + r
            pos += 4

        q_start = seq_len - q_len
        order = torch.randperm(n_items, device=device).tolist()
        for idx_i, r in enumerate(order):
            qp = q_start + 2 * idx_i
            x[b, qp] = mark_q
            x[b, qp + 1] = n_entities + r
            y[b, qp + 1] = holders[r]
            mask[b, qp + 1] = True

    return x, y, mask, vocab_size


# ---------------------------------------------------------------------------
# 2. contradict — Signed evidence cancellation & late flips (causal)
# ---------------------------------------------------------------------------

def make_contradict_batch(
    batch_size: int,
    seq_len: int,
    device: torch.device,
    n_classes: int = 4,
):
    """
    Causal signed evidence cancellation:
      Vocab:
        0 .. n_classes-1               : '+h' (positive evidence for class h)
        n_classes .. 2*n_classes-1     : '-h' (negating/cancelling evidence for class h)
        2*n_classes                    : QUERY token ('?')
      Rule: score[h] = (# '+h') - (# '-h').
      Construction injects paired cancellations (+h later cancelled by -h) so the
      raw count of '+h' tokens is MISLEADING — models MUST cancel opposite signs!
      Predict argmax_h score[h] at the final QUERY position (no ties allowed).
    """
    q_tok = 2 * n_classes
    vocab_size = q_tok + 1
    body_len = seq_len - 1
    assert body_len >= 6

    x = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
    y = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
    mask = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)

    for b in range(batch_size):
        scores = [0] * n_classes
        winner = int(torch.randint(0, n_classes, (1,), device=device).item())
        decoy = (winner + int(torch.randint(1, n_classes, (1,), device=device).item())) % n_classes

        events: list[int] = []
        # Inject heavy decoy cancellation pairs (+decoy ... -decoy) so raw +count picks decoy!
        n_pairs = max(2, body_len // 6)
        for _ in range(n_pairs):
            events.append(decoy)                # +decoy
            events.append(n_classes + decoy)    # -decoy (cancels!)
        # Remaining slots: random signed events
        rem = body_len - len(events)
        for _ in range(max(0, rem - 3)):
            c = int(torch.randint(0, n_classes, (1,), device=device).item())
            sign = 0 if torch.rand(1, device=device).item() < 0.5 else 1
            events.append(c + sign * n_classes)

        # Shuffle early events, then append late clues that ensure unique winner
        perm = torch.randperm(len(events), device=device).tolist()
        events = [events[i] for i in perm]
        for tok in events:
            if tok < n_classes:
                scores[tok] += 1
            else:
                scores[tok - n_classes] -= 1

        # Pad / push winner strictly ahead at the end (late clue flip!)
        while len(events) < body_len:
            best_other = max(scores[i] for i in range(n_classes) if i != winner)
            if scores[winner] <= best_other:
                events.append(winner)
                scores[winner] += 1
            else:
                c = int(torch.randint(0, n_classes, (1,), device=device).item())
                if c != winner and scores[c] + 1 < scores[winner]:
                    events.append(c)
                    scores[c] += 1
                else:
                    events.append(n_classes + decoy)
                    scores[decoy] -= 1

        x[b, :body_len] = torch.tensor(events[:body_len], dtype=torch.long, device=device)
        x[b, -1] = q_tok
        # Recompute exact argmax from final placed tokens (safe against any truncation)
        final_scores = torch.zeros(n_classes, dtype=torch.long, device=device)
        for t in range(body_len):
            tok = int(x[b, t].item())
            if tok < n_classes:
                final_scores[tok] += 1
            else:
                final_scores[tok - n_classes] -= 1
        y[b, -1] = int(final_scores.argmax().item())
        mask[b, -1] = True

    return x, y, mask, vocab_size


# ---------------------------------------------------------------------------
# 3. group_s3 — Non-abelian S_3 running composition (causal)
# ---------------------------------------------------------------------------

_S3_PERMS = list(itertools.permutations(range(3)))
_S3_INDEX = {p: i for i, p in enumerate(_S3_PERMS)}
_S3_TABLE = torch.tensor(
    [
        [_S3_INDEX[tuple(a[b[k]] for k in range(3))] for b in _S3_PERMS]
        for a in _S3_PERMS
    ],
    dtype=torch.long,
)


def make_group_s3_batch(batch_size: int, seq_len: int, device: torch.device):
    """Input: S_3 elements in {0..5}. Target: running non-abelian product g_0 * ... * g_t."""
    table = _S3_TABLE.to(device)
    x = torch.randint(0, 6, (batch_size, seq_len), device=device)
    ys = []
    cur = torch.zeros(batch_size, dtype=torch.long, device=device)
    for t in range(seq_len):
        cur = table[cur, x[:, t]]
        ys.append(cur)
    y = torch.stack(ys, dim=1)
    mask = torch.ones_like(y, dtype=torch.bool)
    return x, y, mask, 6


# ---------------------------------------------------------------------------
# 4. graph2color — Bipartite 2-coloring from pinned seed (bidirectional, K-scaling)
# ---------------------------------------------------------------------------

def make_graph2color_batch(
    batch_size: int,
    seq_len: int,
    device: torch.device,
    n_nodes: int = 8,
):
    """
    Bidirectional constraint-propagation task (ideal for AKOrN / looped-Transformer K-scaling):
      Generates a connected random path-plus-extra-edges bipartite graph on n_nodes vertices.
      Pin node 0 to color 0 or 1; predict color {0, 1} of all nodes 1..n_nodes-1.
      Token layout (fixed length = seq_len):
        [0..n_nodes-1]     : node header slots (token 0 = PIN_0 or PIN_1; tokens 1..n_nodes-1 = NODE_i)
        [n_nodes]          : SEP
        [n_nodes+1 .. end] : pairs (u, v) representing undirected edge u--v (padded with PAD)
    Harder eval graphs: increase n_nodes (and/or use longer chain paths so hop distance > K_train!).
    """
    id_base = 0
    pin0 = n_nodes
    pin1 = n_nodes + 1
    sep = n_nodes + 2
    pad = n_nodes + 3
    vocab_size = pad + 1

    edge_slots = (seq_len - n_nodes - 1) // 2
    assert edge_slots >= n_nodes - 1, f"seq_len={seq_len} too short for tree on {n_nodes} nodes"

    x = torch.full((batch_size, seq_len), pad, dtype=torch.long, device=device)
    y = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
    mask = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)

    for b in range(batch_size):
        # Random vertex ordering creates a random Hamiltonian path (deep diameter!)
        order = torch.randperm(n_nodes, device=device).tolist()
        colors = [0] * n_nodes
        start_col = int(torch.randint(0, 2, (1,), device=device).item())
        for idx_pos, node in enumerate(order):
            colors[node] = (start_col + idx_pos) % 2

        # Backbone edges along the random path (guarantees connectivity & high hop count)
        edges = [(order[i], order[i + 1]) for i in range(n_nodes - 1)]
        seen = {tuple(sorted(e)) for e in edges}

        # Add a few extra bipartite chord edges (opposite colors only!)
        n_extra = min(edge_slots - len(edges), max(1, n_nodes // 3))
        candidates = [
            (u, v)
            for u in range(n_nodes)
            for v in range(u + 1, n_nodes)
            if colors[u] != colors[v] and (u, v) not in seen
        ]
        if candidates and n_extra > 0:
            c_perm = torch.randperm(len(candidates), device=device).tolist()[:n_extra]
            edges.extend(candidates[i] for i in c_perm)

        # Shuffle edges so models can't read positionally along the path
        e_perm = torch.randperm(len(edges), device=device).tolist()
        edges = [edges[i] for i in e_perm]

        # Node slots
        for i in range(n_nodes):
            x[b, i] = (pin0 if colors[i] == 0 else pin1) if i == 0 else (id_base + i)
            if i != 0:
                y[b, i] = colors[i]
                mask[b, i] = True
        x[b, n_nodes] = sep
        pos = n_nodes + 1
        for u, v in edges:
            # Randomly orient undirected edge
            if torch.rand(1, device=device).item() < 0.5:
                u, v = v, u
            x[b, pos] = id_base + u
            x[b, pos + 1] = id_base + v
            pos += 2

    return x, y, mask, vocab_size


TASKS_V2 = {
    "role_bind": (make_role_bind_batch, 52, True, 2),       # default L=52, causal, chance 1/6=16.7%
    "contradict": (make_contradict_batch, 33, True, 4),     # default L=33, causal, chance 25%
    "group_s3": (make_group_s3_batch, 32, True, 6),         # default L=32, causal, chance 16.7%
    "graph2color": (make_graph2color_batch, 33, False, 2),  # default L=33 (8 nodes, <=12 edges), bidirectional
}


def make_fixed_dataset(maker, n_samples: int, seq_len: int, device: torch.device, seed: int):
    """Pre-generates a fixed dataset of n_samples for sample-efficiency experiments."""
    torch.manual_seed(seed)
    x, y, mask, vocab_size = maker(n_samples, seq_len, device)
    return x, y, mask, vocab_size


__all__ = [
    "TASKS_V2",
    "make_role_bind_batch",
    "make_contradict_batch",
    "make_group_s3_batch",
    "make_graph2color_batch",
    "make_fixed_dataset",
]

"""
graph.py -- which cell can send a message to which.
"""

import networkx as nx
import torch


# ----------------------------------------------------------------------
# The graph (a networkx graph, turned into tensors)
# ----------------------------------------------------------------------

def make_lattice(grid):
    """A torus: each node is linked to its 8 neighbours (wrapping around)."""
    graph = nx.Graph()
    for i in range(grid):
        for j in range(grid):
            for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):  # each edge once
                graph.add_edge((i, j), ((i + di) % grid, (j + dj) % grid))
    return graph


def wrap(distance, grid):
    """Shortest signed distance on a circle of `grid` positions."""
    return (distance + grid // 2) % grid - grid // 2


class Graph:
    """Any networkx graph with (i, j) nodes (row i, column j), as tensors.
    Every edge becomes two messages, one each way.

      src, dst  per message: index of the sending / receiving node
    """

    def __init__(self, nx_graph, grid, device):
        self.grid = grid
        self.device = device
        self.nodes = sorted(nx_graph.nodes)  # row-major, so reshape works
        self.index = {node: k for k, node in enumerate(self.nodes)}
        src, dst = [], []
        for u, v in nx_graph.edges:
            for sender, receiver in ((u, v), (v, u)):
                src.append(self.index[sender])
                dst.append(self.index[receiver])
        self.src = torch.tensor(src, device=device)
        self.dst = torch.tensor(dst, device=device)
        self.num_nodes = len(self.nodes)

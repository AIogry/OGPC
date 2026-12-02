"""Choose exact graph commands for the complete frozen policy."""
import math


class ExactGraphController:
    def __init__(self, graph, lookahead=4.):
        if isinstance(lookahead,bool) or not math.isfinite(lookahead) or lookahead <= 0:
            raise ValueError('Graph lookahead must be finite and positive')
        self.graph = graph
        self.lookahead = lookahead

    def commands(self, states, goals):
        return self.graph.commands(states, goals, lookahead=self.lookahead)

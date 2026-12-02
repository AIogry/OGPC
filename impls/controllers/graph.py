"""Choose exact graph commands for the complete frozen policy."""


class ExactGraphController:
    def __init__(self, graph, lookahead=4.):
        if lookahead <= 0:
            raise ValueError('Graph lookahead must be positive')
        self.graph = graph
        self.lookahead = lookahead

    def commands(self, states, goals):
        return self.graph.commands(states, goals, lookahead=self.lookahead)

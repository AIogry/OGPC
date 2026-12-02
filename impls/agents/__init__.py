"""Resolve algorithms without importing an unrelated baseline implementation."""

from collections.abc import Mapping
from importlib import import_module


class _AgentRegistry(Mapping):
    _entries = {
        "coghp": ("impls.agents.coghp", "CoGHPAgent"),
        "gcbc": ("impls.agents.gcbc", "GCBCAgent"),
        "gcivl": ("impls.agents.gcivl", "GCIVLAgent"),
        "gciql": ("impls.agents.gciql", "GCIQLAgent"),
        "hiql": ("impls.agents.hiql", "HIQLAgent"),
        "crl": ("impls.agents.crl", "CRLAgent"),
        "qrl": ("impls.agents.qrl", "QRLAgent"),
        "ota": ("impls.agents.ota", "OTAAgent"),
        "mqe": ("impls.agents.mqe", "MQEAgent"),
        "sac": ("impls.agents.sac", "SACAgent"),
        "navigation": ("impls.legacy.agents.navigation", "NavigationAgent"),
        "hrm_action_coghp": ("impls.legacy.agents.navigation", "NavigationAgent"),
        "navigation_coghp": ("impls.legacy.agents.navigation", "NavigationAgent"),
    }

    def __getitem__(self, name):
        module, cls = self._entries[name]
        return getattr(import_module(module), cls)

    def __iter__(self):
        return iter(self._entries)

    def __len__(self):
        return len(self._entries)


agents = _AgentRegistry()

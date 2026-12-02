"""Registrations for the historical navigation research entry point."""
from collections.abc import Mapping
from importlib import import_module

class AgentRegistry(Mapping):
    entries = {
        'coghp': ('impls.legacy.agents.coghp', 'CoGHPAgent'),
        'navigation': ('impls.legacy.agents.navigation', 'NavigationAgent'),
        'hrm_action_coghp': ('impls.legacy.agents.navigation', 'NavigationAgent'),
        'navigation_coghp': ('impls.legacy.agents.navigation', 'NavigationAgent'),
    }

    def __getitem__(self, name):
        module, cls = self.entries[name]
        return getattr(import_module(module), cls)

    def __iter__(self):
        return iter(self.entries)

    def __len__(self):
        return len(self.entries)

agents = AgentRegistry()

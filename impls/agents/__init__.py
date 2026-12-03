"""Resolve algorithms without importing an unrelated baseline implementation."""

from collections.abc import Mapping
from importlib import import_module


# One training catalogue: configuration, construction and audits derive from it.
# Entries are metadata only, so command preview does not import JAX or create agents.
BASELINES = {
    'gcbc': ('impls.agents.gcbc', 'GCBCAgent', 'GCDataset'),
    'gciql': ('impls.agents.gciql', 'GCIQLAgent', 'GCDataset'),
    'gcivl': ('impls.agents.gcivl', 'GCIVLAgent', 'GCDataset'),
    'hiql': ('impls.agents.hiql', 'HIQLAgent', 'HGCDataset'),
    'crl': ('impls.agents.crl', 'CRLAgent', 'GCDataset'),
    'qrl': ('impls.agents.qrl', 'QRLAgent', 'GCDataset'),
    'ota': ('impls.agents.ota', 'OTAAgent', 'OTAHGCDataset'),
    'coghp': ('impls.agents.coghp', 'CoGHPAgent', 'MultiHGCDataset'),
    'mqe': ('impls.agents.mqe', 'MQEAgent', 'MQEGCDataset'),
}


def baseline_methods():
    return tuple(BASELINES)


def training_binding(method, config):
    from impls.data import SAMPLERS
    if method not in BASELINES:raise ValueError(f'Unregistered baseline: {method}')
    module,cls,sampler=BASELINES[method]
    if config.get('agent_name')!=method or config.get('dataset_class')!=sampler:
        raise ValueError(f'Algorithm/sampler binding differs for {method}: expected {sampler}')
    if sampler not in SAMPLERS:raise ValueError(f'Unregistered sampler: {sampler}')
    return dict(agent_module=module,agent_class=cls,dataset_class=sampler,
                sampler_module=SAMPLERS[sampler][0],sampler_class=SAMPLERS[sampler][1])


class _AgentRegistry(Mapping):
    _extra = {
        'sac': ('impls.agents.sac','SACAgent'),
        'navigation': ('impls.legacy.agents.navigation','NavigationAgent'),
        'hrm_action_coghp': ('impls.legacy.agents.navigation','NavigationAgent'),
        'navigation_coghp': ('impls.legacy.agents.navigation','NavigationAgent'),
    }

    def __getitem__(self, name):
        module, cls = BASELINES[name][:2] if name in BASELINES else self._extra[name]
        return getattr(import_module(module), cls)

    def __iter__(self):
        return iter((*BASELINES,*self._extra))

    def __len__(self):
        return len(BASELINES)+len(self._extra)


agents = _AgentRegistry()

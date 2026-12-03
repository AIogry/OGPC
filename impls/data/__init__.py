"""Offline records and goal-conditioned sampling, resolved without eager imports."""
from importlib import import_module

SAMPLERS = {
    'GCDataset': ('impls.data.datasets','GCDataset'),
    'HGCDataset': ('impls.data.datasets','HGCDataset'),
    'MultiHGCDataset': ('impls.data.coghp','MultiHGCDataset'),
    'OTAHGCDataset': ('impls.data.ota','OTAHGCDataset'),
    'MQEGCDataset': ('impls.data.mqe','MQEGCDataset'),
}


def dataset_type(name):
    if name not in SAMPLERS:raise ValueError(f'Unregistered sampler: {name}')
    module,cls=SAMPLERS[name]
    return getattr(import_module(module),cls)

"""Verify the reviewed relocation of baseline numerical implementations."""
import ast
import hashlib
import json
from pathlib import Path

from impls.runtime.sources import ogpc_root


def numerical_tree(source):
    """Ignore package import locations while preserving executable expressions."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            node.module = node.module.rsplit('.', 1)[-1]
            # These established modules received responsibility-based names.
            node.module = {'baseline': 'networks', 'coghp': 'coghp_network',
                           'mqe': 'mqe_networks', 'train_state': 'flax_utils',
                           'checkpoints': 'experiment_utils'}.get(node.module, node.module)
    return ast.dump(tree, include_attributes=False)


def verify_baseline_migration():
    root = ogpc_root()
    manifest = root / 'experiment_records/graph_source_layout.json'
    records = json.loads(manifest.read_text())['mappings']
    for record in records:
        original, relocated = root / record['source'], root / record['path']
        if (hashlib.sha256(original.read_bytes()).hexdigest() != record['source_sha256']
                or hashlib.sha256(relocated.read_bytes()).hexdigest() != record['sha256']):
            raise ValueError(f'Baseline source differs from reviewed migration: {relocated}')
        if numerical_tree(original.read_text()) != numerical_tree(relocated.read_text()):
            raise ValueError(f'Baseline executable expressions changed: {relocated}')
    return hashlib.sha256(manifest.read_bytes()).hexdigest()

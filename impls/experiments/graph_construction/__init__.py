"""Construct a two-port subtrajectory graph with XY discrete Fréchet costs."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from impls.data.episodes import STITCH_OBSERVATION_DIMS, load_stitch_observations, sample_episodes
from impls.graphs.subtrajectory_clustering.clusters import cluster
from impls.graphs.subtrajectory_graph import build_graph
from impls.metrics import xy
from impls.runtime.artifacts import read, sha, write


ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / 'configs/graph_construction/giant_stitch_subtrajectory_xy.json'
SOURCES = (
    'scripts/ogpc.py',
    'configs/graph_construction/giant_stitch_subtrajectory_xy.json',
    'impls/data/episodes.py',
    'impls/experiments/graph_construction/__init__.py',
    'impls/graphs/subtrajectory_clustering/clusters.py',
    'impls/graphs/subtrajectory_graph.py',
    'impls/metrics/xy.py',
    'impls/runtime/artifacts.py',
)


def resolve(path):
    config = read(path)
    if not isinstance(config, dict) or config.keys() != read(DEFAULT).keys():
        raise ValueError('Unexpected or missing fields in the graph construction configuration')
    for name in ('schema_version', 'seed', 'episodes', 'frame_stride', 'anchor_every', 'max_centers', 'min_support'):
        value = config[name]
        if type(value) is not int or value < (0 if name == 'seed' else 1):
            raise ValueError(f'Invalid integer {name}')
    if config['schema_version'] != 2 or config['frame_stride'] != 1:
        raise ValueError('Graph construction requires schema version 2 and uses every original frame')
    if not 2 <= config['min_support'] <= config['episodes']:
        raise ValueError('Support must count at least two distinct sampled episodes')

    def positive(value):
        return type(value) in (int, float) and math.isfinite(value) and value > 0

    lengths = config['lengths_m']
    if not isinstance(lengths, list) or not lengths or not all(map(positive, lengths)) or lengths != sorted(set(lengths)):
        raise ValueError('lengths_m must be a strictly increasing list of positive values in metres')
    for name in ('xy_threshold_m', 'min_member_m', 'join_radius_m'):
        if not positive(config[name]):
            raise ValueError(f'{name} must be positive and finite')
    return config


def run(dataset, body, config, output):
    if output.exists():
        raise FileExistsError(f'Graph output already exists at {output}; use a new run root')
    source = {name: (ROOT / name).read_bytes() for name in SOURCES}
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True, check=False)
    dataset_size = dataset.stat().st_size
    dataset_sha = sha(dataset)
    observations, starts, ends = load_stitch_observations(dataset, body)
    episodes = sample_episodes(starts, ends, config)
    positions = np.asarray(observations[:, :2], dtype=np.float64)
    threshold = config['xy_threshold_m']
    centers, (maximal_clusters,) = cluster(positions, episodes, config, xy.row_cost(positions), [threshold])
    graph = build_graph(observations, episodes, maximal_clusters, config['join_radius_m'])
    if sha(dataset) != dataset_sha:
        raise ValueError(f'Training archive changed during graph construction: {dataset}')

    graph['xy_threshold_m'] = threshold
    graph['episodes'] = [dict(episode=episode, first_row=int(rows[0]), last_row=int(rows[-1]))
                         for episode, rows in episodes.items()]
    summary = dict(sampled_episodes=len(episodes), sampled_frames=sum(map(len, episodes.values())),
                   candidate_centers=len(centers), maximal_clusters=len(graph['clusters']), ports=len(graph['nodes']),
                   recorded_edges=len(graph['clusters']), candidate_joins=len(graph['edges']) - len(graph['clusters']))
    graph['summary'] = summary

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.graph-') as temporary:
        staging = Path(temporary) / 'result'
        source_files = {}
        for name, original in source.items():
            destination = staging / 'source' / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(original)
            source_files[name] = sha(destination)
        write(staging / 'request.json', dict(
            study_kind='graph_construction', body=body, metric='xy', configuration=config,
            dataset=dict(path=str(dataset), bytes=dataset_size, sha256=dataset_sha),
            source=dict(commit=commit.stdout.strip() if commit.returncode == 0 else None, files=source_files),
        ))
        write(staging / 'graph.json', graph)
        findings = [
            '# XY 子轨迹建图', '', f'数据集 `{dataset.name}`。逐原始帧匹配，XY 容差 {threshold:g} 米。', '',
            '| 工程计数 | 数量 |', '| --- | ---: |',
            f'| 采样 episode | {summary["sampled_episodes"]} |',
            f'| 采样原始帧 | {summary["sampled_frames"]} |',
            f'| 候选中心 | {summary["candidate_centers"]} |',
            f'| 极大簇 | {summary["maximal_clusters"]} |',
            f'| 端口 | {summary["ports"]} |',
            f'| 有向实录边 | {summary["recorded_edges"]} |',
            f'| 待验证接缝 | {summary["candidate_joins"]} |', '',
            '接缝距离以米计。候选接缝待执行验证。', '',
            '[图与实录引用](graph.json) · [配置与来源](request.json)', '',
        ]
        (staging / 'FINDINGS.md').write_text('\n'.join(findings), encoding='utf-8')
        staging.rename(output)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(prog='ogpc.py graph-construction', description=__doc__)
    parser.add_argument('action', choices=('check', 'run'))
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--body', choices=STITCH_OBSERVATION_DIMS)
    parser.add_argument('--datasets', type=Path, default=os.environ.get('OGBENCH_DATASET_DIR'))
    parser.add_argument('--root', type=Path)
    args = parser.parse_args(argv)
    config = resolve(args.config)
    if args.action == 'check':
        print(json.dumps(config, indent=2))
        return
    if args.body is None or args.datasets is None or args.root is None:
        parser.error('run requires --body, --root and --datasets (or OGBENCH_DATASET_DIR)')
    dataset = (args.datasets / f'{args.body}maze-giant-stitch-v0.npz').resolve()
    if not dataset.is_file():
        parser.error(f'Training archive not found: {dataset}')
    output = args.root.resolve() / args.body
    summary = run(dataset, args.body, config, output)
    print(json.dumps(dict(output=str(output), **summary)))

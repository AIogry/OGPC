#!/usr/bin/env python3
"""OGPC: project-scoped entry point. The complete historical CLI remains in navigation.py."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = (
    'review-plan', 'study', 'research-report', 'actor-value-study',
    'actor-weight-isolation', 'planner-value-study', 'supervision-decomposition',
    'stitch-action', 'point-ant-action', 'segment-recurrence', 'ant-stitch-handoff',
    'dynamics-prediction', 'ant-local-policy-range', 'local-metric-study',
    'subtrajectory-clustering', 'iqe-subtrajectory-clustering',
    'iqe-training', 'iqe_training', 'graph-construction', 'iqe-port-graph',
    'iqe-port-eval', 'iqe-seam-probe', 'metric-test', 'preprocess-audit', 'pre-test',
)


def main():
    parser = argparse.ArgumentParser(
        description="OGPC — Offline graph construction for frozen-policy test-time control",
        epilog="Graph research: review-plan, study, graph-construction, segment-recurrence, "
               "ant-stitch-handoff, ant-local-policy-range. "
               "Other commands restore the historical research workflows.")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command == 'pre-test':
        sys.path.insert(0, str(ROOT))
        from impls.experiments.pre_test.run import main as pre_test
        return pre_test(args.arguments)
    if args.command == 'study':
        sys.path.insert(0, str(ROOT))
        from impls.experiments.study import cli
        return cli(args.arguments)
    if args.command == 'local-metric-study':
        sys.path.insert(0, str(ROOT))
        from impls.experiments.local_metric.study import main as local_metric_study
        return local_metric_study(args.arguments)
    if args.command == 'metric-test':
        sys.path.insert(0, str(ROOT))
        from impls.experiments.metric_test.run import main as metric_test
        return metric_test(args.arguments)
    if args.command == 'preprocess-audit':
        sys.path.insert(0, str(ROOT))
        from impls.experiments.trajectory_audit.preprocess_run import main as preprocess_audit
        return preprocess_audit(args.arguments)
    if args.command == 'iqe-subtrajectory-clustering':
        sys.path.insert(0, str(ROOT))
        from impls.experiments.subtrajectory_clustering.run_iqe_clustering import main as iqe_clustering
        return iqe_clustering(args.arguments)
    if args.command == 'subtrajectory-clustering':
        sys.path.insert(0, str(ROOT))
        from impls.experiments.subtrajectory_clustering import main as subtrajectory_clustering
        return subtrajectory_clustering(args.arguments)
    if args.command in ('iqe-training', 'iqe_training'):
        sys.path.insert(0, str(ROOT))
        from impls.experiments.iqe_training.study import main as iqe_training
        return iqe_training(args.arguments)
    if args.command == 'iqe-port-graph':
        sys.path.insert(0, str(ROOT))
        from impls.experiments.graph_construction.iqe_port_graph import main as iqe_port_graph
        return iqe_port_graph(args.arguments)
    if args.command == 'iqe-port-eval':
        sys.path.insert(0, str(ROOT))
        from impls.experiments.navigation.iqe_port_eval import main as iqe_port_eval
        return iqe_port_eval(args.arguments)
    if args.command == 'iqe-seam-probe':
        sys.path.insert(0, str(ROOT))
        from impls.experiments.graph_construction.seam_pruning_probe import main as seam_probe
        return seam_probe(args.arguments)
    if args.command == 'graph-construction':
        sys.path.insert(0, str(ROOT))
        from impls.experiments.graph_construction import main as graph_construction
        return graph_construction(args.arguments)
    if args.command == 'ant-local-policy-range':
        sys.path.insert(0, str(ROOT))
        from impls.experiments.local_control.policy_range import main as ant_local_policy_range
        return ant_local_policy_range(args.arguments)
    if args.command == 'dynamics-prediction':
        sys.path.insert(0, str(ROOT))
        from impls.legacy.experiments.dynamics_prediction import main as dynamics_prediction
        return dynamics_prediction(args.arguments)
    if args.command == 'ant-stitch-handoff':
        sys.path.insert(0, str(ROOT))
        from impls.experiments.handoff.handoff import main as ant_stitch_handoff
        return ant_stitch_handoff(args.arguments)
    if args.command == 'segment-recurrence':
        sys.path.insert(0, str(ROOT))
        from impls.experiments.recurrence import main as segment_recurrence
        return segment_recurrence(args.arguments)
    if args.command == 'point-ant-action':
        sys.path.insert(0, str(ROOT))
        from impls.legacy.experiments.point_ant_action import main as point_ant_action
        return point_ant_action(args.arguments)
    if args.command == 'review-plan':
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(ROOT))
        from impls.experiments.review_plan import main as review_plan
        return review_plan(args.arguments)
    os.chdir(ROOT)  # Legacy study output paths are relative to the checkout.
    os.execv(sys.executable, [sys.executable, str(ROOT / "scripts/legacy/navigation/navigation.py"), args.command, *args.arguments])

if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""OGPC: project-scoped entry point. The complete historical CLI remains in navigation.py."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = ('review-plan', 'study', 'research-report', 'actor-value-study', 'actor-weight-isolation', 'planner-value-study', 'supervision-decomposition', 'stitch-action', 'point-ant-action', 'segment-recurrence', 'ant-stitch-handoff', 'dynamics-prediction', 'ant-local-policy-range', 'local-metric-study', 'subtrajectory-clustering', 'iqe_training')

def main():
    parser = argparse.ArgumentParser(
        description="OGPC — Offline graph construction for frozen-policy test-time control",
        epilog="Graph research: review-plan, study, segment-recurrence, "
               "ant-stitch-handoff, ant-local-policy-range. "
               "Other commands restore the historical research workflows.")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command == 'study':
        sys.path.insert(0, str(ROOT))
        from impls.experiments.study import cli
        return cli(args.arguments)
    if args.command == 'local-metric-study':
        sys.path.insert(0, str(ROOT))
        from impls.experiments.local_metric.study import main as local_metric_study
        return local_metric_study(args.arguments)
    if args.command == 'subtrajectory-clustering':
        sys.path.insert(0, str(ROOT))
        from impls.experiments.subtrajectory_clustering import main as subtrajectory_clustering
        return subtrajectory_clustering(args.arguments)
    if args.command == 'iqe_training':
        sys.path.insert(0, str(ROOT))
        from impls.experiments.iqe_training.study import main as iqe_training
        return iqe_training(args.arguments)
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

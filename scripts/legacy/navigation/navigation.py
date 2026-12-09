#!/usr/bin/env python3
"""Unified entry point for full-state goal-planning research workflows."""
import argparse
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / 'impls'), str(ROOT)]

# Keep dispatch lightweight: listing commands/configuration never imports JAX.
COMMANDS = {
    'stitch-action': ('impls.legacy.experiments.stitch_action', 'Run the PointMaze-Giant-Stitch action distillation study.'),
    'supervision-decomposition': ('impls.legacy.experiments.supervision_decomposition', 'Run the registered Round4 supervision decomposition and conditional extensions.'),
    'audit-goal-boundaries': ('impls.legacy.experiments.baseline_boundary_audit', 'Resolve recorded goal-boundary precision cases by simulator replay.'),
    'audit-value-interface': ('impls.legacy.experiments.baseline_interface_audit', 'Audit behavior changes through a shared goal encoder without training.'),
    'audit-research-completion': ('impls.legacy.experiments.baseline_completion_audit', 'Audit registered research coverage and remaining experimental gates.'),
    'verify-research-traces': ('impls.legacy.experiments.baseline_trace_verify', 'Verify a declared cohort of saved trajectories and checkpoints.'),
    'audit-baseline-replay': ('impls.legacy.experiments.baseline_replay_study', 'Recompute policy actions and replay saved simulator traces.'),
    'verify-research-inputs': ('impls.legacy.experiments.baseline_input_audit', 'Verify original code, datasets, checkpoints and runtime versions.'),
    'planner-value-study': ('impls.legacy.experiments.planner_value_study', 'Run the bounded planner-supervision/value-weight control.'),
    'actor-weight-isolation': ('impls.legacy.experiments.baseline_weight_isolation_study', 'Run the bounded single-head advantage-weight controls.'),
    'audit-actor-weights': ('impls.legacy.experiments.baseline_weight_study', 'Audit hierarchical actor weights and gradients without training.'),
    'research-report': ('impls.legacy.experiments.baseline_research_report', 'Build the portable offline-GCRL evidence dossier.'),
    'actor-value-study': ('impls.legacy.experiments.baseline_actor_value_study', 'Run the controlled RL actor/value study on GPU1.'),
    'baseline-mechanism': ('impls.legacy.experiments.baseline_study', 'Run the historical baseline mechanism and repair study.'),
    'train': ('impls.legacy.experiments.train', 'Train or resume the independent low, value and proposal learners.'),
    'train-seeds': ('impls.legacy.experiments.parallel', 'Run the registered two-seed training campaign.'),
    'compare': ('impls.legacy.experiments.compare', 'Continue HRM and matched MLP proposals on identical batches.'),
    'evaluate': ('impls.legacy.experiments.evaluate', 'Evaluate the base checkpoints and calibrate candidate selection.'),
    'evaluate-comparison': ('impls.legacy.experiments.evaluate_comparison', 'Evaluate or report a synchronized HRM/MLP comparison.'),
    'replanning': ('impls.legacy.experiments.replanning', 'Run the registered periodic replanning/Q study.'),
    'validate-values': ('impls.legacy.experiments.validate_values', 'Continue and diagnose the independent high-value critic.'),
    'validate-exits': ('impls.legacy.experiments.validate_exits', 'Validate critic rankings at navigation exits.'),
    'report': ('impls.legacy.experiments.report', 'Summarize the base evaluation.'),
    'report-replanning': ('impls.legacy.experiments.report_replanning', 'Summarize a completed replanning campaign.'),
    'report-values': ('impls.legacy.experiments.report_values', 'Summarize a completed critic-validation campaign.'),
    'audit-positions': ('impls.legacy.experiments.audit_positions', 'Audit recorded positions and Q choices.'),
    'check-replay': ('impls.legacy.experiments.check_replay', 'Audit raw trajectory replay.'),
    'check-replay-step': ('impls.legacy.experiments.check_replay_step', 'Audit one-step replay physics.'),
    'check-action-alignment': ('impls.legacy.experiments.check_action_alignment', 'Audit action indexing.'),
    'verify-outputs': ('impls.legacy.experiments.verify_outputs', 'Verify saved evaluation traces and summaries.'),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog='\n'.join(
        f'  {name:24s} {description}' for name, (_, description) in COMMANDS.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/legacy/goal_planning/goal_planning.json')
    parser.add_argument('--show-config', action='store_true', help='Print resolved configuration and exit.')
    parser.add_argument('command', nargs='?', choices=COMMANDS)
    parser.add_argument('arguments', nargs=argparse.REMAINDER, help='Arguments for the selected workflow.')
    args = parser.parse_args(argv)
    os.environ['COGHP_CONFIG'] = str(args.config.resolve())
    if args.show_config:
        import json
        from impls.legacy.experiments.settings import resolved_config
        print(json.dumps(resolved_config(), ensure_ascii=False, indent=2))
        return 0
    if not args.command:
        parser.print_help()
        return 0
    sys.argv = [f'{parser.prog} {args.command}', *args.arguments]
    runpy.run_module(COMMANDS[args.command][0], run_name='__main__')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

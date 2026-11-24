#!/usr/bin/env python3
"""Unified entry point for full-state goal-planning research workflows."""
import argparse
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'impls'), str(ROOT)]

# Keep dispatch lightweight: listing commands/configuration never imports JAX.
COMMANDS = {
    'stitch-action': ('stitch_action', 'Run the PointMaze-Giant-Stitch action distillation study.'),
    'supervision-decomposition': ('supervision_decomposition', 'Run the registered Round4 supervision decomposition and conditional extensions.'),
    'audit-goal-boundaries': ('baseline_boundary_audit', 'Resolve recorded goal-boundary precision cases by simulator replay.'),
    'audit-value-interface': ('baseline_interface_audit', 'Audit behavior changes through a shared goal encoder without training.'),
    'audit-research-completion': ('baseline_completion_audit', 'Audit registered research coverage and remaining experimental gates.'),
    'verify-research-traces': ('baseline_trace_verify', 'Verify a declared cohort of saved trajectories and checkpoints.'),
    'audit-baseline-replay': ('baseline_replay_study', 'Recompute policy actions and replay saved simulator traces.'),
    'verify-research-inputs': ('baseline_input_audit', 'Verify original code, datasets, checkpoints and runtime versions.'),
    'planner-value-study': ('planner_value_study', 'Run the bounded planner-supervision/value-weight control.'),
    'actor-weight-isolation': ('baseline_weight_isolation_study', 'Run the bounded single-head advantage-weight controls.'),
    'audit-actor-weights': ('baseline_weight_study', 'Audit hierarchical actor weights and gradients without training.'),
    'research-report': ('baseline_research_report', 'Build the portable offline-GCRL evidence dossier.'),
    'actor-value-study': ('baseline_actor_value_study', 'Run the controlled RL actor/value study on GPU1.'),
    'baseline-study': ('baseline_study', 'Run the controlled baseline mechanism and repair study.'),
    'train': ('train', 'Train or resume the independent low, value and proposal learners.'),
    'train-seeds': ('parallel', 'Run the registered two-seed training campaign.'),
    'compare': ('compare', 'Continue HRM and matched MLP proposals on identical batches.'),
    'evaluate': ('evaluate', 'Evaluate the base checkpoints and calibrate candidate selection.'),
    'evaluate-comparison': ('evaluate_comparison', 'Evaluate or report a synchronized HRM/MLP comparison.'),
    'replanning': ('replanning', 'Run the registered periodic replanning/Q study.'),
    'validate-values': ('validate_values', 'Continue and diagnose the independent high-value critic.'),
    'validate-exits': ('validate_exits', 'Validate critic rankings at navigation exits.'),
    'report': ('report', 'Summarize the base evaluation.'),
    'report-replanning': ('report_replanning', 'Summarize a completed replanning campaign.'),
    'report-values': ('report_values', 'Summarize a completed critic-validation campaign.'),
    'audit-positions': ('audit_positions', 'Audit recorded positions and Q choices.'),
    'check-replay': ('check_replay', 'Audit raw trajectory replay.'),
    'check-replay-step': ('check_replay_step', 'Audit one-step replay physics.'),
    'check-action-alignment': ('check_action_alignment', 'Audit action indexing.'),
    'verify-outputs': ('verify_outputs', 'Verify saved evaluation traces and summaries.'),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog='\n'.join(
        f'  {name:24s} {description}' for name, (_, description) in COMMANDS.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/goal_planning.json')
    parser.add_argument('--show-config', action='store_true', help='Print resolved configuration and exit.')
    parser.add_argument('command', nargs='?', choices=COMMANDS)
    parser.add_argument('arguments', nargs=argparse.REMAINDER, help='Arguments for the selected workflow.')
    args = parser.parse_args(argv)
    os.environ['COGHP_CONFIG'] = str(args.config.resolve())
    if args.show_config:
        import json
        from experiments.settings import resolved_config
        print(json.dumps(resolved_config(), ensure_ascii=False, indent=2))
        return 0
    if not args.command:
        parser.print_help()
        return 0
    sys.argv = [f'{parser.prog} {args.command}', *args.arguments]
    runpy.run_module('experiments.' + COMMANDS[args.command][0], run_name='__main__')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

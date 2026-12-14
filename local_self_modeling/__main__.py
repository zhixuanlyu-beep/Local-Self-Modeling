"""Command-line entry point for generating and verifying v1 evidence."""

import argparse
from pathlib import Path
from subprocess import CalledProcessError
import sys

from .evidence import encode_report, read_report, verify_report
from .experiment import generate_report
from .formation import generate_formation_report, verify_formation_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="generate the complete experiment report")
    run.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("verify", help="replay and check an experiment report")
    verify.add_argument("report", type=Path)
    trace = commands.add_parser("trace-origin", help="export every evaluation for one origin run")
    trace.add_argument("--arm", required=True)
    trace.add_argument("--seed", type=int, required=True)
    trace.add_argument("--output", type=Path, required=True)
    framework_trace = commands.add_parser("trace-framework", help="export local formation for one seed")
    framework_trace.add_argument("--profile", required=True)
    framework_trace.add_argument("--seed", type=int, required=True)
    framework_trace.add_argument("--output", type=Path, required=True)
    autonomous_studies = ("native-autonomous-choice", "native-reusable-router", "native-reusable-controller",
                          "native-cyclic-scan", "native-rule-formation", "native-wide-formation", "native-rule-reuse", "native-retention-budget",
                          "native-lifetime", "native-lifetime-paired", "native-compact-forecast", "native-compact-changes", "native-compact-lowering", "native-compact-cost", "native-compact-loop", "native-query-ring", "native-eight-loop", "native-eight-composition", "native-loop-composition")
    native_studies = ("native-cycle", "native-cycle-closure", "native-overlap", "native-bounded",
                      "native-credits", "native-goal-relation", "native-free-transfer",
                      "native-joint-emergence", "native-local-search", *autonomous_studies)
    finite_studies = ("local-emergence", "free-cells", "outcome-memory", "active-outcomes",
                      "goal-relation", "late-capacity", "physical-evidence-audit",
                      "joint-emergence", "joint-protection", "formation-barriers", "local-exploration", "undifferentiated-cells",
                      "undifferentiated-cells-timing", "undifferentiated-cells-formation", "structural-recovery", "model-reuse",
                      "self-boundary", "model-of-model", "structural-traps",
                      "boundary-minima", "recovery-confirmations", "cell-ablation", "rule-formation",
                      "receipt-retention", "mutable-retention", "rule-transfer", "retention-budget", "active-cells",
                      "active-cell-bound", "active-cell-neighbors", "active-cell-five", "active-cell-five-search",
                      "active-cell-persistence", "active-cell-organization", "active-cell-parity",
                      "query-language", "query-language-residual", "query-acquisition", "query-ring",
                      "local-rotors", "query-policy", "cycle-learning", "cycle-receipts",
                      "cycle-memory", "cycle-inference", "cycle-holdout", "cycle-components", "cycle-intersection", "cycle-rollback",
                      "active-cell-parity-timing", "active-cell-receipts", "active-cell-components", "active-cell-locks",
                      "active-cell-exits", "active-cell-detours", "active-cell-overwrite",
                      "active-cell-reset", "active-cell-shadow", "active-cell-reuse", "active-cell-second-tick",
                      "active-cell-continuation", "continuing-gate", "hold-competition", "hold-recurrence",
                      "hold-schedule", "active-cell-hold", "active-cell-paired", "active-cell-release",
                      "active-cell-carry", "active-cell-factors", "active-cell-forecast",
                      "active-cell-forecast-control", "active-cell-forecast-carry", "active-cell-forecast-scale",
                      "active-cell-compact", "active-cell-compact-check", "active-cell-erosion", "active-cell-erosion-map",
                      "active-cell-erosion-sparse", "erosion-address-trap", "erosion-address-depth", "erosion-prefix-trap",
                      "erosion-low-search", "erosion-perfect-exits", "erosion-one-frontier", "erosion-one-component",
                      "erosion-permission-bound", "permission-origin", "permission-routing", "permission-window", "mutable-permission", "route-transfer-bypass", "route-transfer",
                      "route-directed", "route-directed-extended", "route-restart-bound", "route-padding", "active-monotone", "active-monotone-repair",
                      "active-monotone-sharing", "active-monotone-sharing-repair", "active-monotone-sharing-flex", "active-monotone-fold", "active-monotone-pairs",
                      "active-monotone-release-alias", "active-monotone-release-sign", "active-monotone-inplace", "active-monotone-decoder",
                      "active-monotone-eighteen", "active-monotone-topology", "active-monotone-five-code", "active-monotone-five-feedback",
                      "active-monotone-five-constants", "active-monotone-five-bound", "active-monotone-five-self", "active-monotone-one-signal", "active-monotone-one-carry", "active-monotone-four-bound",
                      "compact-forecast-equivalence", "compact-drift-neighbors",
                      "active-cell-width", "active-cell-width-residual", "active-cell-width-retry",
                      "active-cell-protection", "active-cell-latches")
    studies = ("baseline", *native_studies, *finite_studies,
               "formation", "validation", "origin", "origin-audit", "origin-extension", "framework",
               "framework-noise", "framework-drift", "framework-local-check", "framework-permit",
               "framework-local-progress", "framework-fair-admission", "framework-native-admission",
               "framework-native-control", "framework-native-noise", "framework-native-queue-control",
               "framework-native-formation", "framework-native-exploration", "framework-native-recovery",
               "task-formation", "task-memory", "task-sequence", "task-transfer", "task-discovery", "task-live",
               "task-passive", "task-revision", "research-closure", "reference-frame", "causal-attribution",
               "framework-native-attribution", "attribution-memory", "attribution-transfer", "attribution-invariants",
               "attribution-clock", "attribution-latch", "attribution-calibration", "attribution-coverage",
               "attribution-blind-coverage", "attribution-live-coverage", "attribution-uncertain-coverage",
               "attribution-random-coverage", "attribution-robust-risk", "attribution-feedback-risk",
               "attribution-certified-routing", "attribution-sequential-routes", "attribution-route-revocation",
               "attribution-route-degradation", "attribution-route-relearning", "renewal-information-rate",
               "late-task-memory", "unknown-reference", "imperfect-attribution")
    run.add_argument("--study", choices=studies, default="baseline")
    verify.add_argument("--study", choices=(*studies, "origin-trace", "framework-trace"), default="baseline")
    for command in (run, verify):
        command.add_argument("--upstream", type=Path, help="pinned upstream checkout for validation")
        command.add_argument("--framework-report", type=Path, default=Path("results/framework.json.gz"),
                             help="source archive for bounded framework faults")
        command.add_argument("--noise-report", type=Path, default=Path("results/framework-noise.json.gz"),
                             help="source archive for versioned controller validation")
        command.add_argument("--drift-report", type=Path, default=Path("results/framework-drift.json.gz"),
                             help="source archive for local physical guard validation")
        command.add_argument("--local-check-report", type=Path, default=Path("results/framework-local-check.json.gz"),
                             help="source archive for revocable actuator permits")
        command.add_argument("--permit-report", type=Path, default=Path("results/framework-permit.json.gz"),
                             help="source archive for local progress under persistent change")
        command.add_argument("--local-progress-report", type=Path,
                             default=Path("results/framework-local-progress.json.gz"),
                             help="source archive for fair admission of writes and actions")
        command.add_argument("--fair-admission-report", type=Path, default=Path("results/framework-fair-admission.json.gz"),
                             help="source archive for primitive IC admission")
        command.add_argument("--native-admission-report", type=Path,
                             default=Path("results/framework-native-admission.json.gz"),
                             help="source archive for staged primitive IC control")
        command.add_argument("--native-control-report", type=Path,
                             default=Path("results/framework-native-control.json.gz"),
                             help="source archive for primitive IC noisy observation")
        command.add_argument("--native-noise-report", type=Path, default=Path("results/framework-native-noise.json.gz"),
                             help="source archive for composed native queue control")
        command.add_argument("--native-queue-report", type=Path,
                             default=Path("results/framework-native-queue-control.json.gz"),
                             help="source archive for native policy formation and deployment")
        command.add_argument("--native-formation-report", type=Path,
                             default=Path("results/framework-native-formation.json.gz"),
                             help="source archive for native exploration from one state")
        command.add_argument("--native-exploration-report", type=Path,
                             default=Path("results/framework-native-exploration.json.gz"),
                             help="source archive for diagnosis-driven native repair")
        command.add_argument("--native-recovery-report", type=Path,
                             default=Path("results/framework-native-recovery.json.gz"),
                             help="source archive for the general task-formation criterion")
        command.add_argument("--task-formation-report", type=Path, default=Path("results/task-formation.json.gz"),
                             help="source archive for the finite memory criterion")
        command.add_argument("--task-memory-report", type=Path, default=Path("results/task-memory.json.gz"),
                             help="source archive for sequential preparation and feedback")
        command.add_argument("--task-sequence-report", type=Path, default=Path("results/task-sequence.json.gz"),
                             help="source archive for frozen predictive transfer")
        command.add_argument("--task-transfer-report", type=Path, default=Path("results/task-transfer.json.gz"),
                             help="source archive for black-box predictive discovery")
        command.add_argument("--task-discovery-report", type=Path, default=Path("results/task-discovery.json.gz"),
                             help="source archive for continuous discovery without resets")
        command.add_argument("--task-live-report", type=Path, default=Path("results/task-live.json.gz"),
                             help="source archive for passive recognition under ambient schedules")
        command.add_argument("--task-passive-report", type=Path, default=Path("results/task-passive.json.gz"),
                             help="source archive for self-model maintenance after rewrites")
        command.add_argument("--task-revision-report", type=Path, default=Path("results/task-revision.json.gz"),
                             help="source archive for checking the unified knowledge criteria")
        command.add_argument("--research-closure-report", type=Path, default=Path("results/research-closure.json.gz"),
                             help="source archive for checking reference-frame invariance")
        command.add_argument("--reference-frame-report", type=Path, default=Path("results/reference-frame.json.gz"),
                             help="source archive for the causal attribution study")
        command.add_argument("--causal-attribution-report", type=Path, default=Path("results/causal-attribution.json.gz"),
                             help="source archive for native protected attribution")
        command.add_argument("--native-attribution-report", type=Path, default=Path("results/framework-native-attribution.json.gz"),
                             help="source archive for task-dependent attribution memory")
        command.add_argument("--attribution-memory-report", type=Path, default=Path("results/attribution-memory.json.gz"),
                             help="source archive for attribution memory transfer across revisions")
        command.add_argument("--attribution-transfer-report", type=Path, default=Path("results/attribution-transfer.json.gz"),
                             help="source archive for attribution invariants under joint rewrites")
        command.add_argument("--attribution-invariants-report", type=Path, default=Path("results/attribution-invariants.json.gz"),
                             help="source archive for attribution under unknown rewrite counts")
        command.add_argument("--attribution-clock-report", type=Path, default=Path("results/attribution-clock.json.gz"),
                             help="source archive for local maintenance of attribution across rewrites")
        command.add_argument("--attribution-latch-report", type=Path, default=Path("results/attribution-latch.json.gz"),
                             help="source archive for receipt semantics calibration")
        command.add_argument("--attribution-calibration-report", type=Path,
                             default=Path("results/attribution-calibration.json.gz"),
                             help="source archive for calibration coverage from local exploration")
        command.add_argument("--attribution-coverage-report", type=Path, default=Path("results/attribution-coverage.json.gz"),
                             help="source archive for calibration with unlabelled selector modes")
        command.add_argument("--attribution-blind-coverage-report", type=Path,
                             default=Path("results/attribution-blind-coverage.json.gz"),
                             help="source archive for unlabelled calibration without reset")
        command.add_argument("--attribution-live-coverage-report", type=Path,
                             default=Path("results/attribution-live-coverage.json.gz"),
                             help="source archive for coverage with uncertain selector outcomes")
        command.add_argument("--attribution-uncertain-coverage-report", type=Path,
                             default=Path("results/attribution-uncertain-coverage.json.gz"),
                             help="source archive for randomized coverage and certification risk")
        command.add_argument("--attribution-random-coverage-report", type=Path,
                             default=Path("results/attribution-random-coverage.json.gz"),
                             help="source archive for calibration with a probability floor")
        command.add_argument("--attribution-robust-risk-report", type=Path, default=Path("results/attribution-robust-risk.json.gz"),
                             help="source archive for comparing fair moves with mode feedback")
        command.add_argument("--attribution-feedback-risk-report", type=Path, default=Path("results/attribution-feedback-risk.json.gz"),
                             help="source archive for calibration from persistent positive routes")
        command.add_argument("--attribution-certified-routing-report", type=Path,
                             default=Path("results/attribution-certified-routing.json.gz"),
                             help="source archive for coverage after sequential route certification")
        command.add_argument("--attribution-sequential-routes-report", type=Path,
                             default=Path("results/attribution-sequential-routes.json.gz"),
                             help="source archive for revoking learned route certificates")
        command.add_argument("--attribution-route-revocation-report", type=Path,
                             default=Path("results/attribution-route-revocation.json.gz"),
                             help="source archive for monitoring nonzero route degradation")
        command.add_argument("--attribution-route-degradation-report", type=Path,
                             default=Path("results/attribution-route-degradation.json.gz"),
                             help="source archive for repeated learning after route degradation")
        command.add_argument("--attribution-route-relearning-report", type=Path,
                             default=Path("results/attribution-route-relearning.json.gz"),
                             help="source archive for controlled information and lifetime certification")
        command.add_argument("--external-feedback-report", type=Path,
                             default=Path("results/external-feedback.json.gz"),
                             help="source archive for the late-target shared memory study")
        command.add_argument("--late-task-memory-report", type=Path,
                             default=Path("results/late-task-memory.json.gz"),
                             help="source archive for the unknown-reference study")
        command.add_argument("--unknown-reference-report", type=Path,
                             default=Path("results/unknown-reference.json.gz"),
                             help="source archive for the imperfect-attribution study")
    for command in (run, verify, trace):
        command.add_argument("--origin-report", type=Path, default=Path("results/origin.json.gz"),
                             help="source archive for origin audits, traces and replications")
    args = parser.parse_args(argv)

    try:
        if args.command == "trace-framework":
            from .framework_study import trace_framework
            from .validation import write_validation

            evidence = trace_framework(args.profile, args.seed)
            write_validation(args.output, evidence)
            print(f"Wrote {evidence['attempts']} framework attempts to {args.output}")
            return 0
        if args.command == "trace-origin":
            from .origin_audit import build_origin_trace
            from .validation import write_validation

            evidence = build_origin_trace(args.origin_report, args.arm, args.seed)
            write_validation(args.output, evidence)
            print(f"Wrote {len(evidence['events'])} origin events to {args.output}")
            return 0
        if args.study in autonomous_studies:
            if args.study == "native-loop-composition":
                from . import native_loop_composition as autonomous_study
            elif args.study == "native-eight-composition":
                from . import native_eight_composition as autonomous_study
            elif args.study == "native-query-ring":
                from . import native_query_ring as autonomous_study
            elif args.study == "native-eight-loop":
                from . import native_eight_loop as autonomous_study
            elif args.study == "native-compact-loop":
                from . import native_compact_loop as autonomous_study
            elif args.study == "native-compact-cost":
                from . import native_compact_cost as autonomous_study
            elif args.study == "native-compact-lowering":
                from . import native_compact_lowering as autonomous_study
            elif args.study == "native-compact-changes":
                from . import native_compact_changes as autonomous_study
            elif args.study == "native-compact-forecast":
                from . import native_compact_forecast as autonomous_study
            elif args.study == "native-lifetime-paired":
                from . import native_lifetime_paired as autonomous_study
            elif args.study == "native-lifetime":
                from . import native_lifetime as autonomous_study
            elif args.study == "native-retention-budget":
                from . import native_retention_budget as autonomous_study
            elif args.study == "native-rule-reuse":
                from . import native_rule_reuse as autonomous_study
            elif args.study == "native-wide-formation":
                from . import native_wide_formation as autonomous_study
            elif args.study == "native-rule-formation":
                from . import native_rule_formation as autonomous_study
            elif args.study == "native-cyclic-scan":
                from . import native_cyclic_scan as autonomous_study
            elif args.study == "native-autonomous-choice":
                from . import native_autonomous_choice as autonomous_study
            elif args.study == "native-reusable-router":
                from . import native_reusable_router as autonomous_study
            else:
                from . import native_reusable_controller as autonomous_study
            from .validation import read_validation, write_validation

            if args.upstream is None:
                parser.error(f"--study {args.study} requires --upstream")
            if args.command == "run":
                write_validation(args.output, autonomous_study.evidence(args.upstream))
                print(f"Wrote {args.study} evidence to {args.output}")
            else:
                count = autonomous_study.verify(read_validation(args.report), args.upstream)
                unit = "input assignments" if args.study in ("native-compact-lowering","native-query-ring") else "candidate blocks"
                print(f"Verified {count} {args.study} {unit}")
            return 0
        if args.study in ("native-joint-emergence", "native-local-search"):
            from . import native_joint_emergence
            from .validation import read_validation, write_validation

            if args.upstream is None:
                parser.error(f"--study {args.study} requires --upstream")
            if args.command == "run":
                write_validation(args.output, native_joint_emergence.evidence(args.upstream, args.study))
                print(f"Wrote {args.study} evidence to {args.output}")
            else:
                count = native_joint_emergence.verify(read_validation(args.report), args.upstream, args.study)
                unit = "input assignments" if args.study=="native-compact-lowering" else "candidate blocks"
                print(f"Verified {count} {args.study} {unit}")
            return 0
        if args.study in native_studies:
            if args.study == "native-cycle":
                from . import native_cycle as native_study
            elif args.study == "native-cycle-closure":
                from . import native_cycle_closure as native_study
            elif args.study == "native-overlap":
                from . import native_overlap as native_study
            elif args.study == "native-bounded":
                from . import native_bounded as native_study
            elif args.study == "native-credits":
                from . import native_credits as native_study
            elif args.study == "native-goal-relation":
                from . import native_goal_relation as native_study
            else:
                from . import native_free_transfer as native_study
            from .validation import read_validation, write_validation

            if args.upstream is None:
                parser.error(f"--study {args.study} requires --upstream")
            if args.command == "run":
                write_validation(args.output, native_study.evidence(args.upstream))
                print(f"Wrote {args.study} evidence to {args.output}")
            else:
                count = native_study.verify(read_validation(args.report), args.upstream)
                print(f"Verified {count} {args.study} cases")
            return 0
        if args.study in ("structural-recovery", "model-reuse"):
            from . import structural_recovery
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, structural_recovery.evidence(args.study))
                print(f"Wrote {args.study} evidence to {args.output}")
            else:
                count = structural_recovery.verify(read_validation(args.report), args.study)
                print(f"Verified {count} {args.study} adaptation epochs")
            return 0
        if args.study in finite_studies:
            from .validation import read_validation, write_validation

            if args.study == "joint-protection":
                from .joint_protection import evidence
                from .joint_protection_reference import verify as audit_study
            elif args.study == "joint-emergence":
                from .joint_emergence import evidence
                from .joint_emergence_reference import verify as audit_study
            elif args.study == "formation-barriers":
                from .formation_barriers import evidence
                from .formation_barriers_reference import verify as audit_study
            elif args.study == "local-exploration":
                from .local_exploration import evidence
                from .local_exploration_reference import verify as audit_study
            elif args.study == "undifferentiated-cells":
                from .undifferentiated_cells import evidence
                from .undifferentiated_cells_reference import verify as audit_study
            elif args.study == "undifferentiated-cells-timing":
                from .undifferentiated_cells_timing import evidence, verify as audit_study
            elif args.study == "undifferentiated-cells-formation":
                from .undifferentiated_cells_formation import evidence, verify as audit_study
            elif args.study == "structural-traps":
                from .structural_traps import evidence, verify as audit_study
            elif args.study in ("active-cell-protection", "active-cell-latches"):
                from .active_cell_protection import evidence
                from .active_cell_protection_reference import verify as audit_study
                if args.study == "active-cell-latches":
                    from functools import partial
                    evidence = partial(evidence, sticky=True)
                    audit_study = partial(audit_study, sticky=True)
            elif args.study == "active-cell-width-retry":
                from .active_cell_width_retry import evidence, verify as audit_study
            elif args.study == "active-cell-width-residual":
                from .active_cell_width_residual import evidence
                from .active_cell_width_residual_reference import verify as audit_study
            elif args.study == "compact-drift-neighbors":
                from .compact_drift_neighbors import evidence, verify as audit_study
            elif args.study == "compact-forecast-equivalence":
                from .compact_forecast_equivalence import evidence, verify as audit_study
            elif args.study == "active-monotone-four-bound":
                from .active_monotone_four_bound import evidence, verify as audit_study
            elif args.study in ("active-monotone-one-signal", "active-monotone-one-carry"):
                from functools import partial
                from . import active_monotone_one_signal as single
                evidence = partial(single.evidence,args.study)
                audit_study = partial(single.verify,study=args.study)
            elif args.study in ("active-monotone-five-bound", "active-monotone-five-self"):
                from functools import partial
                from . import active_monotone_five_bound as five_bound
                evidence = partial(five_bound.evidence,args.study)
                audit_study = partial(five_bound.verify,study=args.study)
            elif args.study == "active-monotone-five-constants":
                from .active_monotone_five_constants import evidence, verify as audit_study
            elif args.study in ("active-monotone-five-code", "active-monotone-five-feedback"):
                from functools import partial
                from . import active_monotone_five_code as five_code
                evidence = partial(five_code.evidence,args.study)
                audit_study = partial(five_code.verify,study=args.study)
            elif args.study == "active-monotone-topology":
                from .active_monotone_topology import evidence, verify as audit_study
            elif args.study == "active-monotone-eighteen":
                from .active_monotone_eighteen import evidence, verify as audit_study
            elif args.study == "active-monotone-decoder":
                from .active_monotone_decoder import evidence, verify as audit_study
            elif args.study == "active-monotone-inplace":
                from .active_monotone_inplace import evidence, verify as audit_study
            elif args.study in ("active-monotone-release-alias", "active-monotone-release-sign"):
                from functools import partial
                from . import active_monotone_alias as alias
                evidence = partial(alias.evidence,args.study)
                audit_study = partial(alias.verify,study=args.study)
            elif args.study in ("active-monotone-fold", "active-monotone-pairs"):
                from functools import partial
                from . import active_monotone_fold as fold
                evidence = partial(fold.evidence,args.study)
                audit_study = partial(fold.verify,study=args.study)
            elif args.study in ("active-monotone-sharing", "active-monotone-sharing-repair", "active-monotone-sharing-flex"):
                from functools import partial
                from . import active_monotone_sharing as sharing
                evidence = partial(sharing.evidence,args.study)
                audit_study = partial(sharing.verify,study=args.study)
            elif args.study in ("active-monotone", "active-monotone-repair"):
                from functools import partial
                from . import active_monotone
                evidence = partial(active_monotone.evidence,args.study)
                audit_study = partial(active_monotone.verify,study=args.study)
            elif args.study == "route-restart-bound":
                from .route_restart_bound import evidence, verify as audit_study
            elif args.study == "route-padding":
                from .route_padding import evidence, verify as audit_study
            elif args.study in ("route-directed", "route-directed-extended"):
                from functools import partial
                from . import route_directed
                evidence = partial(route_directed.evidence,args.study)
                audit_study = partial(route_directed.verify,study=args.study)
            elif args.study == "route-transfer":
                from .route_transfer import evidence, verify as audit_study
            elif args.study == "route-transfer-bypass":
                from .route_transfer_bypass import evidence, verify as audit_study
            elif args.study == "mutable-permission":
                from .mutable_permission import evidence, verify as audit_study
            elif args.study == "permission-window":
                from .permission_window import evidence, verify as audit_study
            elif args.study == "permission-routing":
                from .permission_routing import evidence, verify as audit_study
            elif args.study == "permission-origin":
                from .permission_origin import evidence, verify as audit_study
            elif args.study == "erosion-permission-bound":
                from .erosion_permission_bound import evidence, verify as audit_study
            elif args.study == "erosion-one-component":
                from .erosion_one_component import evidence, verify as audit_study
            elif args.study == "erosion-one-frontier":
                from .erosion_one_frontier import evidence, verify as audit_study
            elif args.study == "erosion-perfect-exits":
                from .erosion_perfect_exits import evidence, verify as audit_study
            elif args.study == "erosion-low-search":
                from .erosion_low_search import evidence, verify as audit_study
            elif args.study == "erosion-prefix-trap":
                from .erosion_prefix_trap import evidence, verify as audit_study
            elif args.study == "erosion-address-depth":
                from .erosion_address_depth import evidence, verify as audit_study
            elif args.study == "erosion-address-trap":
                from .erosion_address_trap import evidence, verify as audit_study
            elif args.study == "active-cell-erosion-sparse":
                from .active_cell_erosion_sparse import evidence, verify as audit_study
            elif args.study == "active-cell-erosion-map":
                from .active_cell_erosion_map import evidence, verify as audit_study
            elif args.study == "active-cell-erosion":
                from .active_cell_erosion import evidence, verify as audit_study
            elif args.study == "active-cell-compact-check":
                from .active_cell_compact_check import evidence, verify as audit_study
            elif args.study == "active-cell-compact":
                from .active_cell_compact import evidence, verify as audit_study
            elif args.study == "active-cell-forecast-scale":
                from .active_cell_forecast_scale import evidence, verify as audit_study
            elif args.study == "active-cell-forecast-carry":
                from .active_cell_forecast_carry import evidence, verify as audit_study
            elif args.study == "active-cell-forecast-control":
                from .active_cell_forecast_control import evidence, verify as audit_study
            elif args.study == "active-cell-forecast":
                from .active_cell_forecast import evidence
                from .active_cell_forecast_reference import verify as audit_study
            elif args.study == "active-cell-factors":
                from .active_cell_factors import evidence, verify as audit_study
            elif args.study == "active-cell-carry":
                from .active_cell_carry import evidence, verify as audit_study
            elif args.study in ("active-cell-paired", "active-cell-release"):
                from .active_cell_paired import evidence
                from .active_cell_paired_reference import verify as audit_study
                if args.study == "active-cell-release":
                    from functools import partial
                    evidence = partial(evidence, release=True)
                    audit_study = partial(audit_study, release=True)
            elif args.study == "active-cell-hold":
                from .active_cell_hold import evidence
                from .active_cell_hold_reference import verify as audit_study
            elif args.study == "hold-schedule":
                from .hold_schedule import evidence
                from .hold_schedule_reference import verify as audit_study
            elif args.study == "hold-recurrence":
                from .hold_recurrence import evidence
                from .hold_recurrence_reference import verify as audit_study
            elif args.study == "hold-competition":
                from .hold_competition import evidence
                from .hold_competition_reference import verify as audit_study
            elif args.study == "continuing-gate":
                from .continuing_gate import evidence
                from .continuing_gate_reference import verify as audit_study
            elif args.study == "active-cell-continuation":
                from .active_cell_continuation import evidence
                from .active_cell_continuation_reference import verify as audit_study
            elif args.study == "active-cell-second-tick":
                from .active_cell_second_tick import evidence
                from .active_cell_second_tick_reference import verify as audit_study
            elif args.study == "active-cell-reuse":
                from .active_cell_reuse import evidence
                from .active_cell_reuse_reference import verify as audit_study
            elif args.study == "active-cell-width":
                from .active_cell_width import evidence
                from .active_cell_width_reference import verify as audit_study
            elif args.study == "active-cell-shadow":
                from .active_cell_shadow import evidence
                from .active_cell_shadow_reference import verify as audit_study
            elif args.study == "active-cell-reset":
                from .active_cell_reset import evidence
                from .active_cell_reset_reference import verify as audit_study
            elif args.study == "active-cell-overwrite":
                from .active_cell_overwrite import evidence
                from .active_cell_overwrite_reference import verify as audit_study
            elif args.study == "active-cell-detours":
                from .active_cell_detours import evidence
                from .active_cell_detours_reference import verify as audit_study
            elif args.study == "active-cell-exits":
                from .active_cell_exits import evidence
                from .active_cell_exits_reference import verify as audit_study
            elif args.study == "active-cell-locks":
                from .active_cell_locks import evidence
                from .active_cell_locks_reference import verify as audit_study
            elif args.study == "active-cell-components":
                from .active_cell_components import evidence
                from .active_cell_components_reference import verify as audit_study
            elif args.study == "active-cell-receipts":
                from .active_cell_receipts import evidence
                from .active_cell_receipts_reference import verify as audit_study
            elif args.study == "cycle-rollback":
                from .cycle_rollback import evidence, verify as audit_study
            elif args.study == "cycle-intersection":
                from .cycle_intersection import evidence, verify as audit_study
            elif args.study == "cycle-components":
                from .cycle_components import evidence, verify as audit_study
            elif args.study == "cycle-holdout":
                from .cycle_holdout import evidence, verify as audit_study
            elif args.study == "cycle-inference":
                from .cycle_inference import evidence, verify as audit_study
            elif args.study == "cycle-memory":
                from .cycle_memory import evidence, verify as audit_study
            elif args.study == "cycle-receipts":
                from .cycle_receipts import evidence, verify as audit_study
            elif args.study == "cycle-learning":
                from .cycle_learning import evidence, verify as audit_study
            elif args.study == "query-policy":
                from .query_policy import evidence, verify as audit_study
            elif args.study == "local-rotors":
                from .local_rotors import evidence, verify as audit_study
            elif args.study == "query-ring":
                from .query_ring import evidence, verify as audit_study
            elif args.study == "query-acquisition":
                from .query_acquisition import evidence, verify as audit_study
            elif args.study == "query-language-residual":
                from .query_language_residual import evidence, verify as audit_study
            elif args.study == "query-language":
                from .query_language import evidence, verify as audit_study
            elif args.study == "active-cell-parity-timing":
                from .active_cell_parity_timing import evidence, verify as audit_study
            elif args.study == "active-cell-parity":
                from .active_cell_parity import evidence
                from .active_cell_parity_reference import verify as audit_study
            elif args.study == "active-cell-organization":
                from .active_cell_organization import evidence
                from .active_cell_organization_reference import verify as audit_study
            elif args.study == "active-cell-persistence":
                from .active_cell_persistence import evidence
                from .active_cell_persistence_reference import verify as audit_study
            elif args.study == "active-cell-five-search":
                from .active_cell_five_search import evidence, verify as audit_study
            elif args.study == "active-cell-five":
                from .active_cell_five import evidence
                from .active_cell_five_reference import verify as audit_study
            elif args.study == "active-cell-bound":
                from .active_cell_bound import evidence, verify as audit_study
            elif args.study == "active-cell-neighbors":
                from .active_cell_neighbors import evidence, verify as audit_study
            elif args.study == "active-cells":
                from .active_cells import evidence
                from .active_cells_reference import verify as audit_study
            elif args.study == "retention-budget":
                from .retention_budget import evidence
                from .retention_budget_reference import verify as audit_study
            elif args.study == "rule-transfer":
                from .rule_transfer import evidence
                from .rule_transfer_reference import verify as audit_study
            elif args.study == "mutable-retention":
                from .mutable_retention import evidence
                from .mutable_retention_reference import verify as audit_study
            elif args.study == "receipt-retention":
                from .receipt_retention import evidence
                from .receipt_retention_reference import verify as audit_study
            elif args.study == "rule-formation":
                from .rule_formation import evidence
                from .rule_formation_reference import verify as audit_study
            elif args.study == "cell-ablation":
                from .cell_ablation import evidence, verify as audit_study
            elif args.study == "boundary-minima":
                from .boundary_minima import evidence, verify as audit_study
            elif args.study == "recovery-confirmations":
                from .recovery_confirmations import evidence, verify as audit_study
            elif args.study == "self-boundary":
                from .self_boundary import evidence, verify as audit_study
            elif args.study == "model-of-model":
                from .model_of_model import evidence, verify as audit_study
            elif args.study == "local-emergence":
                from .local_emergence import evidence
                from .local_emergence_reference import verify as audit_study
            elif args.study == "goal-relation":
                from .goal_relation import evidence
                from .goal_relation_reference import verify as audit_study
            elif args.study == "active-outcomes":
                from .active_outcomes import evidence
                from .active_outcomes_reference import verify as audit_study
            elif args.study == "outcome-memory":
                from .outcome_memory import evidence
                from .outcome_memory_reference import verify as audit_study
            elif args.study == "physical-evidence-audit":
                from .physical_evidence_audit import evidence, verify as audit_study
            elif args.study == "late-capacity":
                from .late_capacity import evidence, verify as audit_study
            else:
                from .free_cells import evidence, verify as audit_study
            if args.command == "run":
                write_validation(args.output, evidence())
                print(f"Wrote {args.study} evidence to {args.output}")
            else:
                count = audit_study(read_validation(args.report))
                print(f"Verified {count} {args.study} cases")
            return 0
        if args.study == "imperfect-attribution":
            from .imperfect_attribution_study import evidence, verify_imperfect_attribution
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.unknown_reference_report))
                print(f"Wrote imperfect attribution evidence to {args.output}")
            else:
                count = verify_imperfect_attribution(read_validation(args.report), args.unknown_reference_report)
                print(f"Verified imperfect attribution over {count} configurations")
            return 0
        if args.study == "unknown-reference":
            from .unknown_reference_study import evidence, verify_unknown_reference
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.late_task_memory_report))
                print(f"Wrote unknown-reference evidence to {args.output}")
            else:
                count = verify_unknown_reference(read_validation(args.report), args.late_task_memory_report)
                print(f"Verified {count} reference information radii and exact certification experiments")
            return 0
        if args.study == "late-task-memory":
            from .late_task_memory_study import evidence, verify_late_task_memory
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.external_feedback_report))
                print(f"Wrote late-target memory evidence to {args.output}")
            else:
                count = verify_late_task_memory(read_validation(args.report), args.external_feedback_report)
                print(f"Verified late-target memory in {count} exact reward matrices")
            return 0
        if args.study == "renewal-information-rate":
            from .renewal_information_rate_study import evidence, verify_renewal_information_rate
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.attribution_route_relearning_report))
                print(f"Wrote controlled information evidence to {args.output}")
            else:
                count = verify_renewal_information_rate(read_validation(args.report), args.attribution_route_relearning_report)
                print(f"Verified controlled information for {count} grid cases and the exact receipt experiment")
            return 0
        if args.study == "attribution-route-relearning":
            from .attribution_route_relearning_study import evidence, verify_attribution_route_relearning
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.attribution_route_degradation_report))
                print(f"Wrote repeated route learning evidence to {args.output}")
            else:
                count = verify_attribution_route_relearning(read_validation(args.report), args.attribution_route_degradation_report)
                print(f"Verified repeated route learning through {count} physical repair epochs")
            return 0
        if args.study == "attribution-route-degradation":
            from .attribution_route_degradation_study import evidence, verify_attribution_route_degradation
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.attribution_route_revocation_report))
                print(f"Wrote partial route degradation evidence to {args.output}")
            else:
                count = verify_attribution_route_degradation(read_validation(args.report), args.attribution_route_revocation_report)
                print(f"Verified anytime monitoring for {count} partial route degradations")
            return 0
        if args.study == "attribution-route-revocation":
            from .attribution_route_revocation_study import evidence, verify_attribution_route_revocation
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.attribution_sequential_routes_report))
                print(f"Wrote route revocation evidence to {args.output}")
            else:
                count = verify_attribution_route_revocation(read_validation(args.report), args.attribution_sequential_routes_report)
                print(f"Verified lifetime route revocation for {count} probability floors")
            return 0
        if args.study == "attribution-sequential-routes":
            from .attribution_sequential_routes_study import evidence, verify_attribution_sequential_routes
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.attribution_certified_routing_report))
                print(f"Wrote sequential route certification evidence to {args.output}")
            else:
                count = verify_attribution_sequential_routes(read_validation(args.report), args.attribution_certified_routing_report)
                print(f"Verified sequential certification for {count} registered route and floor tests")
            return 0
        if args.study == "attribution-certified-routing":
            from .attribution_certified_routing_study import evidence, verify_attribution_certified_routing
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.attribution_feedback_risk_report))
                print(f"Wrote persistent route calibration evidence to {args.output}")
            else:
                count = verify_attribution_certified_routing(read_validation(args.report), args.attribution_feedback_risk_report)
                print(f"Verified calibration deadlines across {count} labelled positive routing certificates")
            return 0
        if args.study == "attribution-feedback-risk":
            from .attribution_feedback_risk_study import evidence, verify_attribution_feedback_risk
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.attribution_robust_risk_report))
                print(f"Wrote feedback calibration risk evidence to {args.output}")
            else:
                count = verify_attribution_feedback_risk(read_validation(args.report), args.attribution_robust_risk_report)
                print(f"Verified feedback calibration risk across {count} labelled routing tables")
            return 0
        if args.study == "attribution-robust-risk":
            from .attribution_robust_risk_study import evidence, verify_attribution_robust_risk
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.attribution_random_coverage_report))
                print(f"Wrote robust calibration risk evidence to {args.output}")
            else:
                count = verify_attribution_robust_risk(read_validation(args.report), args.attribution_random_coverage_report)
                print(f"Verified robust calibration risk across {count} labelled routing tables")
            return 0
        if args.study == "attribution-random-coverage":
            from .attribution_random_coverage_study import evidence, verify_attribution_random_coverage
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.attribution_uncertain_coverage_report))
                print(f"Wrote randomized coverage evidence to {args.output}")
            else:
                count = verify_attribution_random_coverage(read_validation(args.report), args.attribution_uncertain_coverage_report)
                print(f"Verified randomized coverage risk across {count} labelled routing tables")
            return 0
        if args.study == "attribution-uncertain-coverage":
            from .attribution_uncertain_coverage_study import evidence, verify_attribution_uncertain_coverage
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.attribution_live_coverage_report))
                print(f"Wrote uncertain selector coverage evidence to {args.output}")
            else:
                count = verify_attribution_uncertain_coverage(read_validation(args.report), args.attribution_live_coverage_report)
                print(f"Verified coverage guarantees across {count} nondeterministic routing tables")
            return 0
        if args.study == "attribution-live-coverage":
            from .attribution_live_coverage_study import evidence, verify_attribution_live_coverage
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.attribution_blind_coverage_report))
                print(f"Wrote continuous selector coverage evidence to {args.output}")
            else:
                count = verify_attribution_live_coverage(read_validation(args.report), args.attribution_blind_coverage_report)
                print(f"Verified continuous selector coverage across {count} calibration cases")
            return 0
        if args.study == "attribution-blind-coverage":
            from .attribution_blind_coverage_study import evidence, verify_attribution_blind_coverage
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.attribution_coverage_report))
                print(f"Wrote blind selector coverage evidence to {args.output}")
            else:
                count = verify_attribution_blind_coverage(read_validation(args.report), args.attribution_coverage_report)
                print(f"Verified blind selector coverage across {count} routing and receipt cases")
            return 0
        if args.study == "attribution-coverage":
            from .attribution_coverage_study import evidence, verify_attribution_coverage
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.attribution_calibration_report))
                print(f"Wrote local coverage evidence to {args.output}")
            else:
                count = verify_attribution_coverage(read_validation(args.report), args.attribution_calibration_report)
                print(f"Verified local coverage across {count} routing and entry cases")
            return 0
        if args.study == "attribution-calibration":
            from .attribution_calibration_study import evidence, verify_attribution_calibration
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.attribution_latch_report))
                print(f"Wrote receipt calibration evidence to {args.output}")
            else:
                count = verify_attribution_calibration(read_validation(args.report), args.attribution_latch_report)
                print(f"Verified receipt calibration across {count} hidden profiles")
            return 0
        if args.study == "attribution-latch":
            from .attribution_latch_study import evidence, verify_attribution_latch
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.attribution_clock_report))
                print(f"Wrote local attribution maintenance evidence to {args.output}")
            else:
                count = verify_attribution_latch(read_validation(args.report), args.attribution_clock_report)
                print(f"Verified local attribution maintenance across {count} receipt channels")
            return 0
        if args.study == "attribution-clock":
            from .attribution_clock_study import evidence, verify_attribution_clock
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.attribution_invariants_report))
                print(f"Wrote rewrite clock evidence to {args.output}")
            else:
                count = verify_attribution_clock(read_validation(args.report), args.attribution_invariants_report)
                print(f"Verified clock-sensitive attribution across {count} revision tables")
            return 0
        if args.study == "attribution-invariants":
            from .attribution_invariants_study import evidence, verify_attribution_invariants
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.attribution_transfer_report))
                print(f"Wrote attribution invariant evidence to {args.output}")
            else:
                count = verify_attribution_invariants(read_validation(args.report), args.attribution_transfer_report)
                print(f"Verified attribution invariants across {count} joint revision tables")
            return 0
        if args.study == "attribution-transfer":
            from .attribution_transfer_study import evidence, verify_attribution_transfer
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.attribution_memory_report))
                print(f"Wrote attribution transfer evidence to {args.output}")
            else:
                count = verify_attribution_transfer(read_validation(args.report), args.attribution_memory_report)
                print(f"Verified transfer across {count} revision relations")
            return 0
        if args.study == "attribution-memory":
            from .attribution_memory_study import evidence, verify_attribution_memory
            from .validation import read_validation, write_validation

            inputs = args.causal_attribution_report, args.native_attribution_report
            if args.command == "run":
                write_validation(args.output, evidence(*inputs))
                print(f"Wrote task-dependent attribution memory evidence to {args.output}")
            else:
                count = verify_attribution_memory(read_validation(args.report), *inputs)
                print(f"Verified task-dependent attribution memory across {count} task contracts")
            return 0
        if args.study == "framework-native-attribution":
            from .framework_native_attribution_study import evidence, verify_native_attribution
            from .validation import read_validation, write_validation

            if args.upstream is None:
                parser.error("--study framework-native-attribution requires --upstream")
            inputs = args.causal_attribution_report, args.upstream
            if args.command == "run":
                write_validation(args.output, evidence(*inputs))
                print(f"Wrote native causal attribution evidence to {args.output}")
            else:
                count = verify_native_attribution(read_validation(args.report), *inputs)
                print(f"Verified {count} native protected attribution cases")
            return 0
        if args.study == "causal-attribution":
            from .causal_attribution_study import evidence, verify_causal_attribution
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.reference_frame_report))
                print(f"Wrote causal attribution evidence to {args.output}")
            else:
                bounds = verify_causal_attribution(read_validation(args.report), args.reference_frame_report)
                print(f"Verified worst-case measurement bounds {bounds}")
            return 0
        if args.study == "reference-frame":
            from .reference_frame_study import evidence, verify_reference_frame
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.research_closure_report))
                print(f"Wrote reference-frame evidence to {args.output}")
            else:
                count = verify_reference_frame(read_validation(args.report), args.research_closure_report)
                print(f"Verified reference-frame invariance across {count} games")
            return 0
        if args.study == "research-closure":
            from .research_closure_study import evidence, verify_research_closure
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.task_revision_report))
                print(f"Wrote unified self-model evidence to {args.output}")
            else:
                count = verify_research_closure(read_validation(args.report), args.task_revision_report)
                print(f"Verified unified self-model synthesis across {count} games")
            return 0
        if args.study == "task-revision":
            from .task_revision_study import evidence, verify_task_revision
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.task_passive_report))
                print(f"Wrote self-model maintenance evidence to {args.output}")
            else:
                count = verify_task_revision(read_validation(args.report), args.task_passive_report)
                print(f"Verified self-model maintenance across {count} rewrite configurations")
            return 0
        if args.study == "task-passive":
            from .task_passive_study import evidence, verify_task_passive
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.task_live_report))
                print(f"Wrote passive self-model formation evidence to {args.output}")
            else:
                count = verify_task_passive(read_validation(args.report), args.task_live_report)
                print(f"Verified exact passive formation under {count} ambient schedules")
            return 0
        if args.study == "task-live":
            from .task_live_study import evidence, verify_task_live
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.task_discovery_report))
                print(f"Wrote continuous self-model discovery evidence to {args.output}")
            else:
                count = verify_task_live(read_validation(args.report), args.task_discovery_report)
                print(f"Verified self-model formation without reset for {count} finite bodies")
            return 0
        if args.study == "task-discovery":
            from .task_discovery_study import evidence, verify_task_discovery
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.task_transfer_report))
                print(f"Wrote black-box self-model discovery evidence to {args.output}")
            else:
                count = verify_task_discovery(read_validation(args.report), args.task_transfer_report)
                print(f"Verified exact black-box discovery for {count} finite bodies")
            return 0
        if args.study == "task-transfer":
            from .task_transfer_study import evidence, verify_task_transfer
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.task_sequence_report))
                print(f"Wrote frozen predictive transfer evidence to {args.output}")
            else:
                count = verify_task_transfer(read_validation(args.report), args.task_sequence_report)
                print(f"Verified exact predictive partitions and transfer for {count} finite plants")
            return 0
        if args.study == "task-sequence":
            from .task_sequence_study import evidence, verify_task_sequence
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.task_memory_report))
                print(f"Wrote sequential preparation and control evidence to {args.output}")
            else:
                count = verify_task_sequence(read_validation(args.report), args.task_memory_report)
                print(f"Verified exact preparation and feedback frontiers for {count} finite plants")
            return 0
        if args.study == "task-memory":
            from .task_memory_study import evidence, verify_task_memory
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.task_formation_report))
                print(f"Wrote finite task-memory evidence to {args.output}")
            else:
                count = verify_task_memory(read_validation(args.report), args.task_formation_report)
                print(f"Verified exact memory minima for {count} plants with a winning policy")
            return 0
        if args.study == "task-formation":
            from .task_formation_study import evidence, verify_task_formation
            from .validation import read_validation, write_validation

            if args.command == "run":
                write_validation(args.output, evidence(args.native_recovery_report))
                print(f"Wrote task-formation evidence to {args.output}")
            else:
                count = verify_task_formation(read_validation(args.report), args.native_recovery_report)
                print(f"Verified task-formation ranks and obstructions for {count} finite plants")
            return 0
        if args.study == "framework-native-recovery":
            from .framework_native_recovery_study import evidence, verify_native_recovery
            from .validation import read_validation, write_validation

            if args.upstream is None:
                parser.error("--study framework-native-recovery requires --upstream")
            inputs = args.framework_report, args.native_exploration_report, args.upstream
            if args.command == "run":
                write_validation(args.output, evidence(*inputs))
                print(f"Wrote diagnosis-driven native recovery evidence to {args.output}")
            else:
                count = verify_native_recovery(read_validation(args.report), *inputs)
                print(f"Verified {count} availability cases and native recovery deployments")
            return 0
        if args.study == "framework-native-exploration":
            from .framework_native_exploration_study import evidence, verify_native_exploration
            from .validation import read_validation, write_validation

            if args.upstream is None:
                parser.error("--study framework-native-exploration requires --upstream")
            inputs = args.framework_report, args.native_formation_report, args.upstream
            if args.command == "run":
                write_validation(args.output, evidence(*inputs))
                print(f"Wrote single-start native exploration evidence to {args.output}")
            else:
                count = verify_native_exploration(read_validation(args.report), *inputs)
                print(f"Verified self-induced exploration and {count} prewired native deployments")
            return 0
        if args.study == "framework-native-formation":
            from .framework_native_formation_study import evidence, verify_native_formation
            from .validation import read_validation, write_validation

            if args.upstream is None:
                parser.error("--study framework-native-formation requires --upstream")
            inputs = args.framework_report, args.native_queue_report, args.upstream
            if args.command == "run":
                write_validation(args.output, evidence(*inputs))
                print(f"Wrote native policy formation evidence to {args.output}")
            else:
                count = verify_native_formation(read_validation(args.report), *inputs)
                print(f"Verified native formation and {count} direct queued deployments")
            return 0
        if args.study == "framework-native-queue-control":
            from .framework_native_queue_control_study import evidence, verify_native_queue
            from .validation import read_validation, write_validation

            if args.upstream is None:
                parser.error("--study framework-native-queue-control requires --upstream")
            inputs = args.framework_report, args.native_admission_report, args.native_noise_report, args.upstream
            if args.command == "run":
                write_validation(args.output, evidence(*inputs))
                print(f"Wrote composed native queue control evidence to {args.output}")
            else:
                count = verify_native_queue(read_validation(args.report), *inputs)
                print(f"Verified {count} composed fault placements and live native queue cases")
            return 0
        if args.study == "framework-native-noise":
            from .framework_native_noise_study import evidence, verify_native_noise
            from .validation import read_validation, write_validation

            if args.upstream is None:
                parser.error("--study framework-native-noise requires --upstream")
            if args.command == "run":
                report = evidence(args.framework_report, args.native_control_report, args.noise_report, args.upstream)
                write_validation(args.output, report)
                print(f"Wrote primitive IC noise evidence to {args.output}")
            else:
                count = verify_native_noise(read_validation(args.report), args.framework_report,
                                            args.native_control_report, args.noise_report, args.upstream)
                print(f"Verified {count} paired fault placements and exact native frame evidence")
            return 0
        if args.study == "framework-native-control":
            from .framework_native_control_study import evidence, verify_native_control
            from .validation import read_validation, write_validation

            if args.upstream is None:
                parser.error("--study framework-native-control requires --upstream")
            if args.command == "run":
                report = evidence(args.framework_report, args.native_admission_report, args.upstream)
                write_validation(args.output, report)
                print(f"Wrote staged primitive IC control evidence to {args.output}")
            else:
                count = verify_native_control(read_validation(args.report), args.framework_report,
                                              args.native_admission_report, args.upstream)
                print(f"Verified {count} native physical guard cases and staged control evidence")
            return 0
        if args.study == "framework-native-admission":
            from .framework_native_admission_study import evidence, verify_native_admission
            from .validation import read_validation, write_validation

            if args.upstream is None:
                parser.error("--study framework-native-admission requires --upstream")
            if args.command == "run":
                report = evidence(args.framework_report, args.fair_admission_report, args.upstream)
                write_validation(args.output, report)
                print(f"Wrote primitive IC admission evidence to {args.output}")
            else:
                count = verify_native_admission(read_validation(args.report), args.framework_report,
                                                args.fair_admission_report, args.upstream)
                print(f"Verified {count} primitive IC admission graphs and append certificates")
            return 0
        if args.study == "framework-fair-admission":
            from .framework_fair_admission_study import evidence, verify_admission
            from .validation import read_validation, write_validation

            if args.command == "run":
                report = evidence(args.framework_report, args.local_progress_report, execute=True)
                write_validation(args.output, report)
                print(f"Wrote fair local admission evidence to {args.output}")
            else:
                count = verify_admission(read_validation(args.report), args.framework_report, args.local_progress_report)
                print(f"Verified {count} local admission and bypass cases")
            return 0
        if args.study == "framework-local-progress":
            from .framework_local_progress_study import evidence, verify_progress
            from .validation import read_validation, write_validation

            if args.command == "run":
                report = evidence(args.framework_report, args.permit_report, execute=True)
                write_validation(args.output, report)
                print(f"Wrote local progress evidence to {args.output}")
            else:
                count = verify_progress(read_validation(args.report), args.framework_report, args.permit_report)
                print(f"Verified {count} continuing unrelated-change cases and local progress controls")
            return 0
        if args.study == "framework-permit":
            from .framework_permit_study import evidence, verify_permit
            from .validation import read_validation, write_validation

            if args.command == "run":
                report = evidence(args.framework_report, args.local_check_report, execute=True)
                write_validation(args.output, report)
                print(f"Wrote revocable permit evidence to {args.output}")
            else:
                count = verify_permit(read_validation(args.report), args.framework_report, args.local_check_report)
                print(f"Verified {count} body histories and short atomic commits")
            return 0
        if args.study == "framework-local-check":
            from .framework_local_check_study import evidence, verify_local_check
            from .validation import read_validation, write_validation

            if args.command == "run":
                report = evidence(args.framework_report, args.drift_report, execute=True)
                write_validation(args.output, report)
                print(f"Wrote local physical guard evidence to {args.output}")
            else:
                count = verify_local_check(read_validation(args.report), args.framework_report, args.drift_report)
                print(f"Verified {count} body histories plus noisy local-guard tests")
            return 0
        if args.study == "framework-drift":
            from .framework_drift_study import evidence, verify_drift
            from .validation import read_validation, write_validation

            if args.command == "run":
                report = evidence(args.framework_report, args.noise_report, execute=True)
                write_validation(args.output, report)
                print(f"Wrote versioned body-control evidence to {args.output}")
            else:
                count = verify_drift(read_validation(args.report), args.framework_report, args.noise_report)
                print(f"Verified {count} revision cases and noisy matched interventions")
            return 0
        if args.study == "framework-noise":
            from .framework_noise_study import evidence, verify_noise
            from .validation import read_validation, write_validation

            if args.command == "run":
                report = evidence(args.framework_report, execute=True)
                write_validation(args.output, report)
                print(f"Wrote all-seed bounded-fault evidence to {args.output}")
            else:
                count = verify_noise(read_validation(args.report), args.framework_report)
                print(f"Verified {count} noisy sensor cases and the all-seed refinement")
            return 0
        if args.study in ("framework", "framework-trace"):
            from .framework_study import build_framework, verify_framework, verify_trace
            from .validation import read_validation, write_validation

            if args.study == "framework-trace":
                count = verify_trace(read_validation(args.report))
                print(f"Verified {count} framework attempts in {args.report}")
                return 0
            if args.upstream is None:
                parser.error("--study framework requires --upstream")
            if args.command == "run":
                evidence = build_framework(args.upstream)
                write_validation(args.output, evidence)
                print(f"Wrote {evidence['summary']['seed_classes']} seed classes per profile to {args.output}")
            else:
                summary = verify_framework(read_validation(args.report), args.upstream)
                print(f"Verified {summary['seed_classes']} seed classes per profile and primitive IC")
            return 0
        if args.study == "origin-extension":
            from .origin_extension import build_extension, verify_extension
            from .validation import read_validation, write_validation

            if args.command == "run":
                evidence = build_extension(args.origin_report)
                write_validation(args.output, evidence)
                print(f"Wrote {len(evidence['runs'])} new-seed runs and interface counts to {args.output}")
            else:
                count = verify_extension(read_validation(args.report), args.origin_report)
                print(f"Verified {count} new-seed evaluations and interface counts in {args.report}")
            return 0
        if args.study in ("origin-audit", "origin-trace"):
            from .origin_audit import build_origin_audit, verify_origin_audit, verify_origin_trace
            from .validation import read_validation, write_validation

            if args.command == "run":
                evidence = build_origin_audit(args.origin_report)
                write_validation(args.output, evidence)
                print(f"Wrote checkpoints for {evidence['summary']['evaluations']} evaluations to {args.output}")
            else:
                audit = verify_origin_trace if args.study == "origin-trace" else verify_origin_audit
                count = audit(read_validation(args.report), args.origin_report)
                print(f"Independently verified {count} origin evaluations in {args.report}")
            return 0
        if args.study == "origin":
            from .origin import generate_origin_report, verify_origin_report
            from .validation import read_validation, write_validation

            if args.command == "run":
                evidence = generate_origin_report()
                write_validation(args.output, evidence)
                print(f"Wrote {len(evidence['runs'])} origin runs to {args.output}")
            else:
                count = verify_origin_report(read_validation(args.report))
                print(f"Verified {count} origin runs and exact circuit censuses in {args.report}")
            return 0
        if args.study == "validation":
            from .validation import build_report, read_validation, verify_validation, write_validation

            if args.upstream is None:
                parser.error("--study validation requires --upstream")
            if args.command == "run":
                evidence = build_report(args.upstream)
                write_validation(args.output, evidence)
                print(f"Wrote {evidence['summary']['total_trials']} validation trials to {args.output}")
            else:
                count = verify_validation(read_validation(args.report), args.upstream)
                print(f"Verified {count} primary conditions and auxiliary witnesses in {args.report}")
            return 0
        if args.command == "run":
            report = generate_formation_report() if args.study == "formation" else generate_report()
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(encode_report(report), encoding="utf-8", newline="\n")
            description = (
                "formation evidence" if args.study == "formation" else f"{len(report['cases'])} cases"
            )
            print(f"Wrote {description} to {args.output}")
        else:
            report = read_report(args.report)
            if args.study == "formation":
                count = verify_formation_report(report)
                print(f"Verified {count} local update tables and finite diagnosis in {args.report}")
            else:
                count = verify_report(report)
                print(f"Verified {count} cases and their complete traces in {args.report}")
    except (OSError, ValueError, RecursionError, KeyError, TypeError, IndexError, CalledProcessError) as error:
        print(f"{args.command}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

import argparse
import json
import sys
from pathlib import Path

from .documents import DocumentError, read_document


def summary(report: dict) -> str:
    counts = report["counts"]
    lines = [
        f"Score: {report['overall_score']:.1f} / 100 ({report['label']})",
        f"Requirements: {counts['covered']} covered, {counts['partial']} partial, "
        f"{counts['missing']} missing",
    ]
    fit = report.get("trained_fit")
    if fit:
        lines.append(
            f"Trained classifier: {fit['label']} "
            f"({fit['probabilities'][fit['label']]:.0%}, {fit['model']})"
        )
    lines.append("Missing qualifications:")
    lines += [f"  - {m}" for m in report["missing_qualifications"]] or ["  (none)"]
    return "\n".join(lines)


def run_analyze(args) -> int:
    try:
        resume = read_document(args.resume)
        job = read_document(args.job)
    except DocumentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    from .data import load_skill_dictionary
    from .extract import load_nlp
    from .match import load_models
    from .report import Config, analyze

    report = analyze(
        resume,
        job,
        models=load_models(),
        nlp=load_nlp(),
        skills=load_skill_dictionary(),
        cfg=Config.load(),
    )
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(summary(report))
    return 0


def run_evaluate(args) -> int:
    from .evaluate import run

    run(
        sample=args.sample,
        seed=args.seed,
        out_dir=Path(args.out_dir),
        tune=args.tune,
        no_overlap=args.no_overlap,
    )
    return 0


def run_experiment(args) -> int:
    from . import experiments

    out_dir = args.out_dir or ("results/no_overlap" if args.no_overlap else "results/experiments")
    experiments.run(
        args.name,
        out_dir=Path(out_dir),
        skip_training=args.skip_training,
        no_overlap=args.no_overlap,
    )
    return 0


def run_errors(args) -> int:
    from . import errors

    groups = errors.run(out_dir=Path(args.out_dir), no_overlap=args.no_overlap)
    print(groups.to_string(index=False))
    return 0


def run_serve(args) -> int:
    import uvicorn

    uvicorn.run("ats_analyzer.api:app", host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    from .experiments import EXPERIMENTS

    parser = argparse.ArgumentParser(prog="ats", description="Resume and job description matcher")
    sub = parser.add_subparsers(dest="command", required=True)

    a = sub.add_parser("analyze", help="match one resume against one job description")
    a.add_argument("resume", help="resume file (.txt or .pdf)")
    a.add_argument("job", help="job description file (.txt or .pdf)")
    a.add_argument("--out", help="write the full JSON report here")
    a.set_defaults(func=run_analyze)

    e = sub.add_parser("evaluate", help="compare every stage on the benchmark datasets")
    e.add_argument("--sample", type=int, default=None, help="test pairs to sample (default: all)")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out-dir", default="results")
    e.add_argument("--tune", action="store_true", help="re-select thresholds on the train split")
    e.add_argument(
        "--no-overlap", action="store_true", help="test on resumes never seen in training"
    )
    e.set_defaults(func=run_evaluate)

    x = sub.add_parser("experiment", help="run one named experiment and save its record")
    x.add_argument("name", choices=sorted(EXPERIMENTS))
    x.add_argument("--out-dir", default=None)
    x.add_argument("--skip-training", action="store_true", help="evaluate a saved model only")
    x.add_argument(
        "--no-overlap", action="store_true", help="test on resumes never seen in training"
    )
    x.set_defaults(func=run_experiment)

    t = sub.add_parser("train", help="fine-tune the BGE-reranker fit classifier used by the app")
    t.add_argument("--out-dir", default=None)
    t.add_argument("--skip-training", action="store_true", help="evaluate the saved model only")
    t.add_argument(
        "--no-overlap", action="store_true", help="test on resumes never seen in training"
    )
    t.set_defaults(func=run_experiment, name="finetune_bge_reranker")

    r = sub.add_parser("errors", help="list the test pairs the pipeline gets wrong, by group")
    r.add_argument("--out-dir", default="results")
    r.add_argument(
        "--no-overlap", action="store_true", help="test on resumes never seen in training"
    )
    r.set_defaults(func=run_errors)

    s = sub.add_parser("serve", help="run the web API and the built frontend")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=run_serve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

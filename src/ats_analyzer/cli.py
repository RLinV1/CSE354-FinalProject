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

    run(sample=args.sample, seed=args.seed, out_dir=Path(args.out_dir), tune=args.tune)
    return 0


def run_gold_candidates(args) -> int:
    from . import data
    from .evaluate import GOLD_TEMPLATE_PATH, build_gold_candidates, compute_raws, select_gold_pairs
    from .match import model_tag

    test = data.load_fit_pairs("test", seed=args.seed)
    pairs = select_gold_pairs(test, args.pairs, args.seed)
    cache = Path(args.out_dir) / "cache" / model_tag() / f"gold_{len(pairs)}.pkl"
    raws = compute_raws(pairs, cache, variants=("raw",))
    pair_ids = [int(i) for i in pairs.index]
    rows = build_gold_candidates(raws, GOLD_TEMPLATE_PATH, args.target, args.seed, pair_ids)
    print(
        f"Wrote {rows} candidate requirement pairs from {len(pairs)} pairs to {GOLD_TEMPLATE_PATH}"
    )
    return 0


def run_experiment(args) -> int:
    from . import experiments

    experiments.run(args.name, out_dir=Path(args.out_dir), skip_training=args.skip_training)
    return 0


def run_bootstrap(args) -> int:
    from . import bootstrap

    bootstrap.run(Path(args.dir), args.n, args.seed)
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
    e.set_defaults(func=run_evaluate)

    g = sub.add_parser("gold-candidates", help="write requirement pairs to label by hand")
    g.add_argument("--pairs", type=int, default=70, help="test pairs to draw requirements from")
    g.add_argument("--target", type=int, default=250, help="requirement pairs to write")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out-dir", default="results", help="where the model cache lives")
    g.set_defaults(func=run_gold_candidates)

    x = sub.add_parser("experiment", help="run one named experiment and save its record")
    x.add_argument("name", choices=sorted(EXPERIMENTS))
    x.add_argument("--out-dir", default="results/experiments")
    x.add_argument("--skip-training", action="store_true", help="evaluate a saved model only")
    x.set_defaults(func=run_experiment)

    b = sub.add_parser("bootstrap", help="bootstrap intervals and paired differences")
    b.add_argument("--n", type=int, default=2000, help="resamples")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--dir", default="results/predictions", help="folder of predictions CSVs")
    b.set_defaults(func=run_bootstrap)

    t = sub.add_parser("train", help="fine-tune the ModernBERT fit classifier used by the app")
    t.add_argument("--out-dir", default="results/experiments")
    t.add_argument("--skip-training", action="store_true", help="evaluate the saved model only")
    t.set_defaults(func=run_experiment, name="finetune_modernbert_nli")

    s = sub.add_parser("serve", help="run the web API and the built frontend")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=run_serve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

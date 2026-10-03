"""Entry point: python -m a2_eval --help."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import load_config


def main(argv=None):
    p = argparse.ArgumentParser(description="GLIM rebuttal A2: actual GOFA generation on frozen official text graphs")
    sub = p.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor", help="Imports, local file presence, CUDA/BF16/INT8 probe; no model loading")
    doctor.add_argument("--config")
    doctor.add_argument("--require-cuda", action="store_true")
    models = sub.add_parser("models", help="Explicit opt-in official HF model downloads")
    models.add_argument("--config", required=True)
    models.add_argument("--tokenizer-only", action="store_true", help="Prepare data without downloading base weights or LoRA/checkpoints")
    models.add_argument("--revision", default="main")
    models.add_argument("--gofa-revision", default="main")
    models.add_argument("--icae-revision", default="main")
    prepare = sub.add_parser("prepare", help="Freeze official data using all paths/sampling settings from config")
    prepare.add_argument("--config", required=True)
    prepare.add_argument("--allow-download", action="store_true")
    prepare.add_argument("--overwrite", action="store_true")
    prepare.add_argument("--limit", type=int, default=0)
    inspect = sub.add_parser("inspect", help="Inspect frozen data and configured tokenizer")
    inspect.add_argument("--config", required=True)
    for name in ("cache", "run", "scan", "trace"):
        parser = sub.add_parser(name)
        parser.add_argument("--config", required=True)
        parser.add_argument("--limit", type=int, default=0, help="First N frozen samples; 0=all; never resamples")
        if name == "cache":
            parser.add_argument("--quantize", action="store_true", help="Also build canonical base-only M4K2V2 payloads")
        else:
            parser.add_argument("--output-dir", required=True)
            parser.add_argument("--execution", choices=("native", "software"), default="native")
            parser.add_argument("--cache-storage", choices=("disk", "host_dram"), default="disk")
            if name != "trace":
                parser.add_argument("--backend", default="GPU-G")
                parser.add_argument("--precision", default="BF16-Full")
                parser.add_argument("--warmup", type=int, default=2)
                parser.add_argument("--repeats", type=int, default=3)
                if name == "run":
                    parser.add_argument("--max-new-tokens", type=int)
                else:
                    parser.add_argument("--lengths", type=int, nargs="+", default=[8, 32, 128, 256, 512])
    report = sub.add_parser("report", help="Aggregate complete requests.jsonl files; optionally plot")
    report.add_argument("--inputs", nargs="+", required=True)
    report.add_argument("--output-dir", required=True)
    report.add_argument("--plot", action="store_true")
    handoff = sub.add_parser("handoff", help="Export measured workload plus existing GOFA traces to simulator")
    handoff.add_argument("--inputs", nargs="+", required=True)
    handoff.add_argument("--trace-map", required=True)
    handoff.add_argument("--output", required=True)
    template = sub.add_parser("simulator-template", help="Write null-valued external simulator result schema")
    template.add_argument("--handoff", required=True)
    template.add_argument("--output", required=True)
    imp = sub.add_parser("import-simulator", help="Validate external provenance; never compute fabricated PIM times")
    imp.add_argument("--inputs", nargs="+", required=True)
    imp.add_argument("--results", required=True)
    imp.add_argument("--handoff", required=True)
    imp.add_argument("--output-dir", required=True)
    args = p.parse_args(argv)
    cfg = load_config(args.config) if getattr(args, "config", None) else None
    if args.command == "doctor":
        from .doctor import diagnose
        if not diagnose(cfg, args.require_cuda):
            raise SystemExit(1)
    elif args.command == "models":
        from .models import download_models
        print(json.dumps(download_models(cfg, args.revision, args.gofa_revision, args.icae_revision, args.tokenizer_only), indent=2))
    elif args.command == "prepare":
        from .data import prepare_dataset
        options = dict(cfg, output=cfg["samples"], tokenizer=cfg["model_dir"], limit=args.limit)
        print(json.dumps(prepare_dataset(options, args.allow_download, args.overwrite), indent=2, ensure_ascii=False))
    elif args.command == "inspect":
        from .data import inspect_dataset
        print(json.dumps(inspect_dataset(cfg["samples"], cfg["model_dir"]), indent=2, ensure_ascii=False))
    elif args.command == "cache":
        from .cache import build_cache
        build_cache(cfg, args.limit, args.quantize)
    elif args.command in {"run", "scan"}:
        from .runner import run
        run(cfg, backend=args.backend, precision=args.precision, execution=args.execution, limit=args.limit,
            lengths=args.lengths if args.command == "scan" else None,
            max_new_tokens=getattr(args, "max_new_tokens", None), warmup=args.warmup, repeats=args.repeats,
            output_dir=args.output_dir, cache_storage=args.cache_storage)
    elif args.command == "trace":
        from .traces import export_traces
        export_traces(cfg, args.output_dir, args.limit, args.execution, args.cache_storage)
    else:
        from .common import dump_json
        from .reporting import plot_reports, read_jsonl, write_reports
        if args.command == "simulator-template":
            from .simulator import result_template
            dump_json(args.output, result_template(args.handoff))
            return
        records = [r for path in args.inputs for r in read_jsonl(path)]
        if args.command == "report":
            write_reports(records, args.output_dir, {"input_files": args.inputs})
            if args.plot:
                plot_reports(records, args.output_dir)
        elif args.command == "handoff":
            from .simulator import export_simulator_trace
            export_simulator_trace(records, args.output, trace_paths=json.loads(Path(args.trace_map).read_text()))
        elif args.command == "import-simulator":
            from .simulator import import_simulator_results
            imported = import_simulator_results(args.results, records, handoff_path=args.handoff)
            write_reports(records + imported, args.output_dir, {"simulator_results": args.results})


if __name__ == "__main__":
    main()

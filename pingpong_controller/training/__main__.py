"""One entrypoint for resolving, planning, running and inspecting experiments."""

import argparse
import json
from pathlib import Path
import re
import sys

from .artifacts import render_report, run_lock
from .audit import audit
from .config import Experiment
from .runner import default_run_id, evaluate, plan, preflight, repository_root, run


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("resolve", "plan", "check", "run"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--set", dest="overrides", action="append", default=[], metavar="FIELD=TOML_VALUE")
        if name != "resolve":
            command.add_argument("--python", default=sys.executable)
        if name in ("plan", "run"):
            command.add_argument("--runs-dir", type=Path, default=Path("runs"))
            command.add_argument("--run-id")
    for name in ("evaluate", "report"):
        command = commands.add_parser(name)
        command.add_argument("--run-dir", type=Path, required=True)
        if name == "evaluate":
            command.add_argument("--python", default=sys.executable)
    commands.add_parser("audit")
    args = parser.parse_args(argv)
    try:
        if args.command == "report":
            directory = args.run_dir.resolve()
            with run_lock(directory):
                print(render_report(directory))
            return 0
        if args.command == "evaluate":
            print(evaluate(args.run_dir.resolve(), args.python))
            return 0
        root = repository_root()
        if args.command == "audit":
            print(json.dumps(audit(root), indent=2, ensure_ascii=False))
            return 0
        config = Experiment.load(args.config, root=root, overrides=args.overrides)
        if args.command == "resolve":
            print(json.dumps({"config": config.to_dict(), "config_sha256": config.fingerprint,
                              "sources": config.provenance}, indent=2, ensure_ascii=False))
            return 0
        if args.command == "check":
            result = preflight(config, root, args.python)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0 if result["ok"] else 1
        run_id = args.run_id or default_run_id(config)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", run_id):
            raise ValueError("run-id must be a directory name without separators")
        directory = (args.runs_dir / run_id).resolve()
        if args.command == "plan":
            print(json.dumps(plan(config, root, directory, args.python), indent=2, ensure_ascii=False))
        else:
            print(run(config, root, directory, args.python))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

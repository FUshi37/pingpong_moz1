"""Plan, preflight, freeze, execute and evaluate an experiment."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

from .artifacts import (config_fingerprint, evaluation_summary, file_record, now,
                        run_lock, sha256, write_json)
from .backends import BACKENDS, SIM_RELATIVE, argument_schema
from .config import Experiment
from .snapshot import freeze_source


def repository_root() -> Path:
    for root in (Path.cwd().resolve(), *Path.cwd().resolve().parents, Path(__file__).resolve().parents[2]):
        if (root / "package.xml").is_file() and (root / "pingpong_controller/training").is_dir():
            return root
    raise ValueError("Run from a pingpong_controller checkout")


def xml_assets(xml: Path) -> list[Path]:
    """Resolve MuJoCo XML includes and file assets before creating a run."""
    files = set()

    def visit(path: Path):
        path = path.resolve()
        if path in files:
            return
        if not path.is_file():
            raise ValueError(f"Missing simulation asset: {path}")
        files.add(path)
        document = ET.parse(path).getroot()
        compiler = document.find("compiler")
        meshdir = "" if compiler is None else compiler.get("meshdir", "")
        texturedir = "" if compiler is None else compiler.get("texturedir", "")
        for node in document.iter():
            filename = node.get("file")
            if not filename:
                continue
            if node.tag == "include":
                visit(path.parent / filename)
                continue
            directory = meshdir if node.tag == "mesh" else texturedir if node.tag == "texture" else ""
            asset = (path.parent / directory / filename).resolve()
            if not asset.is_file():
                raise ValueError(f"Missing simulation asset: {asset}")
            files.add(asset)
    visit(xml)
    return sorted(files)


def plan(config: Experiment, root: Path, run_dir: Path, python: str = sys.executable) -> dict:
    backend = BACKENDS[config.backend]
    command = [python, "-u", *(["-m", backend.module] if backend.module else [str(root / backend.source)]),
               *config.training_arguments(root, run_dir / "training")]
    return {"schema_version": 1, "config_sha256": config.fingerprint,
            "configuration": config.provenance,
            "run_dir": str(run_dir), "training_command": command,
            "evaluation": config.to_dict()["evaluation"],
            "host_memory_guard": config.runtime.host_memory_guard,
            "note": "Execution freezes sources and parent checkpoints and authenticates declared inputs; no process has been started."}


def environment(config: Experiment, run_dir: Path, *, wandb_root: Path | None = None) -> dict[str, str]:
    wandb_mode = config.training.get("wandb_mode", "online")
    if os.environ.get("WANDB_DISABLED", "false").lower() not in ("false", "0", ""):
        raise ValueError("Inherited W&B disabled overrides are forbidden for actual training")
    if wandb_mode == "online" and os.environ.get("WANDB_MODE", "online") != "online":
        raise ValueError("Inherited W&B offline/disabled overrides are forbidden for actual training")
    env = dict(os.environ)
    for name in list(env):
        if name.startswith(("CUDA_", "JAX_", "XLA_", "OMP_", "OPENBLAS_", "GUARD_", "MUJOCO_")):
            env.pop(name)
    for name in ("WANDB_RUN_ID", "WANDB_RESUME", "WANDB_NAME", "WANDB_DISABLED", "PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    for name in ("WANDB_DIR", "WANDB_CACHE_DIR", "WANDB_DATA_DIR", "WANDB_CONFIG_DIR", "PINGPONG_WANDB_TEMP_ROOT",
                 "PINGPONG_RESOLVED_CONFIG", "PINGPONG_CONFIG_SHA256"):
        env.pop(name, None)
    env.update({"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1", "WANDB_DISABLE_CODE": "true", "WANDB_MODE": wandb_mode,
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
    env.update(config.runtime.environment)
    env["JAX_PLATFORMS"] = config.runtime.device
    env["CUDA_VISIBLE_DEVICES"] = config.runtime.cuda_visible_devices if config.runtime.device == "cuda" else ""
    env["PINGPONG_RESOLVED_CONFIG"] = str((run_dir / "config.resolved.json").resolve())
    env["PINGPONG_CONFIG_SHA256"] = config.fingerprint
    if wandb_root is not None:
        env["PINGPONG_WANDB_TEMP_ROOT"] = str(wandb_root)
        env["TMPDIR"] = str(wandb_root / "tmp")
        for variable, directory in (("WANDB_DIR", "runs"), ("WANDB_CACHE_DIR", "cache"),
                                    ("WANDB_DATA_DIR", "data"), ("WANDB_CONFIG_DIR", "config")):
            env[variable] = str(wandb_root / directory)
    env["MPLCONFIGDIR"] = str(run_dir / "training" / "matplotlib")
    return env


def create_wandb_temp(repo_root: Path) -> Path:
    """Create a private cache outside the repository, independent of TMPDIR."""
    root = Path(tempfile.mkdtemp(prefix="pingpong-wandb-", dir="/tmp"))
    if root.is_relative_to(repo_root.resolve()):
        root.rmdir()
        raise ValueError("W&B temporary data must stay outside the repository")
    for name in ("runs", "cache", "data", "config", "receipts", "tmp"):
        (root / name).mkdir()
    return root


def finalize_wandb_temp(root: Path) -> dict:
    """Delete only after every managed session has confirmed cloud sync."""
    result = {"temporary_directory": str(root), "status": "pending_sync", "sessions": []}
    try:
        receipts = [json.loads(path.read_text()) for path in sorted((root / "receipts").glob("*.json"))]
        result["sessions"] = receipts
        if not receipts:
            if not any(path.is_file() for path in root.rglob("*")):
                shutil.rmtree(root)
                result["status"] = "empty_cleaned"
            return result
        known = {item["run_id"] for item in receipts if item["status"] == "synced"}
        histories = list(root.rglob("*.wandb"))
        unconfirmed = any(not path.name.startswith("run-") or path.stem[4:] not in known
                          for path in histories)
        if (all(item["status"] == "synced" for item in receipts) and not unconfirmed
                and not any((root / "receipts").glob("*.tmp"))):
            shutil.rmtree(root)
            result["status"] = "synced_cleaned"
    except (OSError, ValueError, KeyError, TypeError) as error:
        result["error"] = str(error)
    return result


def inspect_interpreter(python: str) -> dict:
    """Inspect distributions in the selected interpreter, without GPU imports."""
    probe = """from importlib import metadata
import json
import platform
versions, errors = {}, []
for name in ['numpy', 'jax', 'jaxlib', 'mujoco', 'mujoco-mjx', 'warp-lang', 'gymnasium']:
    try:
        versions[name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        errors.append(name)
optional = {}
for name in ['matplotlib', 'imageio', 'wandb', 'jax-cuda12-plugin', 'jax-cuda12-pjrt', 'nvidia-cudnn-cu12']:
    try:
        optional[name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        optional[name] = None
print(json.dumps(dict(python=platform.python_version(), versions=versions, missing=errors, optional_versions=optional)))
"""
    result = subprocess.run([python, "-c", probe], capture_output=True, text=True, check=False)
    if result.returncode:
        raise ValueError(f"Cannot inspect training interpreter: {result.stderr.strip()}")
    return json.loads(result.stdout)


def resume_progress_source(source: Path, backend_name: str) -> Path:
    backend=BACKENDS[backend_name]
    canonical=source.parent.parent/'progress.csv'
    if backend.module and canonical.is_file():return canonical
    return source.with_name(backend.progress)


def preflight(config: Experiment, root: Path, python: str = sys.executable) -> dict:
    """Check source options, immutable inputs and selected interpreter first."""
    config.validate()
    config.verify_sources(root)
    config.training_arguments(root, Path("/unused"))
    files = xml_assets((root / config.xml).resolve())
    if any(not path.is_relative_to(root) for path in files):
        raise ValueError("XML and its assets must live in the repository for source freezing")
    if config.resume:
        source = (root / Path(config.resume.checkpoint).expanduser()).resolve()
        if not source.is_file() or sha256(source) != config.resume.sha256:
            raise ValueError(f"Resume checkpoint is missing or its SHA-256 differs: {source}")
        if (BACKENDS[config.backend].module or config.resume.mode == "continue") and not resume_progress_source(source,config.backend).is_file():
            raise ValueError("Resume requires the source's matching progress CSV")
    inputs = []
    if config.backend == 'mjx':
        from pingpong_controller.tasks.two_arm_juggling.spec import training_input_specs
        for item in training_input_specs(config.training):
            path=(root/Path(item['path']).expanduser()).resolve()
            if not path.is_file() or sha256(path)!=item['sha256']:
                raise ValueError(f"Training input is missing or its SHA-256 differs: {item['option']}")
            inputs.append({'option':item['option'],'path':str(path),'sha256':item['sha256'],
                           'size_bytes':path.stat().st_size})
    schema = {} if BACKENDS[config.backend].module else argument_schema(root / BACKENDS[config.backend].source)
    for key, value in config.training.items():
        if key in schema and schema[key].kind == "Path":
            path = (root / Path(str(value)).expanduser()).resolve()
            if not path.is_file():
                raise ValueError(f"Missing training input {key}: {path}")
            inputs.append({"option": key, "path": str(path), "sha256": sha256(path),
                           "size_bytes": path.stat().st_size})
    dependencies = inspect_interpreter(python)
    errors = [f"Missing dependency: {name}" for name in dependencies["missing"]]
    if dependencies["optional_versions"]["wandb"] is None:
        errors.append("Training requires W&B online logging but wandb is not installed")
    import re
    requirement_files = [root / "requirements-rl-sim.txt", root / "requirements-rl-sim-cpu.txt"]
    for line in "\n".join(p.read_text() for p in requirement_files if p.is_file()).splitlines():
        match = re.fullmatch(r"([a-zA-Z0-9-]+)(?:\[[^]]+\])?==([^ #]+)", line)
        if match and match[1] in dependencies["versions"]:
            if dependencies["versions"][match[1]] != match[2]:
                errors.append(f"{match[1]} requires {match[2]}, found {dependencies['versions'][match[1]]}")
    gpu = None
    if config.runtime.device == "cuda":
        for name in ("jax-cuda12-plugin", "jax-cuda12-pjrt", "nvidia-cudnn-cu12"):
            if dependencies["optional_versions"][name] is None:
                errors.append(f"Missing CUDA dependency: {name}")
        if not shutil.which("nvidia-smi"):
            errors.append("nvidia-smi is unavailable")
        else:
            result = subprocess.run(["nvidia-smi", "-i", config.runtime.cuda_visible_devices,
                                     "--query-gpu=uuid,name,temperature.gpu", "--format=csv,noheader"],
                                    capture_output=True, text=True, check=False)
            gpu = result.stdout.strip()
            if result.returncode:
                errors.append("Cannot inspect requested CUDA device: " + result.stderr.strip())
    if config.runtime.host_memory_guard and not Path("/proc/meminfo").is_file():
        errors.append("Host memory guard requires Linux /proc/meminfo")
    return {"ok": not errors, "errors": errors, "interpreter": str(python),
            "dependencies": dependencies, "gpu": gpu,
            "declared_inputs": inputs,
            "simulation_assets": [file_record(path, root) for path in files]}


def _freeze(root: Path, run_dir: Path, config: Experiment) -> tuple[Path, dict]:
    config.verify_sources(root)
    manifest_path = freeze_source(
        repo_root=root, run_dir=run_dir / "training",
        launcher=root / BACKENDS[config.backend].source,
    )
    snapshot = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    selected_configs = {root / item["path"]: item["sha256"] for item in config.provenance.get("layers", [])}
    for path in [*xml_assets((root / config.xml).resolve()), *selected_configs]:
        relative = path.relative_to(root)
        destination = snapshot / relative
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
        if path in selected_configs and sha256(destination) != selected_configs[path]:
            raise ValueError(f"Configuration source changed while freezing: {relative}")
        manifest["files"][relative.as_posix()] = {"sha256": sha256(destination), "size_bytes": destination.stat().st_size}
    manifest["file_count"] = len(manifest["files"])
    write_json(manifest_path, manifest)
    config.verify_sources(root)
    return snapshot, file_record(manifest_path, run_dir)


def _execute(command: list[str], *, cwd: Path, env: dict, log: Path,
             logged_by_child: bool = False) -> tuple[int, bool]:
    """Stream child output and forward interrupts, retaining native safe saves."""
    log.parent.mkdir(parents=True, exist_ok=True)
    stopped = False
    previous = {}
    with (Path(os.devnull) if logged_by_child else log).open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, start_new_session=True,
                                   text=True, encoding="utf-8", errors="replace", bufsize=1)
        def forward(signum, frame):
            nonlocal stopped
            stopped = True
            try:
                # Signal the supervisor/engine, which owns its children. Sending
                # SIGINT to tee and the W&B service closes the logging pipe before
                # the trainer can finish its checkpoint and cloud synchronization.
                process.send_signal(signum)
            except ProcessLookupError:
                pass
        try:
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous[signum] = signal.signal(signum, forward)
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                print(line, end="", flush=True)
            return process.wait(), stopped
        finally:
            process.stdout.close()
            for signum, handler in previous.items():
                signal.signal(signum, handler)


def _index_training(run_dir: Path, config: Experiment, manifest: dict) -> None:
    backend = BACKENDS[config.backend]
    if backend.module:
        registry = run_dir / "training" / "checkpoints" / "registry.json"
        if registry.is_file():
            data = json.loads(registry.read_text())
            manifest["artifacts"] = {("last" if role == "latest" else role): file_record(registry.parent / data["files"][name]["path"], run_dir)
                                     for role, name in data["roles"].items()}
        else:
            manifest["artifacts"] = {}
        progress = run_dir / "training" / "progress.csv"
        if progress.is_file():
            manifest["artifacts"]["progress"] = file_record(progress, run_dir)
        return
    records = {}
    for role, name in (("last", backend.last_checkpoint), ("best", backend.best_checkpoint),
                       ("interrupted", backend.interrupted_checkpoint), ("progress", backend.progress)):
        if name and (path := run_dir / "training" / name).is_file():
            records[role] = file_record(path, run_dir)
    manifest["artifacts"] = records


def _evaluate(run_dir: Path, config: Experiment, manifest: dict, python: str) -> None:
    dependencies = inspect_interpreter(python)
    if dependencies != manifest["preflight"]["dependencies"]:
        raise ValueError("Evaluation interpreter dependencies differ from the training preflight")
    role = config.evaluation.checkpoint
    checkpoint = manifest.get("artifacts", {}).get(role)
    if checkpoint is None:
        raise ValueError(f"Run has no {role} checkpoint")
    checkpoint_path = run_dir / checkpoint["path"]
    if sha256(checkpoint_path) != checkpoint["sha256"]:
        raise ValueError("Checkpoint has changed since it was indexed")
    snapshot = run_dir / "training" / "source_snapshot"
    frozen_manifest = run_dir / manifest["source_snapshot"]["path"]
    if sha256(frozen_manifest) != manifest["source_snapshot"]["sha256"]:
        raise ValueError("Source snapshot manifest has changed")
    for relative, record in json.loads(frozen_manifest.read_text())["files"].items():
        if sha256(snapshot / relative) != record["sha256"]:
            raise ValueError(f"Frozen source changed: {relative}")
    attempts = manifest.setdefault("evaluations", [])
    directory = run_dir / "evaluation" / f"{len(attempts) + 1:04d}"
    directory.mkdir(parents=True, exist_ok=False)
    attempt = {"status": "running", "started_utc": now(), "checkpoint": checkpoint,
               "dependencies": dependencies,
               "commands": [], "directory": directory.relative_to(run_dir).as_posix()}
    attempts.append(attempt)
    manifest["status"] = "evaluating"
    write_json(run_dir / "manifest.json", manifest)
    paths = []
    try:
        for seed in config.evaluation.seeds:
            output = directory / f"seed_{seed}"
            output.mkdir()
            csv_path = output / "episodes.csv"
            command = [python, "-u", str(snapshot / SIM_RELATIVE / BACKENDS[config.backend].evaluate_script),
                       "--checkpoint", str(checkpoint_path), "--xml", str(snapshot / config.xml),
                       "--episodes", str(config.evaluation.episodes), "--n-envs", str(config.evaluation.episodes),
                       "--one-episode-per-env", "--seed", str(seed), "--results-csv", str(csv_path)]
            if config.evaluation.deterministic:
                command.append("--deterministic")
            if config.runtime.host_memory_guard:
                command = ["bash", str(snapshot / "pingpong_controller/training/resource_guard.sh"),
                           str(output / "console.log"), *command]
            attempt["commands"].append(command)
            write_json(run_dir / "manifest.json", manifest)
            print(f"Evaluating seed {seed}; log: {output / 'console.log'}", flush=True)
            code, stopped = _execute(command, cwd=snapshot / SIM_RELATIVE,
                                     env=environment(config, run_dir), log=output / "console.log",
                                     logged_by_child=config.runtime.host_memory_guard)
            if code or stopped:
                raise ValueError(f"Evaluation stopped or failed (exit={code}): {output}")
            paths.append(csv_path)
        attempt["summary"] = evaluation_summary(paths, config.evaluation.episodes)
        attempt["episodes"] = [file_record(path, run_dir) for path in paths]
        attempt["status"] = "completed"
        manifest["status"] = "evaluated"
        manifest.pop("error", None)
    except BaseException as error:
        attempt["status"] = "failed"
        attempt["error"] = str(error)
        manifest["status"] = "evaluation_failed"
        raise
    finally:
        attempt["finished_utc"] = now()
        write_json(run_dir / "manifest.json", manifest)


def run(config: Experiment, root: Path, run_dir: Path, python: str = sys.executable) -> Path:
    admission = preflight(config, root, python)
    if not admission["ok"]:
        raise ValueError("Preflight failed:\n" + "\n".join(admission["errors"]))
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "config.resolved.json", config.to_dict())
    git = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    manifest = {"schema_version": 1, "run_id": run_dir.name, "status": "preparing",
                "created_utc": now(), "config_sha256": config.fingerprint,
                "configuration": config.provenance,
                "git": {"head": git.stdout.strip()}, "preflight": admission,
                "artifacts": {}, "evaluations": []}
    write_json(run_dir / "manifest.json", manifest)
    with run_lock(run_dir):
        wandb_root = None
        try:
            snapshot, record = _freeze(root, run_dir, config)
            manifest["source_snapshot"] = record
            args_config = replace(config, xml=str((snapshot / config.xml).resolve()))
            resume_path = None
            if config.resume:
                source = (root / Path(config.resume.checkpoint).expanduser()).resolve()
                destination = run_dir / "training" / "resume_source"
                destination.mkdir()
                resume_path = destination / source.name
                shutil.copy2(source, resume_path)
                if sha256(resume_path) != config.resume.sha256:
                    raise ValueError("Resume checkpoint changed while being frozen")
                manifest["parent_checkpoint"] = file_record(resume_path, run_dir)
                progress = resume_progress_source(source,config.backend)
                if progress.is_file():
                    shutil.copy2(progress, destination / progress.name)
                    manifest["parent_progress"] = file_record(destination / progress.name, run_dir)
            backend = BACKENDS[config.backend]
            command = [python, "-u", *(["-m", backend.module] if backend.module else [str(snapshot / backend.source)]),
                       *args_config.training_arguments(root, run_dir / "training", resume_path=resume_path)]
            if config.runtime.host_memory_guard:
                command = ["bash", str(snapshot / "pingpong_controller/training/resource_guard.sh"),
                           str(run_dir / "training" / "console.log"), *command]
            wandb_root = create_wandb_temp(root)
            env = environment(config, run_dir, wandb_root=wandb_root)
            manifest["wandb"] = {"temporary_directory": str(wandb_root), "status": "active"}
            for record in admission.get("declared_inputs", []):
                if sha256(Path(record["path"])) != record["sha256"]:
                    raise ValueError(f"Training input changed after preflight: {record['option']}")
            (run_dir / "training" / "matplotlib").mkdir(exist_ok=True)
            manifest.update(status="training", training_command=command,
                            environment={k: v for k, v in env.items() if k.startswith((
                                "CUDA_", "JAX_", "XLA_", "OMP_", "OPENBLAS_", "GUARD_", "MUJOCO_"))
                                or k in ("WANDB_MODE", "WANDB_DISABLE_CODE", "WANDB_DIR", "TMPDIR")})
            write_json(run_dir / "manifest.json", manifest)
            print(f"Training; log: {run_dir / 'training' / 'console.log'}", flush=True)
            code, stopped = _execute(command, cwd=snapshot if backend.module else snapshot / SIM_RELATIVE, env=env,
                                     log=run_dir / "training" / "console.log",
                                     logged_by_child=config.runtime.host_memory_guard)
            _index_training(run_dir, config, manifest)
            for record in admission.get("declared_inputs", []):
                if sha256(Path(record["path"])) != record["sha256"]:
                    raise ValueError(f"Training input changed during execution: {record['option']}")
            manifest["training_exit_code"] = code
            if backend.module and (state_path := run_dir / "training" / "state.json").is_file():
                manifest["training_state"] = json.loads(state_path.read_text())
            guard_log = run_dir / "training" / "console.log"
            guarded_stop = guard_log.exists() and "[host_memory_guard] safe stop:" in guard_log.read_text()
            if stopped or guarded_stop:
                manifest["status"] = "stopped"
            elif code or "last" not in manifest["artifacts"]:
                failure_event=f"[train] event=failed run={run_dir.name} exit_code={code}"
                last_update=manifest.get('training_state',{}).get('global_update')
                if last_update is not None:failure_event+=f" update={last_update}"
                with guard_log.open('a') as stream:stream.write(failure_event+'\n')
                print(failure_event,flush=True)
                raise ValueError(f"Training failed or produced no last checkpoint (exit={code})")
            elif "interrupted" in manifest["artifacts"]:
                manifest["status"] = "stopped"
            else:
                manifest["status"] = "trained"
            manifest["wandb"] = finalize_wandb_temp(wandb_root)
            if (manifest["status"] == "trained"
                    and config.training.get("wandb_mode", "online") == "online"
                    and manifest["wandb"]["status"] != "synced_cleaned"):
                raise ValueError(f"W&B sync is unconfirmed; temporary data retained at {wandb_root}")
            write_json(run_dir / "manifest.json", manifest)
        except BaseException as error:
            if manifest["status"] != "evaluation_failed":
                manifest["status"] = "failed"
            manifest["error"] = str(error)
            raise
        finally:
            if wandb_root is not None and wandb_root.exists():
                manifest["wandb"] = finalize_wandb_temp(wandb_root)
                if manifest["wandb"]["status"] == "pending_sync":
                    print(f"W&B data awaits synchronization: {wandb_root}", flush=True)
            manifest["updated_utc"] = now()
            write_json(run_dir / "manifest.json", manifest)
    return run_dir


def evaluate(run_dir: Path, python: str = sys.executable) -> Path:
    with run_lock(run_dir):
        resolved = json.loads((run_dir / "config.resolved.json").read_text())
        config = Experiment.from_dict(resolved)
        manifest = json.loads((run_dir / "manifest.json").read_text())
        if config_fingerprint(resolved) != manifest["config_sha256"]:
            raise ValueError("Resolved configuration changed")
        if manifest["status"] not in ("trained", "stopped", "evaluated", "evaluation_failed"):
            raise ValueError(f"Cannot evaluate a run in state {manifest['status']}")
        try:
            _evaluate(run_dir, config, manifest, python)
        except BaseException as error:
            if manifest["status"] != "evaluation_failed":
                manifest["evaluations"].append({"status": "failed", "phase": "admission",
                                                "error": str(error), "finished_utc": now()})
                manifest["status"] = "evaluation_failed"
            manifest["error"] = str(error)
            write_json(run_dir / "manifest.json", manifest)
            raise
    return run_dir


def default_run_id(config: Experiment) -> str:
    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    version = f"_{config.version}" if config.version else ""
    return f"{timestamp}_{config.name}{version}_s{config.seed}"

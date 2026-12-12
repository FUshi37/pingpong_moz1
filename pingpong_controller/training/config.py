"""Strict, versioned TOML experiment configuration (paths relative to repo)."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
import hashlib
import math
from pathlib import Path
import re
import tomllib

from .backends import BACKENDS, SIM_RELATIVE, argument_schema, option_arguments
from .artifacts import config_fingerprint
from .curriculum import CURRICULUM_POLICY


def _keys(data: dict, allowed: set[str], section: str) -> None:
    if not isinstance(data, dict):
        raise ValueError(f"{section} must be a table")
    if extra := set(data) - allowed:
        raise ValueError(f"Unknown {section} keys: {', '.join(sorted(extra))}")


def _positive(value, label: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer")


def _online_wandb_options(training: dict) -> dict:
    if training.get("wandb", True) is not True or training.get("wandb_mode", "online") != "online":
        raise ValueError("Training requires W&B online logging; offline and disabled modes are not allowed")
    return {"wandb": True, "wandb_mode": "online", **training}


def _training_options(backend: str, training: dict) -> dict:
    options = _online_wandb_options(training)
    if backend in ("mjx_curriculum", "mjx"):
        for key, value in CURRICULUM_POLICY.items():
            if key in training and (type(training[key]) is not type(value) or training[key] != value):
                raise ValueError(f"Unified curriculum requires {key}={value!r}: advance immediately after consecutive gate passes")
        options = {**CURRICULUM_POLICY, **options}
    return options


def _leaves(values: dict, prefix: str = "") -> dict:
    result = {}
    for key, value in values.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict) and value:
            result.update(_leaves(value, name))
        else:
            result[name] = value
    return result


def _merge(target: dict, values: dict, origins: dict, layer: str, prefix: str = "") -> None:
    for key, value in values.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            if key in target and not isinstance(target[key], dict):
                raise ValueError(f"Configuration table/scalar conflict: {name}")
            _merge(target.setdefault(key, {}), value, origins, layer, name)
        else:
            if isinstance(target.get(key), dict):
                raise ValueError(f"Configuration table/scalar conflict: {name}")
            target[key] = deepcopy(value)
            origins[name] = layer


def _read_layer(path: Path, root: Path) -> tuple[dict, dict]:
    path = path.resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Configuration files must stay in the repository: {path}")
    raw = path.read_bytes()
    values = tomllib.loads(raw.decode("utf-8"))
    return values, {"path": path.relative_to(root).as_posix(),
                    "sha256": hashlib.sha256(raw).hexdigest()}


def _apply_override(values: dict, expression: str, origins: dict) -> None:
    key, separator, raw = expression.partition("=")
    if not separator or not re.fullmatch(r"[a-z][a-z0-9_]*(?:\.[A-Za-z][A-Za-z0-9_]*)*", key):
        raise ValueError("Use --set field.path=TOML_VALUE")
    parts = key.split(".")
    if parts[0] in {"layers", "task", "version", "schema_version"}:
        raise ValueError(f"Select {parts[0]} through the version/task files, not --set")
    if parts[0] not in Experiment.__dataclass_fields__ or parts[0].startswith("_"):
        raise ValueError(f"Unknown configuration field: {parts[0]}")
    parsed = tomllib.loads(f"value = {raw}")
    if set(parsed) != {"value"} or isinstance(parsed["value"], dict):
        raise ValueError("Each --set must address one scalar or array; use dotted paths for tables")
    cursor = values
    for part in parts[:-1]:
        if part in cursor and not isinstance(cursor[part], dict):
            raise ValueError(f"Cannot override a child of scalar field: {key}")
        cursor = cursor.setdefault(part, {})
    known_policy = {"wandb", "wandb_mode", *CURRICULUM_POLICY}
    if parts[0] == "training" and parts[-1] not in cursor and not (len(parts) == 2 and parts[-1] in known_policy):
        raise ValueError(f"Unknown training override {key}; declare new parameters in a configuration file")
    cursor[parts[-1]] = parsed["value"]
    origins[key] = "cli"


@dataclass(frozen=True)
class Evaluation:
    seeds: list[int] = field(default_factory=lambda: [1001, 1002])
    episodes: int = 32
    deterministic: bool = False
    checkpoint: str = "last"


@dataclass(frozen=True)
class Runtime:
    device: str = "cuda"
    cuda_visible_devices: str = "0"
    host_memory_guard: bool = True
    environment: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CheckpointPolicy:
    save_latest_every_updates: int = 10
    cleanup_every_updates: int = 100
    best_ranking: str = "progress_gate_fraction_metrics"


@dataclass(frozen=True)
class LoggingPolicy:
    terminal_every_updates: int = 1
    wandb_every_updates: int = 1
    events_immediate: bool = True
    local_progress: str = "resume_trace"


@dataclass(frozen=True)
class Resume:
    checkpoint: str
    sha256: str
    stage: str
    mode: str = "continue"
    adapter: str = "none"


@dataclass(frozen=True)
class Experiment:
    name: str
    backend: str
    seed: int
    xml: str
    profile: str | None = None
    schema_version: int = 1
    training: dict = field(default_factory=dict)
    evaluation: Evaluation = field(default_factory=Evaluation)
    runtime: Runtime = field(default_factory=Runtime)
    resume: Resume | None = None
    task: str | None = None
    version: str | None = None
    checkpoints: CheckpointPolicy = field(default_factory=CheckpointPolicy)
    logging: LoggingPolicy = field(default_factory=LoggingPolicy)
    _provenance: dict = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def load(cls, path: Path, *, root: Path | None = None,
             overrides: list[str] | None = None) -> "Experiment":
        path = path.resolve()
        if root is None:
            root = next((p for p in path.parents if (p / "package.xml").is_file()), path.parent)
        root = root.resolve()
        version, version_record = _read_layer(path, root)
        layers = version.pop("layers", None)
        _keys(layers, {"defaults", "task"}, "layers")
        if set(layers) != {"defaults", "task"} or any(not isinstance(v, str) or not v for v in layers.values()):
            raise ValueError("Version configuration requires layers.defaults and layers.task paths")
        data, origins, records = {}, {}, []
        for kind in ("defaults", "task", "version"):
            values, record = (version, version_record) if kind == "version" else _read_layer(path.parent / layers[kind], root)
            if "layers" in values:
                raise ValueError("Nested configuration inheritance is not allowed")
            if kind != "version" and "version" in values:
                raise ValueError("Only the major-version file may declare version")
            if kind != "task" and "task" in values:
                raise ValueError("Only the task file may declare task")
            if kind == "task" and not values.get("task"):
                raise ValueError("Task configuration must declare task")
            if kind == "version" and not values.get("version"):
                raise ValueError("Major-version configuration must declare version")
            _merge(data, values, origins, kind)
            records.append({"layer": kind, **record})
        for expression in overrides or []:
            _apply_override(data, expression, origins)
        result = cls.from_dict(data)
        effective = _leaves(result.to_dict())
        policy = {f"training.{key}" for key in _training_options(result.backend, {})}
        sources = {key: origins.get(key, "policy" if key in policy else "builtin") for key in effective}
        return replace(result, _provenance={"layers": records, "overrides": list(overrides or []),
                                            "value_sources": sources})

    @classmethod
    def from_dict(cls, data: dict) -> "Experiment":
        data = dict(data)
        _keys(data, {key for key in cls.__dataclass_fields__ if not key.startswith("_")}, "experiment")
        for section, kind in (("evaluation", Evaluation), ("runtime", Runtime),
                              ("checkpoints", CheckpointPolicy), ("logging", LoggingPolicy),
                              ("resume", Resume)):
            if section in data and data[section] is not None:
                _keys(data[section], set(kind.__dataclass_fields__), section)
                try:
                    data[section] = kind(**data[section])
                except TypeError as error:
                    raise ValueError(str(error)) from error
        try:
            result = cls(**data)
        except TypeError as error:
            raise ValueError(str(error)) from error
        result.validate()
        return result

    def validate(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("Unsupported experiment schema_version")
        if not isinstance(self.name, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", self.name):
            raise ValueError("name must be a lowercase experiment identifier")
        if self.task is not None and (not isinstance(self.task, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", self.task)):
            raise ValueError("task must be a lowercase task identifier")
        if self.version is not None and (not isinstance(self.version, str) or not re.fullmatch(r"v[1-9][0-9]*", self.version)):
            raise ValueError("version must be a major identifier such as v1; runs do not increment it")
        if self.backend not in BACKENDS:
            raise ValueError(f"Unknown backend: {self.backend}")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not isinstance(self.xml, str) or not self.xml:
            raise ValueError("xml is required")
        if Path(self.xml).is_absolute():
            raise ValueError("xml must be relative to the repository root")
        if self.backend == "mjx_curriculum" and not self.profile:
            raise ValueError("A curriculum requires an explicit profile")
        if self.backend not in ("mjx_curriculum", "mjx") and (self.profile or self.resume):
            raise ValueError("profile/resume require the mjx_curriculum backend")
        if self.backend == "mjx":
            if self.profile:
                raise ValueError("Native MJX tasks do not use historical profiles")
            if self.task == "mobile_straight_juggling":
                from pingpong_controller.tasks.mobile_straight_juggling.spec import validate_config
            else:
                from pingpong_controller.tasks.two_arm_juggling.spec import validate_config
            validate_config(_training_options(self.backend, self.training))
        if self.profile is not None and not isinstance(self.profile, str):
            raise ValueError("profile must be a string")
        if not isinstance(self.training, dict):
            raise ValueError("training must be a table")
        _training_options(self.backend, self.training)
        reserved = {"xml", "save_dir", "seed", "curriculum_profile", "resume_from",
                    "resume_start_stage", "resume_curriculum_state", "wandb_id", "wandb_resume",
                    "save_every_updates", "archive_every_updates", "prune_every_updates",
                    "save_latest_every_updates", "cleanup_every_updates", "best_ranking",
                    "terminal_every_updates", "wandb_every_updates", "events_immediate", "local_progress",
                    "log_every_updates", "wandb_log_every_updates", "print_every_updates"}
        if reserved & self.training.keys():
            raise ValueError(f"Use top-level configuration for: {sorted(reserved & self.training.keys())}")
        for key, value in self.training.items():
            if not re.fullmatch(r"[a-z][a-z0-9_]*", key):
                raise ValueError(f"Invalid training key: {key}")
            for item in value if isinstance(value, list) else [value]:
                if type(item) is float and not math.isfinite(item):
                    raise ValueError(f"Non-finite training option: {key}")
        for key in ("n_envs", "n_steps", "minibatch_size", "update_epochs", "total_steps", "hidden_dim"):
            if key in self.training:
                _positive(self.training[key], f"training.{key}")
        if {"n_envs", "n_steps", "minibatch_size"}.issubset(self.training):
            batch = self.training["n_envs"] * self.training["n_steps"]
            if batch % self.training["minibatch_size"]:
                raise ValueError("n_envs * n_steps must be divisible by minibatch_size")
        _positive(self.evaluation.episodes, "evaluation.episodes")
        seeds = self.evaluation.seeds
        if (not isinstance(seeds, list) or not seeds or any(type(x) is not int or x < 0 for x in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError("evaluation.seeds must be distinct nonnegative integers")
        if type(self.evaluation.deterministic) is not bool:
            raise ValueError("evaluation.deterministic must be boolean")
        if self.evaluation.checkpoint not in ("last", "best"):
            raise ValueError("evaluation.checkpoint must be last or best")
        if self.evaluation.checkpoint == "best" and not BACKENDS[self.backend].best_checkpoint:
            raise ValueError("This backend does not produce a best checkpoint")
        _positive(self.checkpoints.save_latest_every_updates, "checkpoints.save_latest_every_updates")
        _positive(self.checkpoints.cleanup_every_updates, "checkpoints.cleanup_every_updates")
        if self.checkpoints.best_ranking != "progress_gate_fraction_metrics":
            raise ValueError("All runs rank best by curriculum progress, gate pass fraction, then task metrics")
        for key in ("terminal_every_updates", "wandb_every_updates"):
            value = getattr(self.logging, key)
            if type(value) is not int or value != 1:
                raise ValueError(f"Unified logging requires logging.{key}=1 for every complete training update")
        if self.logging.events_immediate is not True:
            raise ValueError("Unified logging requires immediate lifecycle events")
        if self.logging.local_progress != "resume_trace":
            raise ValueError("Local progress.csv stores resume/trace fields only; complete metrics belong in W&B")
        if self.runtime.device not in ("cpu", "cuda"):
            raise ValueError("runtime.device must be cpu or cuda")
        if not isinstance(self.runtime.cuda_visible_devices, str) or not self.runtime.cuda_visible_devices:
            raise ValueError("runtime.cuda_visible_devices must be a nonempty string")
        if type(self.runtime.host_memory_guard) is not bool:
            raise ValueError("runtime.host_memory_guard must be boolean")
        environment = self.runtime.environment
        if not isinstance(environment, dict) or any(
                not isinstance(k, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", k)
                or not isinstance(v, str) for k, v in environment.items()):
            raise ValueError("runtime.environment must map environment variable names to strings")
        if {"CUDA_VISIBLE_DEVICES", "JAX_PLATFORMS", "PYTHONPATH", "PYTHONHOME"} & environment.keys():
            raise ValueError("Device and Python import paths are managed by the runner")
        if any(not k.startswith(("XLA_", "JAX_", "OMP_", "OPENBLAS_", "GUARD_", "MUJOCO_", "MALLOC_"))
               for k in environment):
            raise ValueError("runtime.environment accepts compute/guard settings only; keep credentials outside configs")
        if self.resume:
            if not isinstance(self.resume.checkpoint, str) or not self.resume.checkpoint:
                raise ValueError("resume.checkpoint is required")
            if not isinstance(self.resume.sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", self.resume.sha256):
                raise ValueError("resume.sha256 must be an explicit SHA-256 digest")
            if not isinstance(self.resume.stage, str) or self.resume.stage in ("", "auto"):
                raise ValueError("resume.stage must explicitly identify the destination stage")
            if self.resume.mode not in ("continue", "warm_start"):
                raise ValueError("resume.mode must be continue or warm_start")
            if self.resume.adapter not in ("none", "two_arm_v8_critic_append", "two_arm_v8_sampled_critic_append", "two_arm_v10_release_context", "two_arm_v11_phase_actor", "two_arm_v11_task_context", "two_arm_v12_restore_startup_reference", "two_arm_v12_handoff_context"):
                raise ValueError("Unknown checkpoint migration adapter")
            if self.resume.adapter != "none" and self.resume.mode != "warm_start":
                raise ValueError("A checkpoint adapter requires explicit warm_start")
            if (self.resume.adapter=='two_arm_v12_restore_startup_reference'
                    and not self.training.get('startup_restore_reference_sha256')):
                raise ValueError('Startup restoration requires its retained reference SHA-256')
            if (self.resume.adapter=='two_arm_v11_phase_actor'
                    and (self.training.get('actor_branches',1)!=2
                         or self.training.get('startup_launch_reference_mean_coef',0.)<=0)):
                raise ValueError('Phase actor migration requires two branches and an admitted startup reference')
            if self.resume.mode == "continue" and any(self.training.get(k) for k in (
                    "reset_optimizer_on_resume", "reset_critic_on_resume")):
                raise ValueError("Exact continuation cannot reset the optimizer or critic")
        elif self.training.get('phase_policy_anchor_kl_coef', 0.) > 0:
            raise ValueError('Phase policy anchoring requires a verified resume checkpoint')

    def to_dict(self) -> dict:
        values = asdict(self)
        values.pop("_provenance")
        values["training"] = _training_options(self.backend, self.training)
        return values

    @property
    def provenance(self) -> dict:
        return deepcopy(self._provenance)

    def verify_sources(self, root: Path) -> None:
        for record in self._provenance.get("layers", []):
            path = root / record["path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError(f"Configuration source changed after resolution: {record['path']}")

    @property
    def fingerprint(self) -> str:
        return config_fingerprint(self.to_dict())

    def training_arguments(self, root: Path, save_dir: Path, *, resume_path: Path | None = None) -> list[str]:
        backend = BACKENDS[self.backend]
        if backend.module:
            argv = ["--xml", str((root / self.xml).resolve()), "--save-dir", str(save_dir)]
            if self.resume:
                argv += ["--resume-from", str(resume_path or (root / Path(self.resume.checkpoint).expanduser()).resolve())]
            if self.backend == 'mjx':
                if self.task == 'mobile_straight_juggling':
                    from pingpong_controller.tasks.mobile_straight_juggling.spec import training_input_specs
                else:
                    from pingpong_controller.tasks.two_arm_juggling.spec import training_input_specs
                for item in training_input_specs(self.training):
                    argv += [item['argument'],str((root/Path(item['path']).expanduser()).resolve())]
            return argv
        schema = argument_schema(root / SIM_RELATIVE / backend.train_script)
        options = _training_options(self.backend, self.training)
        if self.profile:
            options["curriculum_profile"] = self.profile
        argv = option_arguments(options, schema, root)
        argv += ["--xml", str((root / self.xml).resolve()), "--save-dir", str(save_dir), "--seed", str(self.seed)]
        if self.resume:
            argv += ["--resume-from", str(resume_path or (root / Path(self.resume.checkpoint).expanduser()).resolve()),
                     "--resume-start-stage", self.resume.stage]
            if self.resume.mode == "continue":
                argv.append("--resume-curriculum-state")
        return argv

"""Backend format contracts; numerical engines must be supplied explicitly."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path


SIM_RELATIVE = Path("pingpong_controller/tools/rl_sim")


@dataclass(frozen=True)
class Backend:
    train_script: str
    progress: str
    last_checkpoint: str
    best_checkpoint: str | None = None
    interrupted_checkpoint: str | None = None
    evaluate_script: str = "validate_juggle_mjx_ppo.py"
    module: str | None = None

    @property
    def source(self) -> Path:
        return Path(*self.module.split('.')).with_suffix('.py') if self.module else SIM_RELATIVE / self.train_script


# Historical format names remain for saved-run metadata and explicit snapshots.
# These mappings do not imply that the corresponding engine is installed.
BACKENDS = {
    "mjx": Backend("mjx_engine.py", "progress.csv", "", module="pingpong_controller.training.mjx_engine"),
    "mjx_ppo": Backend("train_juggle_mjx_ppo.py", "progress.csv", "mjx_ppo_last.pkl"),
    "mjx_curriculum": Backend(
        "train_juggle_mjx_curriculum.py", "curriculum_progress.csv",
        "mjx_curriculum_last.pkl", "mjx_curriculum_best.pkl",
        "mjx_curriculum_interrupted.pkl",
    ),
}


@dataclass(frozen=True)
class Option:
    flag: str
    kind: str | None
    action: str | None
    nargs: int | str | None
    choices: tuple | None


def argument_schema(script: Path) -> dict[str, Option]:
    """Read argparse declarations without executing untrusted/heavy source.

    Unknown computed choices remain the engine's responsibility; spelling,
    scalar types, flags and literal choices are checked before launching.
    """
    if not script.is_file():
        raise ValueError(
            f"Numerical backend is not installed: {script.name}. "
            "Historical training implementations were retired during repository cleanup; "
            "the shared workflow and example configuration do not implement a new trainer."
        )
    tree = ast.parse(script.read_text(encoding="utf-8"))
    constants = {
        target.id: node.value
        for node in tree.body if isinstance(node, ast.Assign)
        for target in node.targets if isinstance(target, ast.Name)
    }

    def literal(node, seen=frozenset()):
        if isinstance(node, ast.Name) and node.id in constants and node.id not in seen:
            return literal(constants[node.id], seen | {node.id})
        if isinstance(node, (ast.Tuple, ast.List)):
            result = []
            for value in node.elts:
                if isinstance(value, ast.Starred):
                    result.extend(literal(value.value, seen))
                else:
                    result.append(literal(value, seen))
            return result
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return literal(node.left, seen) + literal(node.right, seen)
        return ast.literal_eval(node)

    result = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            continue
        fields = {kw.arg: kw.value for kw in node.keywords}
        flags = [arg.value for arg in node.args if isinstance(arg, ast.Constant)
                 and isinstance(arg.value, str) and arg.value.startswith("--")]
        for flag in flags:
            choices = None
            if "choices" in fields:
                try:
                    choices = tuple(literal(fields["choices"]))
                except (ValueError, TypeError, KeyError, RecursionError):
                    pass
            action = fields.get("action")
            action_name = None if action is None else ast.unparse(action).strip("'\"")
            kind = fields.get("type")
            result[flag[2:].replace("-", "_")] = Option(
                flag, None if kind is None else ast.unparse(kind), action_name,
                None if "nargs" not in fields else ast.literal_eval(fields["nargs"]),
                choices,
            )
    return result


def option_arguments(options: dict, schema: dict[str, Option], root: Path) -> list[str]:
    """Validate and translate explicit options; never invoke a shell."""
    argv = []
    for key, value in options.items():
        if key not in schema:
            raise ValueError(f"Unknown backend option: {key}")
        option = schema[key]
        if option.action and "BooleanOptionalAction" in option.action:
            if type(value) is not bool:
                raise ValueError(f"{key} must be boolean")
            argv.append(option.flag if value else "--no-" + option.flag[2:])
            continue
        if option.action in ("store_true", "store_false"):
            if type(value) is not bool:
                raise ValueError(f"{key} must be boolean (whether to pass the flag)")
            if value:
                argv.append(option.flag)
            continue
        values = value if isinstance(value, list) else [value]
        if option.nargs is None and isinstance(value, list):
            raise ValueError(f"{key} takes one value")
        if type(option.nargs) is int and len(values) != option.nargs:
            raise ValueError(f"{key} needs {option.nargs} values")
        if option.nargs == "+" and not values:
            raise ValueError(f"{key} needs at least one value")
        argv.append(option.flag)
        for item in values:
            if option.kind == "int" and type(item) is not int:
                raise ValueError(f"{key} must contain integers")
            if option.kind == "float" and type(item) not in (int, float):
                raise ValueError(f"{key} must contain numbers")
            if type(item) not in (str, int, float):
                raise ValueError(f"{key} has an unsupported value: {item!r}")
            if option.choices is not None and item not in option.choices:
                raise ValueError(f"Invalid {key}: {item!r}")
            if option.kind == "Path":
                path = Path(str(item)).expanduser()
                item = str((root / path).resolve())
            argv.append(str(item))
    return argv

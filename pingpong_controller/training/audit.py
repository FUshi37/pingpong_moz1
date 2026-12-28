"""Read-only repository inventory and structural checks; no GPU imports."""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path
import subprocess


def audit(root: Path) -> dict:
    tracked = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"], text=True).split("\0")[:-1]
    files = [path for relative in tracked if (path := root / relative).is_file() and not path.is_symlink()]
    # Include new/uncommitted modules in each owned package as well.
    sources = sorted(set(files) | set((root / "pingpong_controller").rglob("*.py"))
                     | set((root / "test").glob("*.py")))
    missing, syntax, large = [], [], []
    for path in sources:
        if path.suffix != ".py" or any(part in {"build", "install", "outputs", "data", "models", "releases", "execution_versions", "__pycache__"} for part in path.relative_to(root).parts):
            continue
        try:
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text)
        except (SyntaxError, UnicodeError) as error:
            syntax.append({"path": str(path.relative_to(root)), "error": str(error)})
            continue
        line_count = len(text.splitlines())
        if line_count > 3000:
            large.append({"path": str(path.relative_to(root)), "lines": line_count})
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                module = node.module
                if node.level:
                    package = path.relative_to(root).with_suffix("").parts[:-1]
                    prefix = package[:len(package) - node.level + 1]
                    module = ".".join((*prefix, *node.module.split(".")))
                modules = [module]
            else:
                continue
            for module in modules:
                if module.startswith("pingpong_controller."):
                    target = root.joinpath(*module.split("."))
                    if not target.with_suffix(".py").is_file() and not target.is_dir():
                        missing.append({"path": str(path.relative_to(root)), "line": node.lineno, "module": module})
                elif module.startswith(("fixed_plane_", "train_fixed_plane_", "sim2real_bridger_", "preflight_fixed_plane_")):
                    missing.append({"path": str(path.relative_to(root)), "line": node.lineno, "module": module})
    generated = [relative for relative in tracked if (root / relative).exists() and (
        relative.startswith(("build/", "install/", "log/")) or "__pycache__" in Path(relative).parts
        or relative.endswith((".pyc", ".cache")))]
    return {"schema_version": 1, "tracked_files": len(tracked),
            "existing_regular_files": len(files), "extensions": dict(Counter(p.suffix for p in files)),
            "syntax_errors": syntax, "tracked_generated_files_present": generated,
            "missing_local_imports": missing, "large_modules": large,
            "scope": "Static module paths, including absolute and relative imports; imported attributes and dynamic imports are not resolved. Conditional imports are findings, not proof of runtime failure."}

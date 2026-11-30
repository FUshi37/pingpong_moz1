"""Stable run artifacts and one report format for every numerical backend."""

from __future__ import annotations

from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def config_fingerprint(values: dict) -> str:
    return hashlib.sha256(json.dumps(values, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


@contextmanager
def run_lock(run_dir: Path):
    """Prevent concurrent training/evaluation/report writes in the same run."""
    lock = run_dir / ".operation.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise ValueError(f"Run is locked: {lock}. Check its PID before removing a stale lock.") from error
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(str(os.getpid()) + "\n")
        yield
    finally:
        lock.unlink(missing_ok=True)


def file_record(path: Path, root: Path) -> dict:
    return {"path": path.relative_to(root).as_posix(), "sha256": sha256(path),
            "size_bytes": path.stat().st_size}


def evaluation_summary(paths: list[Path], expected_episodes: int) -> dict:
    """Aggregate equal-sized seed populations without inventing missing data.

    Native numeric columns retain their names. Common metrics have explicit
    units and sample counts; training windows never enter this calculation.
    """
    rows = []
    per_seed = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as stream:
            current = list(csv.DictReader(stream))
        if len(current) != expected_episodes:
            raise ValueError(f"Incomplete evaluation: {path} has {len(current)}/{expected_episodes} episodes")
        for row in current:
            for name in ("return", "length", "hits", "terminated", "truncated"):
                try:
                    value = float(row[name])
                except (KeyError, ValueError, TypeError) as error:
                    raise ValueError(f"Evaluation lacks valid {name}: {path}") from error
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite evaluation {name}: {path}")
                if name in ("hits", "length") and (value < 0 or (name == "length" and value == 0)):
                    raise ValueError(f"Invalid evaluation {name}: {path}")
                if name in ("terminated", "truncated") and value not in (0, 1):
                    raise ValueError(f"Invalid evaluation flag {name}: {path}")
        rows.extend(current)
        per_seed.append({"source": str(path), "episodes": len(current)})
    if not rows:
        raise ValueError("No evaluation episodes")
    columns = {}
    for name in rows[0]:
        values = []
        for row in rows:
            try:
                value = float(row.get(name, ""))
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                values.append(value)
        if values:
            columns[name] = {"count": len(values), "mean": math.fsum(values) / len(values),
                             "min": min(values), "max": max(values)}
    def metric(column: str, unit: str) -> dict:
        return {"value": columns[column]["mean"], "unit": unit, "count": len(rows)}
    metrics = {
        "mean_return": metric("return", "reward"),
        "mean_length": metric("length", "control_steps"),
        "mean_hits": metric("hits", "hits"),
        "termination_rate": metric("terminated", "fraction"),
        "time_limit_rate": metric("truncated", "fraction"),
        "hit12_rate": {"value": sum(float(r["hits"]) >= 12 for r in rows) / len(rows),
                       "unit": "fraction", "count": len(rows)},
    }
    return {"schema_version": 1, "scope": "independent_frozen_policy_episodes",
            "episodes": len(rows), "per_seed": per_seed, "metrics": metrics,
            "native_columns": columns}


def render_report(run_dir: Path) -> Path:
    """Generate the sole human report from configuration, manifest and metrics."""
    manifest = json.loads((run_dir / "manifest.json").read_text())
    config = json.loads((run_dir / "config.resolved.json").read_text())
    if config_fingerprint(config) != manifest["config_sha256"]:
        raise ValueError("Resolved configuration changed; refusing to mislabel the report")
    summary = {"schema_version": 1, "training_last_update": None, "evaluation": None}
    progress = manifest.get("artifacts", {}).get("progress")
    if progress and (run_dir / progress["path"]).is_file():
        with (run_dir / progress["path"]).open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                summary["training_last_update"] = row
    attempts = manifest.get("evaluations", [])
    if attempts and attempts[-1].get("status") == "completed":
        summary["evaluation"] = attempts[-1]["summary"]
    lines = [f"# {config['name']} / {manifest['run_id']}", "",
             "## 运行契约", "",
             f"- 状态：`{manifest['status']}`",
             f"- 后端 / 课程：`{config['backend']}` / `{config.get('profile') or 'single_stage'}`",
             f"- 训练种子：{config['seed']}；配置 SHA-256：`{manifest['config_sha256']}`",
             f"- 源码提交：`{manifest.get('git', {}).get('head', 'unknown')}`；实际源码见 manifest 的快照哈希。",
             f"- XML：`{config['xml']}`；运行设备与依赖版本见 `manifest.json`。",
             "", "## 训练", "",
             "训练退出成功只表示进程完成；课程毕业、训练内达标、独立评测和实机验收分别记录。",
             "本地进度用于末次更新与续训追溯；完整训练指标查看该 run 的 W&B 记录。", ""]
    if manifest.get("error"):
        lines += [f"运行错误：{manifest['error']}", ""]
    for role in ("last", "best", "interrupted"):
        record = manifest.get("artifacts", {}).get(role)
        if record:
            lines.append(f"- {role}：`{record['path']}`；SHA-256 `{record['sha256']}`")
    if summary["training_last_update"]:
        lines += ["", "最后更新：", "", "| 指标 | 值 |", "| --- | --- |"]
        for key in ("global_step", "step", "stage", "stage_name", "stage_update", "update", "mean_hits", "mean_return"):
            value = summary["training_last_update"].get(key)
            if value is not None:
                lines.append(f"| {key} | {value} |")
    lines += ["", "## 独立评测", ""]
    evaluation = summary["evaluation"]
    if evaluation:
        attempt = attempts[-1]
        lines += [f"权重 SHA-256：`{attempt['checkpoint']['sha256']}`。",
                  f"种子：{config['evaluation']['seeds']}；每种子 {config['evaluation']['episodes']} 回合；"
                  f"确定性动作：{config['evaluation']['deterministic']}。", "",
                  "| 指标 | 值 | 单位 | 回合数 |", "| --- | ---: | --- | ---: |"]
        for name, record in evaluation["metrics"].items():
            lines.append(f"| {name} | {record['value']:.8g} | {record['unit']} | {record['count']} |")
    else:
        lines += ["尚无本次选定权重的完整独立评测，不能据训练统计推断评测通过。"]
    lines += ["", "## 证据与边界", "",
              "- `config.resolved.json`：实验配置；`manifest.json`：状态、实际命令、源码/输入/权重哈希与依赖。",
              "- `training/`：原生检查点、进度、日志及源码快照；`evaluation/`：每轮、每种子的原始回合 CSV。",
              "- `summary.json`：训练末次更新与独立评测分别保存；本文件由同一模板生成。",
              "- time_limit_rate 是原生 truncated 标志的均值；评测统计不自动构成课程晋级或实机部署资格。", ""]
    write_json(run_dir / "summary.json", summary)
    report = run_dir / "report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report

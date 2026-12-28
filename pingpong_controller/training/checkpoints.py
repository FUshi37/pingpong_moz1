"""Atomic, registered best/latest retention and causal minimal progress traces."""

import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import tempfile

from .artifacts import sha256, write_json

PROGRESS_FIELDS=("schema_version","update","env_steps","stage","stage_update","sampled_policy_id",
    "window_start_update","window_end_update","window_complete","convergence/gate_rule_version",
    "convergence/base_stage_converged","gates/passed","gates/total","hold","hold_target")


def append_trace(path,row):
    path.parent.mkdir(parents=True,exist_ok=True)
    exists=path.exists()
    if exists:
        with path.open(newline="") as stream:
            if tuple(next(csv.reader(stream)))!=PROGRESS_FIELDS:
                raise ValueError("Resume trace schema mismatch")
    with path.open("a",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=PROGRESS_FIELDS,extrasaction="raise")
        if not exists: writer.writeheader()
        writer.writerow(row)
        stream.flush();os.fsync(stream.fileno())


def trace_identity(path):
    raw=path.read_bytes() if path.exists() else b""
    return {"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}


def resume_env_steps(checkpoint):
    """Adapt original fixed-batch checkpoints; never apply the new batch size."""
    if "env_steps" in checkpoint:
        value=checkpoint["env_steps"]
    else:
        previous=checkpoint["training_config"]
        value=checkpoint["update"]*previous["n_envs"]*previous["n_steps"]
    if type(value) is not int or value<0:raise ValueError("Invalid checkpoint transition counter")
    return value


def restore_trace(source,target,identity,update,*,env_steps=None):
    data=source.read_bytes()
    raw=data[:identity["bytes"]]
    if len(raw)!=identity["bytes"] or hashlib.sha256(raw).hexdigest()!=identity["sha256"]:
        crlf=data.replace(b"\r\n",b"\n").replace(b"\n",b"\r\n")
        raw=crlf[:identity["bytes"]]
        if len(raw)!=identity["bytes"] or hashlib.sha256(raw).hexdigest()!=identity["sha256"]:
            raise ValueError("Checkpoint and progress.csv do not have a matching causal prefix")
    if raw:
        reader=csv.DictReader(io.StringIO(raw.decode()))
        if tuple(reader.fieldnames)!=PROGRESS_FIELDS:
            raise ValueError("Resume progress schema mismatch")
        rows=list(reader)
        if len(rows)!=update or int(rows[-1]["update"])!=update:
            raise ValueError("Resume progress update counter is inconsistent")
        if env_steps is not None and int(rows[-1]["env_steps"])!=env_steps:
            raise ValueError("Resume progress transition counter is inconsistent")
    elif update:
        raise ValueError("Missing resume evidence")
    target.write_bytes(raw)


class CheckpointStore:
    def __init__(self,directory,owner):
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.path=self.directory/"registry.json"
        self.registry={"schema_version":1,"owner":owner,"files":{},"roles":{}}
        self.best_rank=None
        self.last_boundary=None
        self.last_name=None

    def save(self,payload,*,latest=False,rank=None,prune=False):
        improved=rank is not None and all(math.isfinite(x) for x in rank) and (self.best_rank is None or tuple(rank)>tuple(self.best_rank))
        if not latest and not improved: return None
        boundary=(payload["update"],payload["stage"],payload["stage_update"],payload["completed"],payload["progress"]["sha256"])
        if boundary==self.last_boundary and not improved:
            if latest:self.registry["roles"]["latest"]=self.last_name
            write_json(self.path,self.registry)
            if prune:self.prune()
            return None
        if improved:payload={**payload,"best_rank":tuple(rank)}
        name=f"u{payload['update']:08d}_{len(self.registry['files']):06d}"
        filename=name+".pkl"
        fd,temp=tempfile.mkstemp(prefix=".checkpoint-",dir=self.directory)
        try:
            with os.fdopen(fd,"wb") as stream:
                pickle.dump(payload,stream,protocol=pickle.HIGHEST_PROTOCOL)
                stream.flush();os.fsync(stream.fileno())
            destination=self.directory/filename
            os.replace(temp,destination)
            self.registry["files"][name]={"path":filename,"sha256":sha256(destination),
                                          "owner":self.registry["owner"],"update":payload["update"]}
            if latest:self.registry["roles"]["latest"]=name
            if improved:
                self.registry["roles"]["best"]=name;self.best_rank=tuple(rank)
                self.registry["best_rank"]=list(rank)
            write_json(self.path,self.registry)
            self.last_boundary=boundary;self.last_name=name
        finally:
            Path(temp).unlink(missing_ok=True)
        if prune:self.prune()
        return destination

    def prune(self):
        keep=set(self.registry["roles"].values())
        if not keep: return
        # Every keep file must be valid before deleting any registered superseded file.
        for name in keep:
            record=self.registry["files"][name]
            path=self.directory/record["path"]
            if not path.is_file() or sha256(path)!=record["sha256"]:
                raise ValueError("Missing/corrupt keep checkpoint blocks pruning")
        for name,record in list(self.registry["files"].items()):
            path=self.directory/record["path"]
            if (name not in keep and record["owner"]==self.registry["owner"]
                    and path.parent==self.directory and path.name==name+".pkl"):
                if path.exists() and sha256(path)!=record["sha256"]:
                    raise ValueError("Refusing to delete a changed registered checkpoint")
                path.unlink(missing_ok=True)
                del self.registry["files"][name]
        write_json(self.path,self.registry)

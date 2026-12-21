"""Critical checkpoint compatibility, resume data and W&B cleanup contracts."""

from __future__ import annotations

import ast
from collections import namedtuple
import csv
import io
import json
import pickle
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from pingpong_controller.training.artifacts import sha256
from pingpong_controller.training.backends import SIM_RELATIVE
from pingpong_controller.training.config import Experiment
from pingpong_controller.training import curriculum, runner, telemetry


ROOT = Path(__file__).resolve().parents[1]


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)

    def test_native_reference_input_is_authenticated_and_declared(self):
        source=self.directory/'launch.pkl';source.write_bytes(b'authenticated external reference')
        config=Experiment.load(ROOT/'configs/training/versions/two_arm_v2.toml',overrides=[
            'runtime.device="cpu"','training.startup_launch_reference_mean_coef=0.5',
            'training.startup_phase_teacher_mean_coef=0.5',
            'training.startup_launch_reference_checkpoint='+json.dumps(str(source)),
            'training.startup_launch_reference_sha256='+json.dumps(sha256(source))])
        arguments=config.training_arguments(ROOT,self.directory/'run')
        self.assertEqual(arguments[arguments.index('--startup-launch-reference')+1],str(source))
        dependencies={'missing':[],'versions':{},'optional_versions':{'wandb':'test'}}
        with patch.object(runner,'inspect_interpreter',return_value=dependencies):
            result=runner.preflight(config,ROOT)
        self.assertTrue(result['ok'])
        self.assertEqual(result['declared_inputs'],[{'option':'startup_launch_reference_checkpoint',
            'path':str(source),'sha256':sha256(source),'size_bytes':source.stat().st_size}])
        source.write_bytes(b'changed after admission')
        with self.assertRaisesRegex(ValueError,'SHA-256 differs'):
            runner.preflight(config,ROOT)

    def test_critic_calibration_origin_does_not_restart_on_exact_continuation(self):
        from pingpong_controller.training.mjx_engine import critic_calibration_origin
        state={'critic_calibration_origin_update':941}
        self.assertEqual(critic_calibration_origin(state,'continue',970,50),941)
        self.assertEqual(critic_calibration_origin(state,'continue',1000,50),941)
        self.assertLess(970-critic_calibration_origin(state,'continue',970,50),50)
        self.assertGreaterEqual(1000-critic_calibration_origin(state,'continue',1000,50),50)
        self.assertEqual(critic_calibration_origin(state,'warm_start',1000,50),1000)
        self.assertEqual(critic_calibration_origin({},'warm_start',941,50),941)
        with self.assertRaisesRegex(ValueError,'saved critic calibration'):
            critic_calibration_origin({'update':970},'continue',970,50)
        with self.assertRaisesRegex(ValueError,'Invalid critic calibration'):
            critic_calibration_origin({'critic_calibration_origin_update':1001},'continue',1000,50)

    def test_native_checkpoint_pruning_is_registered_and_keep_files_are_authenticated(self):
        from pingpong_controller.training.checkpoints import CheckpointStore
        store=CheckpointStore(self.directory/"checkpoints","fixture")
        def payload(update):
            return {"update":update,"stage":0,"stage_update":update,"completed":False,
                    "progress":{"sha256":str(update)}}
        old=store.save(payload(0),latest=True)
        best=store.save(payload(1),rank=(0.,.5,1.))
        unknown=store.directory/"unregistered.pkl"
        unknown.write_bytes(b"never delete")
        latest=store.save(payload(2),latest=True,prune=True)
        self.assertFalse(old.exists())
        self.assertTrue(best.exists() and latest.exists() and unknown.exists())
        # A tie preserves the existing best; sharing a boundary needs no copy.
        self.assertIsNone(store.save(payload(2),latest=True,rank=(0.,.5,1.)))
        best.write_bytes(b"corrupt keep")
        store.save(payload(3),latest=True)
        with self.assertRaisesRegex(ValueError,"blocks pruning"):
            store.prune()
        self.assertTrue(latest.exists())
        self.assertEqual(unknown.read_bytes(),b"never delete")

    def test_native_resume_uses_only_authenticated_causal_csv_prefix(self):
        from pingpong_controller.training.checkpoints import (PROGRESS_FIELDS,append_trace,
                                                              trace_identity,restore_trace)
        source=self.directory/"source.csv";target=self.directory/"target.csv"
        row={key:"" for key in PROGRESS_FIELDS}
        row.update(schema_version=1,update=1,env_steps=32)
        append_trace(source,row)
        prefix=source.read_bytes();identity=trace_identity(source)
        append_trace(source,{**row,"update":2,"env_steps":64})
        restore_trace(source,target,identity,1,env_steps=32)
        self.assertEqual(target.read_bytes(),prefix)
        # Native warm-start admission and freezing must choose the same trace,
        # including immutable parent inputs with an adjacent causal prefix.
        checkpoint=self.directory/'training/checkpoints/model.pkl'
        checkpoint.parent.mkdir(parents=True)
        adjacent=checkpoint.with_name('progress.csv');adjacent.write_bytes(prefix)
        selected=runner.resume_progress_source(checkpoint,'mjx')
        self.assertEqual(selected,adjacent)
        restore_trace(selected,target,identity,1,env_steps=32)
        canonical=checkpoint.parent.parent/'progress.csv'
        canonical.write_bytes(source.read_bytes())
        self.assertEqual(runner.resume_progress_source(checkpoint,'mjx'),canonical)
        restore_trace(canonical,target,identity,1,env_steps=32)
        self.assertEqual(target.read_bytes(),prefix)
        with self.assertRaisesRegex(ValueError,"transition counter"):
            restore_trace(source,target,identity,1,env_steps=33)
        source.write_bytes(b"broken"+source.read_bytes()[6:])
        with self.assertRaisesRegex(ValueError,"matching causal prefix"):
            restore_trace(source,target,identity,1)

    def test_sampler_migration_preserves_actual_transition_counter(self):
        from pingpong_controller.training.checkpoints import resume_env_steps
        old={"update":949,"training_config":{"n_envs":2048,"n_steps":128}}
        steps=resume_env_steps(old)
        self.assertEqual(steps,248774656)
        # One complete new rollout adds its actual size, not 950 * new size.
        migrated={"update":950,"env_steps":steps+4096*128,
                  "training_config":{"n_envs":4096,"n_steps":128}}
        self.assertEqual(resume_env_steps(migrated),249298944)
        self.assertNotEqual(resume_env_steps(migrated),950*4096*128)
        with self.assertRaises(ValueError):resume_env_steps({**migrated,"env_steps":-1})

    def test_stop_leaves_guard_output_pipe_alive_until_child_finishes(self):
        import os
        import signal
        import threading
        import time
        ready=self.directory/"ready";finished=self.directory/"finished"
        script=self.directory/"child.py"
        script.write_text("""import signal,time,sys
from pathlib import Path
stopped=False
def stop(signum,frame):
    global stopped
    stopped=True
signal.signal(signal.SIGINT,stop)
signal.signal(signal.SIGTERM,stop)
Path(sys.argv[1]).write_text('ready')
while not stopped:time.sleep(.01)
time.sleep(.1)
print('cloud_synced_after_stop',flush=True)
Path(sys.argv[2]).write_text('finished')
""")
        def interrupt():
            deadline=time.monotonic()+10
            while not ready.exists() and time.monotonic()<deadline:time.sleep(.01)
            os.kill(os.getpid(),signal.SIGINT)
        sender=threading.Thread(target=interrupt,daemon=True)
        log=self.directory/"console.log"
        sender.start()
        code,stopped=runner._execute(["bash",str(ROOT/"pingpong_controller/training/resource_guard.sh"),str(log),
                                     sys.executable,str(script),str(ready),str(finished)],
                                    cwd=ROOT,env={**os.environ,"GUARD_POLL_INTERVAL_SEC":"0.05"},
                                    log=log,logged_by_child=True)
        sender.join(timeout=1)
        self.assertEqual(code,0)
        self.assertTrue(stopped and finished.exists())
        self.assertIn("cloud_synced_after_stop",log.read_text())

    @unittest.skipUnless(Path('/proc/self/status').exists(), 'Linux process states are required')
    def test_guard_rejects_zombie_leader_with_remaining_threads(self):
        import os
        import signal
        compiler=shutil.which('cc')
        if compiler is None:self.skipTest('A C compiler is needed for the real pthread-exit fixture')
        source=self.directory/'leader.c';program=self.directory/'leader'
        source.write_text('''#include <pthread.h>
#include <stdio.h>
#include <unistd.h>
static void *worker(void *unused) { for (;;) sleep(1); return NULL; }
int main(void) {
    pthread_t thread;
    if (pthread_create(&thread, NULL, worker, NULL)) return 2;
    puts("leader_exited_with_worker"); fflush(stdout);
    pthread_exit(NULL);
}
''')
        subprocess.run([compiler,'-pthread',str(source),'-o',str(program)],check=True,
                       capture_output=True,text=True)
        log=self.directory/'zombie.log'
        process=subprocess.Popen(['bash',str(ROOT/'pingpong_controller/training/resource_guard.sh'),
                                  str(log),str(program)],cwd=ROOT,
            env={**os.environ,'GUARD_POLL_INTERVAL_SEC':'.05'},start_new_session=True,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        try:
            output,_=process.communicate(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL);process.communicate()
            self.fail('The guard remained alive after its trainer leader became a zombie')
        self.assertEqual(process.returncode,137,output)
        self.assertIn('zombie trainer leader',output)
        self.assertIn('leader_exited_with_worker',log.read_text())

    def test_csv_schema_growth_preserves_old_values(self):
        module = telemetry
        path = self.directory / "progress.csv"
        module.append_progress(path, {"step": 1, "reward": 2.0})
        module.append_progress(path, {"step": 2, "new_metric": 4.0})
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[0], {"step": "1", "reward": "2.0", "new_metric": ""})
        self.assertEqual(rows[1], {"step": "2", "reward": "", "new_metric": "4.0"})

    def test_curriculum_hold_resets_on_failure_missing_evidence_or_update_gap(self):
        module = curriculum
        history = []
        counts = []
        for update, passed in enumerate((True, True, False, True, True, True), 1):
            row = {"stage_update": update, "convergence/gate_rule_version": module.CURRICULUM_GATE_RULE_VERSION}
            history.append(row)
            counts.append(module.consecutive_gate_hold(history, passed, 3))
            row["convergence/base_stage_converged"] = float(passed)
        self.assertEqual(counts, [1, 2, 0, 1, 2, 3])
        # Reloaded progress has CSV strings; it must produce the same streak.
        reloaded = [{key: str(value) for key, value in row.items()} for row in history]
        self.assertEqual(module.consecutive_gate_hold(reloaded, True, 3), 3)
        del reloaded[-2]["convergence/gate_rule_version"]
        self.assertEqual(module.consecutive_gate_hold(reloaded, True, 3), 1)
        for evidence in (None, "", float("nan"), 0.0):
            with self.subTest(evidence=evidence):
                history[-2]["convergence/base_stage_converged"] = evidence
                self.assertEqual(module.consecutive_gate_hold(history, True, 3), 1)
        history[-2]["convergence/base_stage_converged"] = 1.0
        history[-2]["stage_update"] = 4
        self.assertEqual(module.consecutive_gate_hold(history, True, 3), 1)
        config = Experiment.load(ROOT / "configs/training/versions/v1.toml")
        config.validate()
        for override in ({"advance_mode": "fixed"}, {"allow_unconverged_advance": True},
                         {"advance_validation_mode": "block"}, {"transactional_main_metric_guard": True}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                Experiment.from_dict({**config.to_dict(), "training": override})

    def test_cache_cleanup_requires_cloud_confirmation(self):
        module = telemetry
        cache = runner.create_wandb_temp(ROOT)
        self.addCleanup(shutil.rmtree, cache, ignore_errors=True)
        config = Experiment.load(ROOT / "configs/training/versions/v1.toml")
        with patch.dict("os.environ", {"TMPDIR": str(ROOT), "WANDB_DIR": str(ROOT / "wandb")}):
            env = runner.environment(config, self.directory, wandb_root=cache)
        for name in ("TMPDIR", "WANDB_DIR", "WANDB_CACHE_DIR", "WANDB_DATA_DIR", "WANDB_CONFIG_DIR"):
            self.assertTrue(Path(env[name]).is_relative_to(cache))
        run = SimpleNamespace(id="fixture", path="team/project/fixture",
                              settings=SimpleNamespace(mode="online"), finish=Mock())
        history = cache / "runs/run-fixture.wandb"
        history.write_bytes(b"fixture event stream")
        with patch.dict("os.environ", {"PINGPONG_WANDB_TEMP_ROOT": str(cache)}):
            module.register_online_wandb(run)
            run.finish.side_effect = RuntimeError("fixture upload failure")
            with self.assertRaisesRegex(RuntimeError, "upload failure"):
                module.finish_online_wandb(run)
            self.assertEqual(runner.finalize_wandb_temp(cache)["status"], "pending_sync")
            self.assertTrue(history.exists())
            run.finish.side_effect = None
            api = SimpleNamespace(run=lambda path: SimpleNamespace(state="running"))
            with self.assertRaisesRegex(RuntimeError, "unconfirmed"):
                module.finish_online_wandb(run, api_factory=lambda: api, confirmation_timeout_seconds=0.)
            self.assertEqual(runner.finalize_wandb_temp(cache)["status"], "pending_sync")
            self.assertTrue(history.exists())
            api.run = lambda path: SimpleNamespace(state="finished")
            module.finish_online_wandb(run, api_factory=lambda: api)
        self.assertEqual(runner.finalize_wandb_temp(cache)["status"], "synced_cleaned")
        self.assertFalse(cache.exists())

    def test_sdk_finish_retries_transient_cloud_state_before_committing_receipt(self):
        cache = runner.create_wandb_temp(ROOT)
        self.addCleanup(shutil.rmtree, cache, ignore_errors=True)
        run = SimpleNamespace(id="fixture", path="team/project/fixture",
                              settings=SimpleNamespace(mode="online"), finish=Mock())
        history = cache / "runs/run-fixture.wandb"
        history.write_bytes(b"fixture event stream")
        now = [0.]
        states = iter(("running", "finished"))
        clients = []
        def client():
            item = SimpleNamespace(run=lambda path: SimpleNamespace(state=next(states)))
            clients.append(item)
            return item
        def wait(seconds):
            self.assertEqual(runner.finalize_wandb_temp(cache)["status"], "pending_sync")
            self.assertTrue(history.exists())
            now[0] += seconds
        with patch.dict("os.environ", {"PINGPONG_WANDB_TEMP_ROOT": str(cache)}):
            telemetry.register_online_wandb(run)
            telemetry.finish_online_wandb(run, api_factory=client, clock=lambda: now[0], sleep=wait,
                confirmation_timeout_seconds=3., retry_seconds=1.)
        run.finish.assert_called_once()
        self.assertEqual(len(clients), 2)
        self.assertIsNot(clients[0], clients[1])
        self.assertEqual(now[0], 1.)
        self.assertEqual(runner.finalize_wandb_temp(cache)["status"], "synced_cleaned")

    def test_cloud_finish_timeout_keeps_unconfirmed_history(self):
        cache = runner.create_wandb_temp(ROOT)
        self.addCleanup(shutil.rmtree, cache, ignore_errors=True)
        run = SimpleNamespace(id="fixture", path="team/project/fixture",
                              settings=SimpleNamespace(mode="online"), finish=Mock())
        history = cache / "runs/run-fixture.wandb"
        history.write_bytes(b"fixture event stream")
        now = [0.]
        def wait(seconds):
            now[0] += seconds
        client = Mock(side_effect=ConnectionError("fixture connection unavailable"))
        with patch.dict("os.environ", {"PINGPONG_WANDB_TEMP_ROOT": str(cache)}):
            telemetry.register_online_wandb(run)
            with self.assertRaisesRegex(RuntimeError, "unconfirmed.*ConnectionError"):
                telemetry.finish_online_wandb(run, api_factory=client, clock=lambda: now[0], sleep=wait,
                    confirmation_timeout_seconds=3., retry_seconds=1.)
        self.assertEqual(now[0], 3.)
        self.assertEqual(client.call_count, 4)
        run.finish.assert_called_once()
        self.assertEqual(runner.finalize_wandb_temp(cache)["status"], "pending_sync")
        self.assertTrue(history.exists())

    def test_unknown_wandb_session_prevents_cache_cleanup(self):
        module = telemetry
        cache = runner.create_wandb_temp(ROOT)
        self.addCleanup(shutil.rmtree, cache, ignore_errors=True)
        run = SimpleNamespace(id="known", path="team/project/known",
                              settings=SimpleNamespace(mode="online"), finish=lambda: None)
        with patch.dict("os.environ", {"PINGPONG_WANDB_TEMP_ROOT": str(cache)}):
            module.register_online_wandb(run)
            module.finish_online_wandb(run, api_factory=lambda: SimpleNamespace(
                run=lambda path: SimpleNamespace(state="finished")))
        (cache / "runs/run-unknown.wandb").write_bytes(b"unconfirmed history")
        self.assertEqual(runner.finalize_wandb_temp(cache)["status"], "pending_sync")
        self.assertTrue(cache.exists())

    def test_cloud_gate_waits_for_upload_and_history_catchup_without_advancing_training(self):
        module = telemetry
        cache = runner.create_wandb_temp(ROOT)
        self.addCleanup(shutil.rmtree, cache, ignore_errors=True)
        pending = SimpleNamespace(sync_items_total=1, sync_items_pending=1)
        caught_up = SimpleNamespace(sync_items_total=1, sync_items_pending=0)
        run = SimpleNamespace(id="fixture", path="team/project/fixture", step=41,
                              status=Mock(side_effect=[pending, pending, pending, caught_up, caught_up]))
        api = SimpleNamespace(run=Mock(side_effect=[
            SimpleNamespace(state="running", lastHistoryStep=39),
            SimpleNamespace(state="running", lastHistoryStep=40),
        ]))
        factory = Mock(return_value=api)
        clock = [0.0]
        state = {"steps": 256, "updates": 7, "hold": 3}
        saved = []
        def sleep(seconds):
            self.assertEqual(state, {"steps": 256, "updates": 7, "hold": 3})
            clock[0] += seconds
        gate = module.OnlineWandbGate(run, api_factory=factory, clock=lambda: clock[0], sleep=sleep)
        with patch.dict("os.environ", {"PINGPONG_WANDB_TEMP_ROOT": str(cache)}):
            self.assertTrue(gate.wait())
            factory.assert_not_called()
            clock[0] = 31.0
            self.assertTrue(gate.wait(on_pause=lambda: saved.append(dict(state))))
            self.assertEqual(saved, [state])
            self.assertEqual(api.run.call_count, 2)
            self.assertEqual(state, {"steps": 256, "updates": 7, "hold": 3})
            # A stop during a network wait returns control to native safe-save.
            run.status.side_effect = ConnectionError("fixture offline")
            stopping = Mock(side_effect=[False, False, True])
            self.assertFalse(gate.wait(should_stop=stopping))
            self.assertEqual(runner.finalize_wandb_temp(cache)["status"], "pending_sync")

    def test_checkpoint_state_has_stable_cross_process_identity_without_jax(self):
        state_dir = ROOT / SIM_RELATIVE
        path = self.directory / "state.pkl"
        subprocess.run([sys.executable, "-B", "-c",
                        "from pingpong_controller.algorithms.state import OptimState; import pickle, sys; "
                        "pickle.dump(OptimState({'w': 1}, {'w': 2}, 3), open(sys.argv[1], 'wb'))",
                        str(path)], cwd=ROOT, check=True, capture_output=True)
        result = subprocess.run([sys.executable, "-B", "-c",
                                 "import pickle,sys; s=pickle.load(open(sys.argv[1], 'rb')); "
                                 "assert type(s).__module__ == 'pingpong_controller.algorithms.state'; assert s.t == 3; "
                                 "assert s.m['w'] == 1 and s.v['w'] == 2", str(path)],
                                cwd=ROOT, check=True, capture_output=True)
        self.assertEqual(result.returncode, 0)
        path.write_bytes(b"ctraining_state\nOptimState\n(I1\nI2\nI3\ntR.")
        legacy = subprocess.run([sys.executable, "-B", "-c",
                                 "import pickle,sys; s=pickle.load(open(sys.argv[1], 'rb')); "
                                 "assert type(s).__module__ == 'pingpong_controller.algorithms.state'; "
                                 "assert tuple(s) == (1,2,3)", str(path)],
                                cwd=state_dir, check=True, capture_output=True)
        self.assertEqual(legacy.returncode, 0)

    def test_numpy_deployment_unpickler_accepts_all_optimizer_identities(self):
        source = ROOT / "pingpong_controller/deployment/mjx_policy_controller.py"
        tree = ast.parse(source.read_text())
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_MJXCheckpointUnpickler")
        stub = namedtuple("OptimStateStub", "m v t")
        namespace = {"pickle": pickle, "_OptimStateStub": stub}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
        loader = namespace["_MJXCheckpointUnpickler"]
        for module in ("__main__", "train_juggle_mjx_ppo", "training_state",
                       "pingpong_controller.tools.rl_sim.training_state",
                       "pingpong_controller.algorithms.state"):
            with self.subTest(module=module):
                # Protocol 0 GLOBAL/REDUCE models the historical type identity;
                # there is no policy/GPU code in this compatibility fixture.
                payload = f"c{module}\nOptimState\n(I1\nI2\nI3\ntR.".encode()
                self.assertEqual(loader(io.BytesIO(payload)).load(), stub(1, 2, 3))

    def test_versioned_controller_profiles_preserve_v1_and_resolve_v2(self):
        from pingpong_controller.simulation.controller_profiles import (
            CONTROLLER_SIM_PROFILES,
            control_config_overrides,
            list_controller_versions,
        )

        self.assertEqual(list_controller_versions(), ("v1", "v2"))
        cfg_v1 = Experiment.load(ROOT / "configs/training/versions/mobile_straight_v1.toml", root=ROOT)
        cfg_v2 = Experiment.load(ROOT / "configs/training/versions/mobile_straight_v2.toml", root=ROOT)
        cfg_rss_v2 = Experiment.load(ROOT / "configs/training/versions/mobile_rss_v2.toml", root=ROOT)
        cfg_rss_v3 = Experiment.load(ROOT / "configs/training/versions/mobile_rss_v3.toml", root=ROOT)
        self.assertEqual((cfg_v1.version, cfg_v2.version, cfg_rss_v2.version, cfg_rss_v3.version), ("v1", "v2", "v2", "v3"))
        self.assertNotEqual(cfg_v1.fingerprint, cfg_v2.fingerprint)
        self.assertNotEqual(cfg_rss_v2.fingerprint, cfg_rss_v3.fingerprint)

        v1_expected = control_config_overrides("v1")
        v1_expected.pop("controller_profile")
        self.assertEqual(v1_expected.pop("rmp_input_mode"), "position_only")
        for key, value in v1_expected.items():
            self.assertEqual(cfg_v1.training["control"][key], value, f"v1 mismatch on {key}")
            self.assertEqual(cfg_rss_v2.training["control"][key], value, f"rss_v2 mismatch on {key}")
        self.assertEqual(cfg_v1.training["control"].get("rmp_input_mode", "position_only"), "position_only")
        self.assertEqual(cfg_rss_v2.training["control"].get("rmp_input_mode", "position_only"), "position_only")

        v2_expected = control_config_overrides("v2")
        self.assertEqual(v2_expected["rmp_input_mode"], "position_velocity")
        self.assertEqual(v2_expected["rmp_target_filter"], 1)
        for key, value in v2_expected.items():
            self.assertEqual(cfg_v2.training["control"][key], value, f"v2 mismatch on {key}")
            self.assertEqual(cfg_rss_v3.training["control"][key], value, f"rss_v3 mismatch on {key}")

        self.assertTrue(CONTROLLER_SIM_PROFILES["v1"].pd_velocity_feedforward)
        self.assertFalse(CONTROLLER_SIM_PROFILES["v2"].pd_velocity_feedforward)
        self.assertEqual((CONTROLLER_SIM_PROFILES["v1"].joint_cmd_mode, CONTROLLER_SIM_PROFILES["v2"].joint_cmd_mode), (0, 2))
        self.assertEqual((CONTROLLER_SIM_PROFILES["v1"].publish_velocity, CONTROLLER_SIM_PROFILES["v2"].publish_velocity), (False, True))
        with self.assertRaisesRegex(ValueError, "Unknown controller_profile"):
            Experiment.load(
                ROOT / "configs/training/versions/mobile_straight_v2.toml",
                root=ROOT,
                overrides=['training.control.controller_profile="v999"'],
            )
        with self.assertRaisesRegex(ValueError, "rmp_input_mode"):
            Experiment.load(
                ROOT / "configs/training/versions/mobile_straight_v2.toml",
                root=ROOT,
                overrides=['training.control.rmp_input_mode="invalid_mode"'],
            )


TRAINER = '''import argparse,json,os,sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pingpong_controller.training import telemetry
from pingpong_controller.training.telemetry import register_online_wandb, finish_online_wandb
assert Path(telemetry.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[3])
p=argparse.ArgumentParser()
p.add_argument('--xml', type=Path)
p.add_argument('--save-dir', type=Path)
p.add_argument('--seed', type=int)
p.add_argument('--wandb', action='store_true')
p.add_argument('--wandb-mode', choices=['online'])
a=p.parse_args()
cloud_config={}
run=SimpleNamespace(id='fixture',path='team/project/fixture',settings=SimpleNamespace(mode='online'),finish=lambda:None,
                    config=SimpleNamespace(update=lambda value,allow_val_change=False:cloud_config.update(value)))
register_online_wandb(run)
(Path(os.environ['WANDB_DIR'])/'run-fixture.wandb').write_bytes(b'fixture history')
a.save_dir.mkdir(exist_ok=True, parents=True)
(a.save_dir/'cloud_config_fixture.json').write_text(json.dumps(cloud_config))
(a.save_dir/'mjx_ppo_last.pkl').write_bytes(b'fixture-policy')
(a.save_dir/'progress.csv').write_text('global_step,mean_hits\\n64,2.5\\n')
finish_online_wandb(run,api_factory=lambda:SimpleNamespace(run=lambda path:SimpleNamespace(state='finished')),confirmation_timeout_seconds=0.)
'''

EVALUATOR = '''import argparse,csv
from pathlib import Path
p=argparse.ArgumentParser()
for key in ['checkpoint','xml','results-csv']: p.add_argument('--'+key, type=Path)
for key in ['episodes','n-envs','seed']: p.add_argument('--'+key, type=int)
p.add_argument('--one-episode-per-env',action='store_true')
p.add_argument('--deterministic',action='store_true')
a=p.parse_args()
with a.results_csv.open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['return','length','hits','terminated','truncated'])
 for _ in range(a.episodes):w.writerow([10,1200,12,0,1])
'''


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.sim = self.root / SIM_RELATIVE
        self.sim.mkdir(parents=True)
        for package in ("training", "algorithms", "control", "deployment", "simulation"):
            (self.root / "pingpong_controller" / package).mkdir(parents=True, exist_ok=True)
        (self.root / "requirements-rl-sim.txt").write_text("")
        (self.sim / "train_juggle_mjx_ppo.py").write_text(TRAINER)
        (self.sim / "validate_juggle_mjx_ppo.py").write_text(EVALUATOR)
        (self.sim / "fixture.xml").write_text("<mujoco/>")
        for relative in ("pingpong_controller/__init__.py", "pingpong_controller/training/__init__.py",
                         "pingpong_controller/training/telemetry.py", "pingpong_controller/training/artifacts.py"):
            shutil.copy2(ROOT / relative, self.root / relative)
        create = runner.create_wandb_temp
        def temporary_cache(root):
            directory = create(root)
            self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
            return directory
        cache_patcher = patch.object(runner, "create_wandb_temp", side_effect=temporary_cache)
        cache_patcher.start()
        self.addCleanup(cache_patcher.stop)
        subprocess.run(["git", "init", "-q", str(self.root)], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(self.root), "-c", "user.email=test@example.invalid",
                        "-c", "user.name=Test", "commit", "--allow-empty", "-qm", "fixture"],
                       check=True, capture_output=True)
        config_dir = self.root / "configs/training"
        (config_dir / "tasks").mkdir(parents=True)
        (config_dir / "versions").mkdir()
        (config_dir / "defaults.toml").write_text(
            'schema_version=1\nseed=1\n[evaluation]\nepisodes=2\n'
            '[runtime]\ndevice="cpu"\ncuda_visible_devices="0"\nhost_memory_guard=false\n')
        (config_dir / "tasks/fixture.toml").write_text(
            f'task="fixture"\nbackend="mjx_ppo"\nseed=2\nxml="{SIM_RELATIVE}/fixture.xml"\n'
            '[runtime.environment]\nOPENBLAS_NUM_THREADS="1"\n')
        self.version_file = config_dir / "versions/v1.toml"
        self.version_file.write_text(
            'name="fixture"\nversion="v1"\nseed=3\n[layers]\n'
            'defaults="../defaults.toml"\ntask="../tasks/fixture.toml"\n'
            '[runtime.environment]\nOMP_NUM_THREADS="2"\n')
        self.config = Experiment.load(self.version_file, root=self.root, overrides=["seed=4"])
        self.directory = self.root / "runs/result"

    def run_fixture(self):
        # The fixture engines use stdlib only. Substitute dependency admission,
        # while exercising real source freeze, child process and sync cleanup.
        dependencies = runner.inspect_interpreter(sys.executable)
        with patch.object(runner, "preflight", return_value={"ok": True, "dependencies": dependencies}):
            runner.run(self.config, self.root, self.directory)
        return json.loads((self.directory / "manifest.json").read_text())

    def test_run_preserves_checkpoint_identity_and_cleans_confirmed_cache(self):
        manifest = self.run_fixture()
        resolved = json.loads((self.directory / "config.resolved.json").read_text())
        published = json.loads((self.directory / "training/cloud_config_fixture.json").read_text())
        self.assertEqual(resolved["seed"], 4)
        self.assertEqual(Experiment.load(self.version_file, root=self.root).seed, 3)
        self.assertEqual((resolved["task"], resolved["version"]), ("fixture", "v1"))
        self.assertEqual(resolved["runtime"]["environment"], {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "2"})
        self.assertEqual(manifest["configuration"]["value_sources"]["seed"], "cli")
        self.assertEqual([item["layer"] for item in manifest["configuration"]["layers"]], ["defaults", "task", "version"])
        self.assertEqual(published, {"resolved_config": resolved, "resolved_config_sha256": manifest["config_sha256"]})
        for item in manifest["configuration"]["layers"]:
            self.assertEqual(sha256(self.directory / "training/source_snapshot" / item["path"]), item["sha256"])
        self.assertEqual(manifest["status"], "trained")
        self.assertEqual(manifest["evaluations"], [])
        self.assertFalse((self.directory / "evaluation").exists())
        self.assertFalse((self.directory / "report.md").exists())
        self.assertFalse((self.directory / "summary.json").exists())
        self.assertEqual(sha256(self.directory / manifest["artifacts"]["last"]["path"]),
                         manifest["artifacts"]["last"]["sha256"])
        self.assertIn("source_snapshot", manifest["training_command"][2])
        self.assertFalse((self.directory / ".operation.lock").exists())
        self.assertEqual(manifest["wandb"]["status"], "synced_cleaned")
        cache = Path(manifest["wandb"]["temporary_directory"])
        self.assertFalse(cache.is_relative_to(self.root))
        self.assertFalse(cache.exists())
        self.assertFalse((self.directory / "training/wandb").exists())
        defaults = self.root / "configs/training/defaults.toml"
        defaults.write_text(defaults.read_text() + "# changed after resolution\n")
        with self.assertRaisesRegex(ValueError, "Configuration source changed"):
            self.config.verify_sources(self.root)

    def test_nonzero_training_exit_records_failure_in_the_single_console_log(self):
        (self.sim / "train_juggle_mjx_ppo.py").write_text(TRAINER+"\nraise SystemExit(139)\n")
        with self.assertRaisesRegex(ValueError,"exit=139"):
            self.run_fixture()
        manifest=json.loads((self.directory/'manifest.json').read_text())
        self.assertEqual(manifest['status'],'failed')
        self.assertEqual(manifest['training_exit_code'],139)
        log=(self.directory/'training/console.log').read_text()
        self.assertIn('event=failed',log)
        self.assertIn('exit_code=139',log)

    def test_unconfirmed_upload_keeps_temporary_data_and_fails_the_run(self):
        (self.sim / "train_juggle_mjx_ppo.py").write_text(TRAINER.replace("state='finished'", "state='running'"))
        with self.assertRaises(ValueError):
            self.run_fixture()
        manifest = json.loads((self.directory / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["wandb"]["status"], "pending_sync")
        self.assertTrue(Path(manifest["wandb"]["temporary_directory"]).exists())
        self.assertEqual(manifest["evaluations"], [])

    def test_changed_checkpoint_is_rejected(self):
        self.run_fixture()
        (self.directory / "training/mjx_ppo_last.pkl").write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, "Checkpoint has changed"):
            runner.evaluate(self.directory)
        manifest = json.loads((self.directory / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "evaluation_failed")
        self.assertEqual(manifest["evaluations"][-1]["status"], "failed")
        self.assertFalse((self.directory / "report.md").exists())

    def test_requested_stop_does_not_automatically_start_evaluation(self):
        execute = runner._execute
        def stopped_process(*args, **kwargs):
            code, _ = execute(*args, **kwargs)
            return code, True
        with patch.object(runner, "_execute", side_effect=stopped_process):
            manifest = self.run_fixture()
        self.assertEqual(manifest["status"], "stopped")
        self.assertEqual(manifest["evaluations"], [])
        self.assertIn("last", manifest["artifacts"])


if __name__ == "__main__":
    unittest.main()

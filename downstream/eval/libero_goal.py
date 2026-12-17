"""Run VLA-Adapter's LIBERO evaluation with the original LIBERO task instructions.

The LIBERO package of LIBERO-Para reads each task's instruction from the `(:language ...)` line of
its .bddl file, for example "Open the middle layer of the drawer". The original LIBERO, the training
data (`modified_libero_rlds`) and the published VLA-Adapter scores use the instruction taken from the
file name instead: "open the middle drawer of the cabinet". This script restores the file-name
instruction for the standard suites (not for `libero_para`, whose paraphrases are the test), then
runs `experiments/robot/libero/run_libero_eval.py` unchanged with the given arguments.

    cd <VLA-Adapter>; MUJOCO_GL=egl python <repo>/downstream/eval/libero_goal.py \
        --pretrained_checkpoint <ckpt> --task_suite_name libero_goal --use_proprio True \
        --num_images_in_input 2 --use_film False --use_pro_version True --num_trials_per_task 50
"""

import os
import resource
import runpy
import sys

# Each environment reset leaves about 50 robot mesh files open (robosuite 1.4.0 with MuJoCo 3.1.6), so the
# default limit of 1,024 open files is reached after about 16 episodes. Raise it to the hard limit.
_, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (_hard, _hard))

from libero.libero import benchmark

for suite, tasks in benchmark.task_maps.items():
    if suite == "libero_para":
        continue
    for name, task in tasks.items():
        tasks[name] = task._replace(language=benchmark.grab_language_from_filename(task.bddl_file))

# LIBERO's ControlEnv.reset retries forever and hides every error (`finally: continue`), so a failing
# reset hangs the evaluation silently. Same retries, but each error is logged and there is a limit.
from libero.libero.envs import env_wrapper


def _reset(self, tries=50):
    for i in range(tries):
        try:
            return self.env.reset()
        except Exception as e:  # the original retries only RandomizationError on purpose
            print(f"EVAL|reset failed ({i + 1}/{tries}): {type(e).__name__}: {e!r:.300}", flush=True)
    raise RuntimeError(f"reset failed {tries} times")


env_wrapper.ControlEnv.reset = _reset

# E2: GENERIC_INSTRUCTION="<sentence>" gives every task the same instruction, to measure how much the
# policy relies on the instruction (the scene, start states and success checks are unchanged).
_generic = os.environ.get("GENERIC_INSTRUCTION")
if _generic:
    for name, task in benchmark.task_maps["libero_goal"].items():
        benchmark.task_maps["libero_goal"][name] = task._replace(language=_generic)

print("EVAL|instructions:", [t.language for t in benchmark.task_maps["libero_goal"].values()], flush=True)
sys.argv[0] = "experiments/robot/libero/run_libero_eval.py"
runpy.run_path(sys.argv[0], run_name="__main__")

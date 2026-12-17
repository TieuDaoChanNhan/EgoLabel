"""Run RoboCerebra's own evaluation (their step texts, switching and goal checks) with a VLA-Adapter policy.

Only two things differ from their eval_openvla.py: the model is loaded the VLA-Adapter way, and the policy call
uses VLA-Adapter's small VLM branch. Arguments are theirs (--pretrained_checkpoint, --robocerebra_root,
--task_types, --num_trials_per_task, ...). Needs PYTHONPATH with RoboCerebra's LIBERO and LIBERO_CONFIG_PATH set.
"""
import functools
import pathlib
import sys

HOME = pathlib.Path.home()
sys.path[:0] = [str(HOME / "rc/RoboCerebra/evaluation"), str(HOME / "downstream/LIBERO-Para/eval_scripts/vla-adapter")]

import episode  # noqa: E402  (theirs)
import eval_openvla  # noqa: E402  (theirs)
from experiments.robot.openvla_utils import get_action_head, get_processor, get_proprio_projector  # noqa: E402
from experiments.robot.robot_utils import get_action, get_model  # noqa: E402


def initialize_model(cfg):
    cfg.use_minivlm, cfg.use_pro_version, cfg.save_version, cfg.phase = True, True, "vla-adapter", "Inference"
    model = get_model(cfg)
    model.set_version(cfg.save_version)
    proprio_projector = get_proprio_projector(cfg, model.llm_dim, proprio_dim=8)
    action_head = get_action_head(cfg, model.llm_dim)
    processor = get_processor(cfg)
    (key,) = list(model.norm_stats)  # a policy trained on one dataset has one set of action statistics
    cfg.unnorm_key = key
    print(f"RCE|loaded {cfg.pretrained_checkpoint} unnorm_key={key}", flush=True)
    return model, action_head, proprio_projector, None, processor


eval_openvla.initialize_model = initialize_model
episode.get_action = functools.partial(get_action, use_minivlm=True)

if __name__ == "__main__":
    eval_openvla.eval_robocerebra()

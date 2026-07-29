from .qwen3vl_monkey_patch import monkey_patch_qwen3_forward, monkey_patch_torch_load
from .deepspeed_patch import deepseed_patch


def spats_env_patch():
    monkey_patch_qwen3_forward()
    monkey_patch_torch_load()
    deepseed_patch()

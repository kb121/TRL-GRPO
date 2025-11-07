#print("训练固定")
import os
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
from msprobe.pytorch import seed_all
seed_all(seed=1234, mode=True, rm_dropout=True)

# train_grpo.py
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer
import argparse

dataset = load_dataset("../../trl_vllm_grpo/tldr", split="train")

# Example 2
def reward(completions, **kwargs):
    rewards = [abs(512 - len(completion)) for completion in completions]
    print("rewards: ",rewards)
    return rewards


parser = argparse.ArgumentParser()
parser.add_argument("--vllm_server_host", type=str, default="", help="The server IP")
args = parser.parse_args()

training_args = GRPOConfig(
    vllm_mode="colocate",
    output_dir="./output",
    logging_steps=1,
    use_vllm=True,
    vllm_gpu_memory_utilization=0.3,
    do_eval=False,
    vllm_server_host=args.vllm_server_host.replace("ip-","").replace("-","."),
    gradient_accumulation_steps=1,
    gradient_checkpointing=True,
    learning_rate=2e-06,
    lr_scheduler_type="constant",
    max_completion_length=1024,
    max_prompt_length=512,
    num_generations=4,
    per_device_train_batch_size=1, # 下面为性能显存性能优化
    shuffle_dataset=False,
    disable_dropout=True,
    bf16=True,
    deepspeed="deepspeed/ds_z3_config.json",
)

trainer = GRPOTrainer(
    model="../../trl_vllm_grpo/Qwen2.5-3B-Instruct",
    reward_funcs=reward,
    args=training_args,
    train_dataset=dataset,
)

trainer.train()

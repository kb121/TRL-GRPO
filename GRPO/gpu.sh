accelerate launch --main_process_port=29500 ztrain_grpo_opti.py --vllm_server_host 0.0.0.0 > logs/7b_gpu.log 2>&1 &
tail -200f logs/7b_gpu.log
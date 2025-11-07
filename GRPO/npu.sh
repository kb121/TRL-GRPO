export HCCL_DETERMINISTIC=true
export CLOSE_MATMUL_K_SHIFT=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
accelerate launch ztrain_grpo-align.py --vllm_server_host 0.0.0.0 > logs/7b_npu.log 2>&1 &
tail -200f logs/7b_npu.log


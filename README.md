# TRL-GRPO 

[📘 中文文档](README-cn.md)

#### Introduction
Reference script for TRL-GRPO

TRL: [https://github.com/huggingface/trl](https://github.com/huggingface/trl)

#### Software Architecture
Supports **Ascend NPU** and **GPU**.

#### Installation Guide

Install dependencies: **trl**, **vllm**, **vllm-ascend**

Environment versions:

- **TRL** ≥ 0.18.0  
- **VLLM** = 0.8.5.post1  
- **vLLM-Ascend** = 0.8.5rc1  

#### Usage Instructions

Navigate to the **GRPO** directory and run:  
`sh npu.sh` or `sh gpu.sh` — depending on whether you are using an **NVIDIA GPU** or **Ascend NPU**.

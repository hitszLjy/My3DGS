#!/usr/bin/env python3

import torch
import numpy as np
import subprocess
import sys

def run_command(cmd):
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except subprocess.CalledProcessError as e:
        return f"Error: {e.stderr}"

print("="*50)
print("开始深度学习环境诊断")
print("="*50)

# 1. 检查系统CUDA
print("\n1. 检查系统NVIDIA驱动和CUDA编译器:")
print("nvidia-smi:")
print(run_command("nvidia-smi"))
print("\nnvcc --version:")
print(run_command("nvcc --version"))

# 2. 检查PyTorch
print("\n2. 检查PyTorch环境:")
print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")
print(f"PyTorch使用的CUDA版本: {getattr(torch.version, 'cuda', 'N/A')}")

if torch.cuda.is_available():
    print(f"GPU数量: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    
    # 测试计算
    try:
        x = torch.rand(5, 5).cuda()
        y = torch.rand(5, 5).cuda()
        z = x + y
        print("CUDA计算测试: ✓ 成功")
    except Exception as e:
        print(f"CUDA计算测试: ✗ 失败 - {e}")

# 3. 检查Conda CUDA包
print("\n3. 检查Conda环境中的CUDA工具包:")
print(run_command("conda list cudatoolkit"))
print(run_command("conda list | grep cudnn"))

# 4. 检查NumPy
print("\n4. 检查NumPy:")
print(f"NumPy版本: {np.__version__}")

print("\n" + "="*50)
if torch.cuda.is_available():
    print("诊断完成！环境看起来配置正确。")
else:
    print("诊断完成！发现环境存在问题，请根据上述输出进行排查。")
print("="*50)
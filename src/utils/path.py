"""
================================================================================
Hydra 工作目录辅助工具（沿用 LTFormer 工程规范）
================================================================================
Hydra 默认将 cwd 切换至 outputs/日期/时间/，get_cwd() 返回该输出目录供日志与权重持久化，
同时切回项目根目录，避免配置里的相对路径失效。
"""
import os
import hydra


def get_cwd():
    """Return the Hydra run output directory while restoring original project root as cwd."""
    original_cwd = hydra.utils.get_original_cwd()
    output_dir = os.getcwd()
    os.chdir(original_cwd)
    return output_dir

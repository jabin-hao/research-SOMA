"""
================================================================================
Direction A 模型工厂模块（参照 LTFormer arch_factory.py 设计）
================================================================================
根据 Hydra 配置中的 model.name 与消融开关统一实例化对应架构变体。
"""
from src.models.dir_a_soma import DirASOMA

ACCEPTED_VARIANTS = ("dir_a_full", "dir_a_distill_only", "dir_a_rotscale_only")


def model_factory(model_cfg):
    """Instantiate Direction A model from Hydra model config node."""
    name = str(model_cfg.name)
    if name not in ACCEPTED_VARIANTS:
        raise ValueError(f"Unsupported model.name={name}; expected one of {ACCEPTED_VARIANTS}")

    use_student = bool(model_cfg.use_student_vfm)
    use_rotscale = bool(model_cfg.use_rotscale_coarse)
    if name == "dir_a_distill_only":
        use_student, use_rotscale = True, False
    elif name == "dir_a_rotscale_only":
        use_student, use_rotscale = False, True

    return DirASOMA(
        use_student_vfm=use_student,
        use_rotscale_coarse=use_rotscale,
        freeze_bn=bool(model_cfg.get("freeze_bn", True)),
        student_hidden_dim=int(model_cfg.get("student_hidden_dim", 512)),
        coarse_reduce_dim=int(model_cfg.get("coarse_reduce_dim", 512)),
        corr_dim=int(model_cfg.get("corr_dim", 256)),
        corr_temperature=float(model_cfg.get("corr_temperature", 0.1)),
        coarse_attn_layers=int(model_cfg.get("coarse_attn_layers", 2)),
        use_res_head=bool(model_cfg.get("use_res_head", False)),
    )

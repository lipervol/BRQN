from .stoc_linear import StocLinear
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Tuple, Optional, Union, List, Literal


class ConfigMixin:
    def save_pretrained(self, save_directory):
        os.makedirs(save_directory, exist_ok=True)
        with open(os.path.join(save_directory, "config.json"), "w") as f:
            json.dump(asdict(self), f, indent=2)
    
    @classmethod
    def from_pretrained(cls, load_directory):
        with open(os.path.join(load_directory, "config.json"), "r") as f:
            data = json.load(f)
        return cls(**data)

@dataclass
class BRQNConfig(ConfigMixin):
    target_modules: List[str]
    mean: float = field(default=1.0, metadata={"help": "Mean for weight initialization"})
    std: float = field(default=0.0, metadata={"help": "Standard deviation for weight initialization"})
    partition_limits: Tuple[int, int] = field(default=(16, 8), metadata={"help": "Partition limits for the layers"})
    merge_rate: Tuple[float, float] = field(default=(2.0, 1.0), metadata={"help": "Merge rate for the layers"})
    input_quan_nbit : int = field(default=4, metadata={"help": "Input quantization nbit for the layers"})
    weight_quan_nbit : int = field(default=1, metadata={"help": "Weight quantization nbit for the layers"})
    regen_partitions_thresholds: Tuple[float, float] = field(default=(0.01, 0.01), metadata={"help": "Regen partitions thresholds for the layers"})
    partitions_drop_rate: float = field(default=0.1, metadata={"help": "Drop rate for the layers"})
    DFA_rank: int = field(default=16, metadata={"help": "DFA rank for the layers"})
    chunk_K: int = field(default=4096, metadata={"help": "Chunk size for the layers"})

    def __post_init__(self):
        if not isinstance(self.target_modules, list):
            raise ValueError("target_modules must be a list of strings")
        if self.mean < 0:
            raise ValueError("mean must be >= 0")
        if self.std < 0:
            raise ValueError("std must be >= 0")
        if len(self.partition_limits) != 2 or not all((isinstance(x, int) and x > 0 for x in self.partition_limits)):
            raise ValueError("partition_limits must be a list of two positive integers")
        if len(self.merge_rate) != 2 or (not all(isinstance(x, float) and x > 0 for x in self.merge_rate)):
            raise ValueError("merge_rate must be a list of two positive floats")
        if len(self.regen_partitions_thresholds) != 2 or (not all(isinstance(x, float) and 0 <= x <= 1 for x in self.regen_partitions_thresholds)):
            raise ValueError("regen_partitions_thresholds must be a list of two floats between 0 and 1")
        if self.weight_quan_nbit <= 0:
            raise ValueError("weight_quan_nbit must be a positive integer")
        if self.input_quan_nbit <= 0:
            raise ValueError("input_quan_nbit must be a positive integer")
        if self.partitions_drop_rate < 0 or self.partitions_drop_rate > 1:
            raise ValueError("partitions_drop_rate must be between 0 and 1")
        if self.DFA_rank <= 0:
            raise ValueError("DFA_rank must be a positive integer")
        if self.chunk_K <= 0:
            raise ValueError("chunk_K must be a positive integer")
        

@dataclass
class BRTConfig(ConfigMixin):
    target_modules: Union[List[str], Literal["all"]]
    mean: Optional[float] = None
    std: Optional[float] = None
    partition_limits: Optional[Tuple[int, int]] = None
    merge_rate: Optional[Tuple[float, float]] = None
    regen_partitions_thresholds: Optional[Tuple[float, float]] = None
    partitions_drop_rate: Optional[float] = None
    DFA_rank: Optional[int] = None
    chunk_K: Optional[int] = None

    def __post_init__(self):
        if not isinstance(self.target_modules, (list, str)):
            raise ValueError("target_modules must be a list of strings or 'all'")
        if self.mean is not None and self.mean < 0:
            raise ValueError("mean must be >= 0")
        if self.std is not None and self.std < 0:
            raise ValueError("std must be >= 0")
        if self.partition_limits is not None:
            if len(self.partition_limits) != 2 or not all((isinstance(x, int) and x > 0 for x in self.partition_limits)):
                raise ValueError("partition_limits must be a list of two positive integers")
        if self.merge_rate is not None:
            if len(self.merge_rate) != 2 or (not all(isinstance(x, float) and x > 0 for x in self.merge_rate)):
                raise ValueError("merge_rate must be a list of two positive floats")
        if self.regen_partitions_thresholds is not None:
            if len(self.regen_partitions_thresholds) != 2 or (not all(isinstance(x, float) and 0 <= x <= 1 for x in self.regen_partitions_thresholds)):
                raise ValueError("regen_partitions_thresholds must be a list of two floats between 0 and 1")
        if self.partitions_drop_rate is not None:
            if not (0 <= self.partitions_drop_rate <= 1):
                raise ValueError("partitions_drop_rate must be between 0 and 1")
        if self.DFA_rank is not None:
            if self.DFA_rank <= 0:
                raise ValueError("DFA_rank must be positive")
        if self.chunk_K is not None:
            if self.chunk_K <= 0:
                raise ValueError("chunk_K must be positive")


def get_brqn_model(model, brqn_config: BRQNConfig):
    for target_module in brqn_config.target_modules:
        parts = target_module.split('.')
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        child_name = parts[-1]
        target_module = getattr(parent, child_name)
        brqn_module = StocLinear(
            in_features=target_module.in_features,
            out_features=target_module.out_features,
            mean=brqn_config.mean,
            std=brqn_config.std,
            partition_limits=brqn_config.partition_limits,
            merge_rate=brqn_config.merge_rate,
            regen_partitions_thresholds=brqn_config.regen_partitions_thresholds,
            input_quan_nbit=brqn_config.input_quan_nbit,
            weight_quan_nbit=brqn_config.weight_quan_nbit,
            partitions_drop_rate=brqn_config.partitions_drop_rate,
            DFA_rank=brqn_config.DFA_rank,
            chunk_K=brqn_config.chunk_K
        ).to(target_module.weight.device)
        setattr(parent, child_name, brqn_module)
    
    return model

    
def get_brt_model(model, brt_config: BRTConfig):
    if brt_config.target_modules == "all":
        target_modules = [name for name, module in model.named_modules() if isinstance(module, StocLinear)]
    else:
        target_modules = brt_config.target_modules
    
    for target_module in target_modules:
        module = model.get_submodule(target_module)
        module.frozen_all = False
        module.frozen_payload = False
        module.frozen_weights_para = True
        if brt_config.mean is not None:
            module.mean = brt_config.mean
        if brt_config.std is not None:
            module.std = brt_config.std
        if brt_config.partition_limits is not None:
            module.partition_limits = brt_config.partition_limits
        if brt_config.merge_rate is not None:
            module.merge_rate = brt_config.merge_rate
        if brt_config.regen_partitions_thresholds is not None:
            module.regen_partitions_thresholds = brt_config.regen_partitions_thresholds
        if brt_config.partitions_drop_rate is not None:
            module.partitions_drop_rate = brt_config.partitions_drop_rate
        if brt_config.DFA_rank is not None:
            module.DFA_rank = brt_config.DFA_rank
        if brt_config.chunk_K is not None:
            module.chunk_K = brt_config.chunk_K
    
    return model

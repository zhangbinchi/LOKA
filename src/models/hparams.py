import json
from dataclasses import asdict, dataclass
from typing import List, Union

import yaml


@dataclass
class HyperParams:
    @classmethod
    def from_json(cls, fpath):
        with open(fpath, "r") as f:
            data = json.load(f)
        return cls(**data)

    def construct_float_from_scientific_notation(config: dict):
        for key, value in config.items():
            if isinstance(value, str):
                try:
                    config[key] = float(value)
                except ValueError:
                    pass
        return config

    def to_dict(config) -> dict:
        return asdict(config)


@dataclass
class LoKaHyperParams(HyperParams):
    unlearn_lr: float
    edit_lr: float
    update_lr: float
    unlearn_epochs: int
    edit_epochs: int
    update_epochs: int
    seed: int
    warmup_ratio: float
    gamma: float
    merge_freq: int
    retrieve: bool
    replay: bool
    merge_alg: str
    norm_constraint: float
    inner_params: List[str]
    weights: Union[float, None]
    densities: Union[float, None]
    device: int
    alg_name: str
    model_name: str
    cache_dir: str
    model_parallel: bool = False
    use_chat_template: bool = False

    @classmethod
    def from_hparams(cls, hparams_name_or_path: str):
        if ".yaml" not in hparams_name_or_path:
            hparams_name_or_path = hparams_name_or_path + ".yaml"
        with open(hparams_name_or_path, "r") as stream:
            config = yaml.safe_load(stream)
            config = super().construct_float_from_scientific_notation(config)
        return cls(**config)

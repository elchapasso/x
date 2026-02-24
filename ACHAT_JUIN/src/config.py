import yaml
from dataclasses import dataclass, field
from typing import List
import os

@dataclass
class PathsConfig:
    data_dir: str
    flat_prime_file: str
    option_file: str
    output_dir: str

@dataclass
class BusinessAssumptions:
    quantity_tons: float
    contracts: int
    conversion_factor: float

@dataclass
class MonteCarloConfig:
    num_paths: int
    horizon_days: int
    seed: int

@dataclass
class OptionsConfig:
    risk_free_rate: float
    transaction_cost_per_contract: float

@dataclass
class StrategiesConfig:
    partial_basis_fixation_pcts: List[float]

@dataclass
class ProjectConfig:
    paths: PathsConfig
    business_assumptions: BusinessAssumptions
    monte_carlo: MonteCarloConfig
    options: OptionsConfig
    strategies: StrategiesConfig

    @classmethod
    def load(cls, filepath: str = "config.yaml") -> "ProjectConfig":
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Configuration file not found: {filepath}")
        
        with open(filepath, "r") as f:
            data = yaml.safe_load(f)
            
        return cls(
            paths=PathsConfig(**data["paths"]),
            business_assumptions=BusinessAssumptions(**data["business_assumptions"]),
            monte_carlo=MonteCarloConfig(**data["monte_carlo"]),
            options=OptionsConfig(**data["options"]),
            strategies=StrategiesConfig(**data["strategies"]),
        )

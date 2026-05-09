"""Minimal configuration helpers for the paper-aligned pipeline."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ModelConfig:
    """Configuration for model and transcoder."""

    base_model: str = "Qwen/Qwen3-8B"
    transcoder: str = "mwhanna/qwen3-8b-transcoders"
    dtype: str = "bfloat16"
    device: str = "cuda"


@dataclass
class SamplingConfig:
    """Configuration for branch sampling."""

    nucleus_p: float = 0.9
    temperature: float = 1.0
    max_tokens: int = 20
    stop_tokens: list[str] = field(default_factory=lambda: [".", "?", "!"])
    batch_size: int = 32


@dataclass
class EmbeddingConfig:
    """Configuration for contextual continuation embeddings."""

    model_name: str = "google/embeddinggemma-300m"
    batch_size: int = 32
    device: str = "cuda"


@dataclass
class PathConfig:
    """Project-relative paths for the clean duplicate."""

    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1])
    circuit_tracer: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1] / "circuit-tracer")
    results: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1] / "results")
    logs: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1] / "logs")

    def __post_init__(self) -> None:
        self.branch_sampling = self.project_root / "2_branch_sampling"
        self.attribution_graphs = self.project_root / "3_attribution_graphs"
        self.feature_extraction = self.project_root / "4_feature_extraction"
        self.gaussian_clustering = self.project_root / "5_gaussian_clustering"
        self.semantic_graphs = self.project_root / "6_semantic_graphs"
        self.validation = self.project_root / "7_validation"

        self.results_branch_sampling = self.results / "2_branch_sampling"
        self.results_attribution_graphs = self.results / "3_attribution_graphs"
        self.results_feature_extraction = self.results / "4_feature_extraction"
        self.results_clustering = self.results / "5_clustering"
        self.results_semantic_graphs = self.results / "6_semantic_graphs"
        self.results_validation = self.results / "7_validation"

    def ensure_dirs(self) -> None:
        for path in [
            self.results,
            self.logs,
            self.results_branch_sampling,
            self.results_attribution_graphs,
            self.results_feature_extraction,
            self.results_clustering,
            self.results_semantic_graphs,
            self.results_validation,
        ]:
            path.mkdir(parents=True, exist_ok=True)

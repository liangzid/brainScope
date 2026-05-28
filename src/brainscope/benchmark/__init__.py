"""BrainScope narrative benchmark — build pipeline.

Pipeline:
  download → segment → quality → cluster → annotate → manifest
"""

from brainscope.benchmark.download import download_all
from brainscope.benchmark.segment import segment_all
from brainscope.benchmark.quality import run_quality_pipeline
from brainscope.benchmark.cluster import cluster_narratives

__all__ = [
    "download_all",
    "segment_all",
    "run_quality_pipeline",
    "cluster_narratives",
]

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    model_dir: Path = Path(os.getenv("SURPLUSSYNC_MODEL_DIR", "artifacts/models"))
    data_path: Path = Path(
        os.getenv("SURPLUSSYNC_DATA_PATH", "data/generated/synthetic_school_days.csv")
    )
    allow_demo_fixture: bool = os.getenv("SURPLUSSYNC_ALLOW_DEMO_FIXTURE", "true").lower() == "true"
    safety_buffer_meals: int = 5


settings = Settings()

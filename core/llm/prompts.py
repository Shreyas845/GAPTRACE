"""Versioned prompt files (Addendum 3 C2): prompts/<name>/<version>.md.

A prompt's SHA-256 enters the LLM cache key and every result's provenance, so a prompt
edit always produces new cache entries and is visible in stored records.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from string import Template

from pydantic import BaseModel, ConfigDict

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"


class Prompt(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    version: str
    text: str
    sha256: str

    @property
    def ref(self) -> str:
        return f"{self.name}/{self.version}@{self.sha256[:12]}"

    def render(self, **values: str) -> str:
        """Fill $placeholders; a missing value raises instead of leaving a placeholder."""
        return Template(self.text).substitute(**values)


def load_prompt(name: str, version: str, directory: Path = PROMPTS_DIR) -> Prompt:
    path = directory / name / f"{version}.md"
    if not path.exists():
        raise FileNotFoundError(f"Prompt {name}/{version} not found at {path}")
    text = path.read_text(encoding="utf-8")
    return Prompt(name=name, version=version, text=text,
                  sha256=hashlib.sha256(text.encode("utf-8")).hexdigest())

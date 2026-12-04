from dataclasses import dataclass
from pathlib import Path

from rxquill.core.data_loader import DataPackLoader


@dataclass(frozen=True)
class AgentSkill:
    skill_id: str
    name: str
    path: str
    instructions: str


class SkillRegistry:
    """Discovers and loads reusable agent skill instructions."""

    def __init__(self, loader: DataPackLoader):
        self.loader = loader
        self._skills: dict[str, AgentSkill] = {}
        self.reload()

    def reload(self) -> None:
        skills_dir = "knowledge_base/agent_skills"
        files = self.loader.list_files(skills_dir, suffix=".md")
        loaded = {}

        for path in files:
            content = path.read_text(encoding="utf-8")
            skill_id = path.stem
            name = skill_id.removeprefix("SKILL_").replace("_", " ").title()

            loaded[skill_id] = AgentSkill(
                skill_id=skill_id,
                name=name,
                path=str(path.relative_to(self.loader.data_root)),
                instructions=content,
            )

        self._skills = loaded

    def list_skills(self) -> list[AgentSkill]:
        return sorted(self._skills.values(), key=lambda skill: skill.skill_id)

    def get(self, skill_id: str) -> AgentSkill:
        try:
            return self._skills[skill_id]
        except KeyError as exc:
            available = ", ".join(sorted(self._skills))
            raise KeyError(
                f"Unknown skill '{skill_id}'. Available skills: {available}"
            ) from exc

    def search(self, term: str) -> list[AgentSkill]:
        term = term.casefold()
        return [
            skill for skill in self._skills.values()
            if term in skill.skill_id.casefold()
            or term in skill.name.casefold()
            or term in skill.instructions.casefold()
        ]

    def __len__(self) -> int:
        return len(self._skills)

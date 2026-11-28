"""판정 라벨 체계와 수준 결정 규칙. 팀 결정에 따라 바꿀 수 있게 분리.

- 추출(sem_extract)은 항상 원문 그대로의 수준('금지'/'상의')을 언급(mention) 단위로 저장
- 같은 약물에 대한 언급들의 수준이 다르면 → resolve_level (D3: 보수적으로 강한 쪽 + 충돌 표시)
- 최종 판정만 LabelScheme 으로 접음 (D1: 3단계/이진) → 체계를 바꿔도 LLM 재실행 불필요
"""
from __future__ import annotations

from dataclasses import dataclass

SEVERITY = {"금지": 2, "상의": 1}


def resolve_level(mentions: list[dict]) -> tuple[str | None, bool]:
    """D3 (2026-11-27 결정): 같은 라벨 안에서 수준이 엇갈리면 강한 쪽(금지)을 택하고 충돌로 표시."""
    levels = {m.get("level") for m in mentions if m.get("level") in SEVERITY}
    if not levels:
        return None, False
    return max(levels, key=SEVERITY.get), len(levels) > 1


@dataclass(frozen=True)
class LabelScheme:
    name: str = "three_level"          # "three_level" | "binary"
    consult_as_warning: bool = True    # binary 일 때 '상의'를 경고로 볼지 (보수적 기본값)

    def __post_init__(self):
        if self.name not in ("three_level", "binary"):
            raise ValueError(f"unknown label scheme: {self.name}")

    @property
    def labels(self) -> tuple[str, ...]:
        return ("금지", "상의", "언급없음") if self.name == "three_level" else ("경고있음", "경고없음")

    @property
    def safe_label(self) -> str:
        """'상호작용 경고가 없다'로 집계할 라벨."""
        return "언급없음" if self.name == "three_level" else "경고없음"

    def verdict(self, levels: list[str]) -> str:
        """한 제품에서 복용약과 매칭된 경고 수준들 → 최종 라벨."""
        has_ban, has_consult = "금지" in levels, "상의" in levels
        if self.name == "three_level":
            return "금지" if has_ban else "상의" if has_consult else "언급없음"
        warn = has_ban or (has_consult and self.consult_as_warning)
        return "경고있음" if warn else "경고없음"


def get_scheme(name: str = "three_level", consult_as_warning: bool = True) -> LabelScheme:
    return LabelScheme(name, consult_as_warning)

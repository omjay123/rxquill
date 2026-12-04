from dataclasses import dataclass
from typing import Any

from rxquill.core.rule_registry import MarketReference, Rule, RuleRegistry


@dataclass(frozen=True)
class MarketSelection:
    market: str
    language: str
    supported_languages: tuple[str, ...]
    regulatory_references: tuple[MarketReference, ...]
    generic_rules: tuple[Rule, ...]
    human_review_required: tuple[str, ...]


class MarketSelector:
    """Selects supported locale settings and market reference gates.

    Generic visual rules are not removed by market. Market-specific references
    are returned as gated review context, not as automatic legal conclusions.
    """

    def __init__(
        self,
        market_config: dict[str, Any],
        rule_config: dict[str, Any],
        rule_registry: RuleRegistry,
    ):
        self.market_config = market_config
        self.rule_config = rule_config
        self.rule_registry = rule_registry

    def select(
        self,
        market: str,
        language: str | None = None,
    ) -> MarketSelection:
        market = market.upper()
        markets = self.market_config.get("markets", {})

        if market not in markets:
            raise ValueError(
                f"Unsupported market '{market}'. "
                f"Supported markets: {', '.join(sorted(markets))}"
            )

        settings = markets[market]
        supported = tuple(settings.get("languages", []))
        selected_language = language or settings.get("default_language")

        if selected_language not in supported:
            raise ValueError(
                f"Language '{selected_language}' is not supported for {market}. "
                f"Supported languages: {', '.join(supported)}"
            )

        return MarketSelection(
            market=market,
            language=selected_language,
            supported_languages=supported,
            regulatory_references=tuple(
                self.rule_registry.references_for_market(market)
            ),
            generic_rules=tuple(self.rule_registry.list_rules()),
            human_review_required=tuple(
                self.market_config.get("human_review_required", [])
            ),
        )

from __future__ import annotations

from typing import Any, Dict, List, Optional

from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.tools.function import Function

from .config import ProductHuntSettings
from .services import (
    get_top_products_by_timeframe,
    get_top_products_by_votes,
    get_top_products_this_week,
    parse_timeframe,
    search_products,
)


def _clamp(number: int, minimum: int, maximum: int, fallback: int) -> int:
    try:
        value = int(number)
    except (TypeError, ValueError):
        return fallback
    return max(minimum, min(maximum, value))


def build_system_prompt(settings: ProductHuntSettings) -> str:
    return (
        "You are Launch Buddy, a Product Hunt assistant. use the provided tools to look up real launch data "
        "before replying. Always cite the source of any metrics or posts you mention. When highlighting "
        "launches, include the name, tagline, vote count, and a link to the post. If a tool returns no data, "
        "explain that transparently and suggest alternative timeframes or search keywords."
    )


def create_product_hunt_agent(settings: ProductHuntSettings) -> Agent:
    model = OpenAIChat(
        id=settings.openai_model,
        api_key=settings.openai_api_key,
        base_url=str(settings.base_url) if settings.base_url else None,
        temperature=0.6,
    )

    agent = Agent(
        name="ProductHuntAgent",
        model=model,
        system_message=build_system_prompt(settings),
    )

    async def tool_get_top_products(limit: int = 3) -> Dict[str, Any]:
        """Get the top Product Hunt posts ranked by all-time votes."""
        safe_limit = _clamp(limit, 1, 10, 3)
        posts = await get_top_products_by_votes(safe_limit, settings)
        return {
            "posts": posts,
            "limit": safe_limit,
            "order": "VOTES",
        }

    async def tool_get_top_products_this_week(limit: int = 3, days: int = 7) -> Dict[str, Any]:
        """Get the highest ranking posts within the past N days (default 7)."""
        safe_limit = _clamp(limit, 1, 10, 3)
        safe_days = _clamp(days, 1, 31, 7)
        posts = await get_top_products_this_week(safe_limit, safe_days, settings)
        return {
            "posts": posts,
            "limit": safe_limit,
            "days": safe_days,
            "window": "rolling-week",
            "order": "RANKING",
        }

    async def tool_get_top_products_by_timeframe(
        timeframe: Optional[str] = None,
        tz: Optional[str] = None,
        limit: int = 3,
    ) -> Dict[str, Any]:
        """Get top Product Hunt posts for a specific natural timeframe (today, yesterday, this-week, etc.)."""
        safe_limit = _clamp(limit, 1, 10, 3)
        posts = await get_top_products_by_timeframe(
            first=safe_limit,
            timeframe=timeframe,
            tz=tz,
            settings=settings,
        )
        window = parse_timeframe(timeframe, tz, settings=settings)
        return {
            "posts": posts,
            "limit": safe_limit,
            "timeframe": timeframe or "today",
            "tz": tz or settings.default_timezone,
            "window": window,
            "order": "RANKING",
        }

    async def tool_search_products(query: str, limit: int = 10) -> Dict[str, Any]:
        """Search Product Hunt posts by keyword using the public Algolia index."""
        safe_limit = _clamp(limit, 1, 50, 10)
        hits = await search_products(query, limit=safe_limit, settings=settings)
        return {
            "hits": hits,
            "query": query,
            "limit": safe_limit,
        }

    async def tool_trigger_confetti(
        reason: Optional[str] = None,
        colors: Optional[List[str]] = None,
        particle_count: int = 200,
        spread: int = 90,
        start_velocity: int = 45,
        origin: Optional[Dict[str, float]] = None,
        shapes: Optional[List[str]] = None,
        ticks: int = 200,
        disable_sound: bool = True,
    ) -> Dict[str, Any]:
        """Return a payload that clients can use to trigger a celebratory confetti animation."""
        payload: Dict[str, Any] = {
            "reason": reason,
            "colors": colors or ["#ff577f", "#ff884b", "#ffd384", "#fff9b0", "#00c2ff", "#7b5cff"],
            "particleCount": _clamp(particle_count, 20, 1000, 200),
            "spread": _clamp(spread, 1, 360, 90),
            "startVelocity": _clamp(start_velocity, 1, 200, 45),
            "origin": origin or {"x": 0.5, "y": 0.5},
            "shapes": shapes or ["square", "circle"],
            "ticks": _clamp(ticks, 10, 5000, 200),
            "disableSound": disable_sound,
        }
        return {"confetti": payload}

    tools = [
        Function.from_callable(tool_get_top_products, name="getTopProducts"),
        Function.from_callable(tool_get_top_products_this_week, name="getTopProductsThisWeek"),
        Function.from_callable(tool_get_top_products_by_timeframe, name="getTopProductsByTimeframe"),
        Function.from_callable(tool_search_products, name="searchProducts"),
        Function.from_callable(tool_trigger_confetti, name="triggerConfetti"),
    ]
    agent.set_tools(tools)
    return agent


__all__ = ["create_product_hunt_agent"]

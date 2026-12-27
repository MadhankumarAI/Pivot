"""One entry point for any scenario: synthetic family or real-geometry site.

Family keys:  "grid_town" | "valley" | "wui_sprawl"   synthetic layouts
              "real:<site_key>"                          real OSM geometry + real historical weather
Reward, audit and evaluation code rebuild worlds through this function, so a (family, seed) pair
in a dataset row always maps back to exactly one world.
"""

from pivot.scenarios.generator import Family, Scenario, generate_scenario


def get_scenario(family: str, seed: int) -> Scenario:
    if str(family).startswith("real:"):
        from pivot.realworld.builder import build_site_scenario

        return build_site_scenario(str(family).split(":", 1)[1], seed)
    return generate_scenario(Family(family), seed)

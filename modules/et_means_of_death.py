"""ET: Legacy means of death -> plain-language causes for the generic combat tracker.

ET-specific: only the ET integration imports this. It turns the engine's ``meansOfDeath_t`` number
from an obituary into a cause a viewer would say out loud ("flamethrower", "artillery") plus a
game-neutral category the tracker understands. Raw MOD numbers never leave the integration.

Source of the enum (copied in order, numbers counted from MOD_UNKNOWN = 0, never guessed):
    https://github.com/etlegacy/etlegacy/blob/3d04da06a2dafe9865073f6302afb6180f6d2e60/src/game/bg_public.h
    etlegacy master at commit 3d04da06a2dafe9865073f6302afb6180f6d2e60 (2026-12-03); the file last
    changed in c6dbf323d8001d67544bccf0193018decf675752 (2026-11-21). The enum is ``typedef enum { ... }
    meansOfDeath_t`` ending in MOD_NUM_MODS = 67.
Engine facts this module relies on (same commit, src/game/g_combat.c ``player_die``): the obituary's
killer is the attacker's client number, or ENTITYNUM_WORLD (1022) when no client is to blame; a fall
after a shove is reported as MOD_SHOVE with the pusher as killer.
"""
from __future__ import annotations

from dataclasses import dataclass

SOURCE_URL = ("https://github.com/etlegacy/etlegacy/blob/3d04da06a2dafe9865073f6302afb6180f6d2e60/"
              "src/game/bg_public.h")

MEANS_OF_DEATH: dict[int, str] = {
    0: "MOD_UNKNOWN", 1: "MOD_MACHINEGUN", 2: "MOD_BROWNING", 3: "MOD_MG42", 4: "MOD_GRENADE",
    5: "MOD_KNIFE", 6: "MOD_LUGER", 7: "MOD_COLT", 8: "MOD_MP40", 9: "MOD_THOMPSON", 10: "MOD_STEN",
    11: "MOD_GARAND", 12: "MOD_SILENCER", 13: "MOD_FG42", 14: "MOD_FG42SCOPE", 15: "MOD_PANZERFAUST",
    16: "MOD_GRENADE_LAUNCHER", 17: "MOD_FLAMETHROWER", 18: "MOD_GRENADE_PINEAPPLE", 19: "MOD_MAPMORTAR",
    20: "MOD_MAPMORTAR_SPLASH", 21: "MOD_KICKED", 22: "MOD_DYNAMITE", 23: "MOD_AIRSTRIKE", 24: "MOD_SYRINGE",
    25: "MOD_AMMO", 26: "MOD_ARTY", 27: "MOD_WATER", 28: "MOD_SLIME", 29: "MOD_LAVA", 30: "MOD_CRUSH",
    31: "MOD_TELEFRAG", 32: "MOD_FALLING", 33: "MOD_SUICIDE", 34: "MOD_TARGET_LASER", 35: "MOD_TRIGGER_HURT",
    36: "MOD_EXPLOSIVE", 37: "MOD_CARBINE", 38: "MOD_KAR98", 39: "MOD_GPG40", 40: "MOD_M7",
    41: "MOD_LANDMINE", 42: "MOD_SATCHEL", 43: "MOD_SMOKEBOMB", 44: "MOD_MOBILE_MG42",
    45: "MOD_SILENCED_COLT", 46: "MOD_GARAND_SCOPE", 47: "MOD_CRUSH_CONSTRUCTION",
    48: "MOD_CRUSH_CONSTRUCTIONDEATH", 49: "MOD_CRUSH_CONSTRUCTIONDEATH_NOATTACKER", 50: "MOD_K43",
    51: "MOD_K43_SCOPE", 52: "MOD_MORTAR", 53: "MOD_AKIMBO_COLT", 54: "MOD_AKIMBO_LUGER",
    55: "MOD_AKIMBO_SILENCEDCOLT", 56: "MOD_AKIMBO_SILENCEDLUGER", 57: "MOD_SMOKEGRENADE",
    58: "MOD_SWAP_PLACES", 59: "MOD_SWITCHTEAM", 60: "MOD_SHOVE", 61: "MOD_KNIFE_KABAR",
    62: "MOD_MOBILE_BROWNING", 63: "MOD_MORTAR2", 64: "MOD_BAZOOKA", 65: "MOD_BACKSTAB", 66: "MOD_MP34",
}
MOD_NUM_MODS = 67
WORLD_KILLER = 1022        # ENTITYNUM_WORLD: nobody to blame
MAX_CLIENTS = 64           # client numbers are 0..63; anything else as a killer is the world


@dataclass(frozen=True)
class DeathCause:
    """Plain-language cause, generic category, and the tracker hints for one means of death.

    notable: worth a reaction on its own. repeats: "it got me again" when it recurs. fight: False for
    engine bookkeeping deaths (switching team, swapping places) that are not combat at all.
    """
    cause: str
    category: str
    notable: bool = False
    repeats: bool = False
    fight: bool = True


def _bullet(cause: str) -> DeathCause:
    return DeathCause(cause, "bullet")


def _env(cause: str) -> DeathCause:
    return DeathCause(cause, "environment")


_ARTILLERY = DeathCause("artillery", "artillery", repeats=True)
_MORTAR = DeathCause("mortar", "artillery", repeats=True)
_GRENADE = DeathCause("grenade", "explosive")
_RIFLE_GRENADE = DeathCause("rifle grenade", "explosive")
_TANK_MG = _bullet("tank machine gun")
_CRUSHED_BUILD = _env("crushed by construction")

CAUSES: dict[str, DeathCause] = {
    "MOD_UNKNOWN": DeathCause("unknown", "unknown"),
    "MOD_MACHINEGUN": _bullet("mounted machine gun"),
    "MOD_BROWNING": _TANK_MG,
    "MOD_MG42": _TANK_MG,
    "MOD_GRENADE": _GRENADE,
    "MOD_KNIFE": DeathCause("knife", "melee"),
    "MOD_LUGER": _bullet("Luger"),
    "MOD_COLT": _bullet("Colt"),
    "MOD_MP40": _bullet("MP40"),
    "MOD_THOMPSON": _bullet("Thompson"),
    "MOD_STEN": _bullet("Sten"),
    "MOD_GARAND": _bullet("Garand"),
    "MOD_SILENCER": _bullet("silenced Luger"),
    "MOD_FG42": _bullet("FG42"),
    "MOD_FG42SCOPE": _bullet("scoped FG42"),
    "MOD_PANZERFAUST": DeathCause("Panzerfaust", "explosive"),
    "MOD_GRENADE_LAUNCHER": _GRENADE,
    "MOD_FLAMETHROWER": DeathCause("flamethrower", "fire", notable=True),
    "MOD_GRENADE_PINEAPPLE": _GRENADE,
    "MOD_MAPMORTAR": _MORTAR,
    "MOD_MAPMORTAR_SPLASH": _MORTAR,
    "MOD_KICKED": DeathCause("kick", "melee"),
    "MOD_DYNAMITE": DeathCause("dynamite", "explosive"),
    "MOD_AIRSTRIKE": DeathCause("airstrike", "airstrike", repeats=True),
    "MOD_SYRINGE": DeathCause("syringe", "melee"),
    "MOD_AMMO": DeathCause("ammo pack", "melee"),
    "MOD_ARTY": _ARTILLERY,
    "MOD_WATER": _env("drowning"),
    "MOD_SLIME": _env("slime"),
    "MOD_LAVA": _env("lava"),
    "MOD_CRUSH": _env("crushed"),
    "MOD_TELEFRAG": _env("telefrag"),
    "MOD_FALLING": _env("falling"),
    "MOD_SUICIDE": DeathCause("suicide", "self"),
    "MOD_TARGET_LASER": _env("laser"),
    "MOD_TRIGGER_HURT": _env("map hazard"),
    "MOD_EXPLOSIVE": DeathCause("explosion", "explosive"),
    "MOD_CARBINE": _bullet("M1 Carbine"),
    "MOD_KAR98": _bullet("Kar98"),
    "MOD_GPG40": _RIFLE_GRENADE,
    "MOD_M7": _RIFLE_GRENADE,
    "MOD_LANDMINE": DeathCause("landmine", "explosive", repeats=True),
    "MOD_SATCHEL": DeathCause("satchel", "explosive"),
    "MOD_SMOKEBOMB": DeathCause("smoke canister", "melee"),
    "MOD_MOBILE_MG42": _bullet("MG42"),
    "MOD_SILENCED_COLT": _bullet("silenced Colt"),
    "MOD_GARAND_SCOPE": _bullet("scoped Garand"),
    "MOD_CRUSH_CONSTRUCTION": _CRUSHED_BUILD,
    "MOD_CRUSH_CONSTRUCTIONDEATH": _CRUSHED_BUILD,
    "MOD_CRUSH_CONSTRUCTIONDEATH_NOATTACKER": _CRUSHED_BUILD,
    "MOD_K43": _bullet("K43"),
    "MOD_K43_SCOPE": _bullet("scoped K43"),
    "MOD_MORTAR": _MORTAR,
    "MOD_AKIMBO_COLT": _bullet("dual Colts"),
    "MOD_AKIMBO_LUGER": _bullet("dual Lugers"),
    "MOD_AKIMBO_SILENCEDCOLT": _bullet("dual silenced Colts"),
    "MOD_AKIMBO_SILENCEDLUGER": _bullet("dual silenced Lugers"),
    "MOD_SMOKEGRENADE": DeathCause("smoke grenade", "melee"),
    "MOD_SWAP_PLACES": DeathCause("swapped places", "self", fight=False),
    "MOD_SWITCHTEAM": DeathCause("team switch", "self", fight=False),
    "MOD_SHOVE": DeathCause("shoved off a ledge", "melee"),
    "MOD_KNIFE_KABAR": DeathCause("KA-BAR knife", "melee"),
    "MOD_MOBILE_BROWNING": _bullet("Browning"),
    "MOD_MORTAR2": _MORTAR,
    "MOD_BAZOOKA": DeathCause("Bazooka", "explosive"),
    "MOD_BACKSTAB": DeathCause("backstab", "melee", notable=True),
    "MOD_MP34": _bullet("MP34"),
}
UNKNOWN_CAUSE = CAUSES["MOD_UNKNOWN"]


def describe(means: object) -> DeathCause:
    """The cause for an obituary's MOD number; anything unknown or malformed reads as "unknown"."""
    try:
        number = int(means)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return UNKNOWN_CAUSE
    return CAUSES.get(MEANS_OF_DEATH.get(number, ""), UNKNOWN_CAUSE)


def is_world(killer_slot: object) -> bool:
    """True when the obituary's killer number is not a client (ENTITYNUM_WORLD or out of range)."""
    return not isinstance(killer_slot, int) or not 0 <= killer_slot < MAX_CLIENTS

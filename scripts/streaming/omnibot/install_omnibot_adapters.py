"""Install Hikari's own Omni-Bot adapters into an existing Omni-Bot ET install without shipping vendor files.

Copies the project-owned scripts under adapters/ and applies a few anchored edits to the operator's own stock
Omni-Bot files (one ExecScript hook, Hikari's named profile generated from def_bot.gm, Hikari-only artillery
dodge). Every anchor must match exactly once or nothing is written. Changed vendor files get a one-time
`<name>.hikari-backup`; --uninstall restores them and removes the Hikari files.

    py -3.13 install_omnibot_adapters.py --omnibot-path "C:/Games/omni-bot" --check
    py -3.13 install_omnibot_adapters.py --omnibot-path "C:/Games/omni-bot"
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

ADAPTERS = Path(__file__).resolve().parent / "adapters"
BACKUP = ".hikari-backup"

# target, source (None = edit the target in place), [(exact unique anchor, replacement)]
HOOKS = (
    ("et/scripts/et_autoexec.gm", None, [
        ('ExecScript("et_commands.gm");\n', 'ExecScript("et_commands.gm");\nExecScript("hikari_game_plugin.gm");\n'),
    ]),
    ("et/scripts/hikari_bot.gm", "et/scripts/def_bot.gm", [
        ("// Default ET Bot Profile\n",
         "// Hikari's named ET bot profile: the stock default profile plus a Hikari-only skill (HikariSkill).\n"),
        ("// this.ProfileSkill = 3;\n",
         "// this.ProfileSkill = 3;\nthis.ProfileSkill = 5;\nif (HikariSkill) { this.ProfileSkill = HikariSkill.aim; }\n"),
        ("// this.moveskill = 3;\n",
         "// this.moveskill = 3;\nthis.moveskill = 3;\nif (HikariSkill) { this.moveskill = HikariSkill.move; }\n"
         'print("HIKARI_PROFILE_LOADED", this.Name, this.ProfileSkill, this.moveskill);\n'),
    ]),
    ("et/scripts/goals/goal_watchforprojectile.gm", None, [
        ("\t\tthis.AvoidRadius[ CLASS.GRENADE ] = 320;\n\t}\n",
         "\t\tthis.AvoidRadius[ CLASS.GRENADE ] = 320;\n\t}\n"
         "\tif ( CLASS.ARTY && !this.AvoidRadius[ CLASS.ARTY ] ) {\n"
         "\t\tthis.AvoidRadius[ CLASS.ARTY ] = 400;\n\t}\n"),
        ("\t\tif ( entClass == CLASS.SMOKEMARKER || /*entClass == CLASS.ARTY ||*/ entClass == CLASS.GRENADE ) {\n",
         "\t\t// Hikari only: dodge artillery too, at most once per 8s, so arty spam can't pin her down\n"
         "\t\thikariArty = false;\n"
         '\t\tif ( CLASS.ARTY && entClass == CLASS.ARTY && this.Bot && this.Bot.Name == "Hikari"\n'
         "\t\t\t&& (!this.Bot.HikariArtyAt || GetTime() - this.Bot.HikariArtyAt > 8) ) {\n"
         "\t\t\thikariArty = true;\n\t\t}\n"
         "\t\tif ( entClass == CLASS.SMOKEMARKER || /*entClass == CLASS.ARTY ||*/ entClass == CLASS.GRENADE"
         " || hikariArty ) {\n"),
        ("\t\t\t\tthis.Priority = 0.95;\n",
         "\t\t\t\tthis.Priority = 0.95;\n\t\t\t\tif ( hikariArty ) {\n"
         "\t\t\t\t\tthis.Bot.HikariArtyAt = GetTime();\n"
         '\t\t\t\t\tprint("HIKARI_GAME_ARTY_AVOID");\n\t\t\t\t}\n'),
    ]),
)


class InstallError(Exception):
    pass


def read_text(path):
    raw = path.read_bytes().decode("utf-8")
    return raw.replace("\r\n", "\n"), "\r\n" in raw


def hooked(root, target, source, edits):
    """-> new text (LF) or None when already applied; raises when an anchor is missing or ambiguous."""
    origin = root / (source or target)
    if not origin.is_file():
        raise InstallError(f"missing stock Omni-Bot file {source or target}")
    text, crlf = read_text(origin)
    if source is None and all(new in text for _old, new in edits):
        return None, crlf
    for old, new in edits:
        if source is None and new in text:
            continue
        if text.count(old) != 1:
            raise InstallError(f"{source or target}: anchor {old.strip()[:60]!r} found {text.count(old)} times "
                               "(unsupported Omni-Bot version or local edits)")
        text = text.replace(old, new)
    return text, crlf


def plan(root):
    """-> [(path, bytes, edits_vendor_file)] still to write. Validates everything before any write."""
    root = Path(root)
    if not (root / "et" / "scripts" / "et_autoexec.gm").is_file():
        raise InstallError(f"{root} is not an Omni-Bot install (et/scripts/et_autoexec.gm missing)")
    writes = []
    for file in sorted(path for path in ADAPTERS.rglob("*") if path.is_file()):
        target = root / file.relative_to(ADAPTERS)
        data = file.read_bytes()
        if not target.is_file() or target.read_bytes() != data:
            writes.append((target, data, False))
    for target, source, edits in HOOKS:
        text, crlf = hooked(root, target, source, edits)
        if text is None:
            continue
        data = (text.replace("\n", "\r\n") if crlf else text).encode("utf-8")
        path = root / target
        if not path.is_file() or path.read_bytes() != data:
            writes.append((path, data, source is None))
    return writes


def install(root):
    writes = plan(root)
    for path, data, vendor in writes:
        backup = path.with_name(path.name + BACKUP)
        if vendor and not backup.exists():
            shutil.copy2(path, backup)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return writes


def uninstall(root):
    root = Path(root)
    changed = []
    for file in ADAPTERS.rglob("*"):
        target = root / file.relative_to(ADAPTERS)
        if file.is_file() and target.is_file():
            target.unlink()
            changed.append(target)
    for target, source, _edits in HOOKS:
        path = root / target
        backup = path.with_name(path.name + BACKUP)
        if source is not None and path.is_file():
            path.unlink()
            changed.append(path)
        elif backup.is_file():
            backup.replace(path)
            changed.append(path)
    return changed


def main(argv=None):
    parser = argparse.ArgumentParser(description="Install Hikari's Omni-Bot adapters into your Omni-Bot install")
    parser.add_argument("--omnibot-path", type=Path, required=True,
                        help="Omni-Bot folder that contains et/ and global_scripts/")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="report what is missing; write nothing")
    action.add_argument("--uninstall", action="store_true", help="restore backups and remove Hikari files")
    args = parser.parse_args(argv)
    try:
        if args.uninstall:
            for path in uninstall(args.omnibot_path):
                print(f"restored/removed {path}")
            return 0
        writes = plan(args.omnibot_path) if args.check else install(args.omnibot_path)
    except (OSError, UnicodeDecodeError, InstallError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    for path, _data, vendor in writes:
        print(("pending " if args.check else "wrote ") + ("(hooked) " if vendor else "") + str(path))
    if args.check:
        print("installed" if not writes else f"{len(writes)} file(s) pending")
        return 1 if writes else 0
    print("Hikari Omni-Bot adapters installed" if writes else "already installed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

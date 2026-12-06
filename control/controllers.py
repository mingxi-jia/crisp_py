"""The controllers the robot server can be started with (--controller NAME).

config/controllers.yaml maps a name to a control space and the parameter file
loaded onto that controller, so the space is a property of the controller and
not a separate flag:

    python -m control.controllers            # list them
"""

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
CONTROLLERS_FILE = CONFIG_DIR / "controllers.yaml"
SPACES = ("cartesian", "joint")
# What a cartesian parameter file must set: without these it is not a
# Cartesian impedance profile, whatever the registry says.
CARTESIAN_KEYS = tuple(f"task.k_pos_{a}" for a in "xyz")


class ControllerError(ValueError):
    """An unknown controller, or one whose entry or file cannot be used."""


@dataclass(frozen=True)
class Controller:
    name: str
    space: str          # "cartesian" or "joint"
    file: str           # as given to the parameter client, e.g. config/control/x.yaml
    path: Path          # absolute


def _registry(path: Path = CONTROLLERS_FILE) -> dict:
    try:
        data = yaml.safe_load(path.read_text()) or {}
    except (OSError, yaml.YAMLError) as e:
        raise ControllerError(f"{path}: {e}") from e
    if not isinstance(data, dict) or not isinstance(data.get("controllers"), dict):
        raise ControllerError(f"{path.name}: expected a `controllers:` mapping")
    return data


def available(path: Path = CONTROLLERS_FILE) -> list[str]:
    return list(_registry(path)["controllers"])


def default_name(path: Path = CONTROLLERS_FILE) -> str:
    data = _registry(path)
    name = data.get("default")
    if name not in data["controllers"]:
        raise ControllerError(f"{path.name}: default {name!r} is not a listed controller")
    return name


def load_controller(name: str | None = None, path: Path = CONTROLLERS_FILE) -> Controller:
    """The controller called `name` (the registry's default when None),
    checked: known space, file present, and a cartesian controller's file
    really sets the Cartesian stiffness."""
    data = _registry(path)
    if name is None:
        name = default_name(path)
    name = str(name)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ControllerError(f"bad controller name {name!r}")
    entry = data["controllers"].get(name)
    if entry is None:
        raise ControllerError(
            f"unknown controller {name!r}; {path.name} lists: {', '.join(data['controllers'])}")
    if not isinstance(entry, dict):
        raise ControllerError(f"{path.name}: {name}: expected `space` and `file`")
    space, rel = entry.get("space"), entry.get("file")
    if space not in SPACES:
        raise ControllerError(f"{path.name}: {name}: space must be one of {SPACES}, got {space!r}")
    if not isinstance(rel, str) or not rel:
        raise ControllerError(f"{path.name}: {name}: missing `file`")
    full = (path.parent / rel).resolve()
    try:
        params = yaml.safe_load(full.read_text())
    except (OSError, yaml.YAMLError) as e:
        raise ControllerError(f"controller {name!r}: {full}: {e}") from e
    if not isinstance(params, dict):
        raise ControllerError(f"controller {name!r}: {full} is not a mapping of parameters")
    if space == "cartesian":
        bad = [k for k in CARTESIAN_KEYS
               if not isinstance(params.get(k), (int, float)) or isinstance(params.get(k), bool)]
        if bad:
            raise ControllerError(
                f"controller {name!r} is listed as cartesian, but {full.name} "
                f"does not set {', '.join(bad)}")
    try:        # the form the rest of the code and the recordings use
        shown = str(full.relative_to(CONFIG_DIR.parent))
    except ValueError:
        shown = str(full)
    return Controller(name=name, space=space, file=shown, path=full)


def main():
    default = default_name()
    for name in available():
        try:
            c = load_controller(name)
            line = f"{c.space:<10} {c.file}"
        except ControllerError as e:
            line = f"UNUSABLE: {e}"
        print(f"  {name:<16} {line}{'   (default)' if name == default else ''}")


if __name__ == "__main__":
    main()

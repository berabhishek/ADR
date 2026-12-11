"""Deterministic projection of Sensor OTLP payloads."""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

_MAX_DEPTH = 32
_OMIT = object()
_Path = Tuple[str, ...]
_PathTree = Dict[str, "_PathTree"]


@dataclass(frozen=True)
class FieldRules:
    """Literal paths to include and exclude for one payload surface."""

    allow: Optional[Tuple[_Path, ...]] = ()
    exclude: Tuple[_Path, ...] = ()


@dataclass(frozen=True)
class PrivacyPolicy:
    """An omitted surface projects to an empty object."""

    body: FieldRules = FieldRules()
    attributes: FieldRules = FieldRules()
    resource: FieldRules = FieldRules()


def _parse_paths(value: Any) -> Tuple[_Path, ...]:
    if not isinstance(value, list):
        raise ValueError("privacy rules must be lists of paths")
    paths = set()
    for path in value:
        if (
            not isinstance(path, list)
            or not 1 <= len(path) <= _MAX_DEPTH
            or not all(isinstance(key, str) and key for key in path)
        ):
            raise ValueError("privacy paths must contain 1 to 32 non-empty string keys")
        for key in path:
            key.encode("utf-8")
        paths.add(tuple(path))
    return tuple(sorted(paths))


def _parse_rules(value: Any) -> FieldRules:
    if not isinstance(value, dict) or set(value) - {"allow", "exclude"}:
        raise ValueError("privacy surfaces must contain only allow and exclude rules")
    exclude = _parse_paths(value.get("exclude", []))
    if "allow" in value:
        return FieldRules(_parse_paths(value["allow"]), exclude)
    if exclude:
        return FieldRules(None, exclude)
    raise ValueError("privacy surfaces require an allow list or a non-empty exclude list")


def parse_privacy_policy(value: Any) -> PrivacyPolicy:
    if not isinstance(value, dict) or set(value) - {"body", "attributes", "resource"}:
        raise ValueError("privacy must be an object with body, attributes or resource rules")
    return PrivacyPolicy(**{key: _parse_rules(rules) for key, rules in value.items()})


def _path_tree(paths: Tuple[_Path, ...]) -> _PathTree:
    tree: _PathTree = {}
    for path in paths:
        node = tree
        for key in path[:-1]:
            if key in node and not node[key]:
                break  # A shorter path already selected the entire subtree.
            node = node.setdefault(key, {})
        else:
            node[path[-1]] = {}
    return tree


class FieldProjector:
    """Compile paths once and build independent, OTLP-compatible values."""

    def __init__(self, rules: FieldRules):
        self._allow = None if rules.allow is None else _path_tree(rules.allow)
        self._exclude = _path_tree(rules.exclude)

    def project(self, value: dict) -> dict:
        if type(value) is not dict:
            raise ValueError("privacy projection requires a payload object")
        if self._allow == {}:
            return {}
        result = _project_value(value, self._allow, self._exclude, depth=0)
        return {} if result is _OMIT else result


# An empty allow trie at the root means no allowed keys. At a terminal key
# in either trie, it selects the entire subtree.
def _project_value(value: Any, allow: Optional[_PathTree], exclude: _PathTree, depth: int) -> Any:
    if depth > _MAX_DEPTH:
        raise ValueError("privacy payload nesting is too deep")

    if type(value) is dict:
        projected = {}
        for key, child in value.items():
            if allow is not None and key not in allow:
                continue
            denied = exclude.get(key)
            if denied == {}:
                continue
            if type(key) is not str or not key:
                raise ValueError("privacy payload keys must be non-empty strings")
            key.encode("utf-8")
            allowed = None if allow is None else allow[key] or None
            result = _project_value(child, allowed, denied or {}, depth + 1)
            if result is not _OMIT:
                projected[key] = result
        return projected if projected or allow is None else _OMIT

    if type(value) in (list, tuple):
        items = []
        for child in value:
            result = _project_value(child, allow, exclude, depth + 1)
            if result is not _OMIT:
                items.append(result)
        return items if items or allow is None else _OMIT

    # Drop a scalar at a path that is configured to contain nested rules.
    if allow is not None or exclude:
        return _OMIT
    if type(value) is str:
        value.encode("utf-8")
    elif type(value) is int:
        if not -(1 << 63) <= value < (1 << 63):
            raise ValueError("privacy payload integer exceeds OTLP range")
    elif value is not None and type(value) not in (bool, float, bytes):
        raise ValueError("privacy payload contains an unsupported value")
    return value

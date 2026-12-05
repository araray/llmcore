"""Interpret the robots rules relevant to an anonymous GET."""

import re
from dataclasses import dataclass
from fnmatch import fnmatchcase
from urllib.parse import quote

_GLOB_ESCAPES = str.maketrans({"[": "[[]", "]": "[]]", "?": "[?]"})
_ENCODED_BYTE = re.compile(r"%([0-9a-fA-F]{2})")
_UNRESERVED = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._~")


def _percent_normalize(value: str) -> str:
    def normalize_byte(match: re.Match[str]) -> str:
        char = chr(int(match[1], 16))
        return char if char in _UNRESERVED else match[0].upper()

    return _ENCODED_BYTE.sub(normalize_byte, value)


@dataclass(frozen=True, slots=True)
class RobotsRules:
    entries: tuple[tuple[str, bool], ...]

    def allows(self, path: str) -> bool:
        path = _percent_normalize(path)
        best = (-1, True)
        for pattern, allowed in self.entries:
            exact_end = pattern.endswith("$")
            rule = pattern[:-1] if exact_end else pattern
            pattern = _percent_normalize(quote(rule, safe="/:*%?=&-._~!+,;@$'()"))
            glob = pattern.translate(_GLOB_ESCAPES)
            if fnmatchcase(path, glob if exact_end else glob + "*"):
                best = max(best, (len(pattern.replace("*", "")), allowed))
        return best[1]

    @classmethod
    def parse(cls, body: bytes, user_agent: str) -> "RobotsRules":
        product = re.split(r"[/ ]", user_agent, maxsplit=1)[0].lower()
        groups: list[tuple[list[str], list[tuple[str, bool]]]] = []
        agents: list[str] = []
        rules: list[tuple[str, bool]] = []
        saw_rule = False
        for line in body.decode("utf-8-sig", errors="replace").splitlines():
            directive = line.partition("#")[0]
            name, separator, value = directive.partition(":")
            if not separator:
                continue
            name, value = name.strip().lower(), value.strip()
            if name == "user-agent":
                if saw_rule:
                    groups.append((agents, rules))
                    agents, rules, saw_rule = [], [], False
                agents.append(value.lower())
            elif name in {"allow", "disallow"} and agents:
                saw_rule = True
                if value.startswith("/"):
                    rules.append((value, name == "allow"))
        groups.append((agents, rules))
        matches = tuple(rule for agents, rules in groups if product in agents for rule in rules)
        if any(product in agents for agents, _ in groups):
            return cls(matches)
        return cls(tuple(rule for agents, rules in groups if "*" in agents for rule in rules))

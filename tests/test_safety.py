"""Static checks. The game code must stay local: no network, no shell, no eval."""

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GAME_DIRS = ("src", "examples")
SCAN_DIRS = GAME_DIRS + ("tests",)
BANNED_MODULES = {
    "socket",
    "requests",
    "urllib",
    "http",
    "subprocess",
    "pickle",
    "ctypes",
    "webbrowser",
    "ftplib",
    "smtplib",
    "telnetlib",
    "xmlrpc",
    "paramiko",
    "websocket",
}
BANNED_CALLS = {"eval", "exec"}


def python_files():
    files = []
    for folder in SCAN_DIRS:
        files.extend((ROOT / folder).rglob("*.py"))
    return files


class SafetyTests(unittest.TestCase):
    def test_sources_do_not_reach_the_network_or_shell(self):
        for path in python_files():
            text = path.read_text(encoding="utf-8")
            if path.relative_to(ROOT).parts[0] in GAME_DIRS:
                self.assertNotIn("http://", text, path.name)
                self.assertNotIn("https://", text, path.name)
                self.assertNotIn("mp.solutions", text, path.name)
            tree = ast.parse(text, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        self.assertNotIn(root, BANNED_MODULES, f"{path.name} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".")[0]
                    self.assertNotIn(root, BANNED_MODULES, f"{path.name} imports {node.module}")
                elif isinstance(node, ast.Call):
                    func = node.func
                    name = func.id if isinstance(func, ast.Name) else ""
                    self.assertNotIn(name, BANNED_CALLS, path.name)
                    if isinstance(func, ast.Attribute) and func.attr in {"system", "popen", "load"}:
                        owner = func.value.id if isinstance(func.value, ast.Name) else ""
                        if owner in {"os", "yaml", "pickle"} and func.attr != "safe_load":
                            self.fail(f"{path.name} calls {owner}.{func.attr}")

    def test_config_loader_uses_safe_load(self):
        text = (ROOT / "src" / "main.py").read_text(encoding="utf-8")
        self.assertIn("yaml.safe_load", text)
        self.assertNotIn("yaml.load(", text)


if __name__ == "__main__":
    unittest.main()

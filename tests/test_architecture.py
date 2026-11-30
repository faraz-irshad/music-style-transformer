import ast
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src" / "accompaniment"
FORBIDDEN_DOMAIN_IMPORTS = {
    "torch",
    "transformers",
    "peft",
    "pretty_midi",
    "mido",
    "fastapi",
    "yaml",
    "numpy",
    "scipy",
}


def _imported_modules(tree: ast.AST) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def test_domain_has_no_heavy_or_cross_layer_imports():
    for path in (SOURCE_ROOT / "domain").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imports = _imported_modules(tree)
        assert not any(
            name == forbidden or name.startswith(f"{forbidden}.")
            for name in imports
            for forbidden in FORBIDDEN_DOMAIN_IMPORTS
        ), f"{path.relative_to(SOURCE_ROOT)} imports a forbidden dependency"
        assert not any(
            name.startswith("accompaniment.")
            and not name.startswith("accompaniment.domain.")
            for name in imports
        ), f"{path.relative_to(SOURCE_ROOT)} imports another application layer"
        assert not any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "open"
            for node in ast.walk(tree)
        ), f"{path.relative_to(SOURCE_ROOT)} performs file I/O"


def test_application_dependencies_point_inward():
    forbidden_by_layer = {
        "application": ("infrastructure", "interface", "research"),
        "infrastructure": ("interface", "research"),
        "interface": ("infrastructure", "research"),
    }
    for layer, forbidden_parts in forbidden_by_layer.items():
        for path in (SOURCE_ROOT / layer).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            blocked_parts = forbidden_parts
            relative_path = path.relative_to(SOURCE_ROOT).as_posix()
            if (
                layer == "interface"
                and relative_path == "interface/api/dependencies.py"
            ):
                blocked_parts = ("research",)
            elif layer == "interface" and relative_path.startswith("interface/cli/"):
                # CLI entry points compose adapters and expose research commands.
                blocked_parts = ()
            for imported in _imported_modules(tree):
                if imported.startswith("accompaniment."):
                    assert not any(
                        f".{part}." in f".{imported}." or imported.endswith(f".{part}")
                        for part in blocked_parts
                    ), f"{path.relative_to(SOURCE_ROOT)} imports outward: {imported}"


def test_research_is_not_imported_by_application_layers():
    for layer in ("domain", "application", "infrastructure", "interface"):
        for path in (SOURCE_ROOT / layer).rglob("*.py"):
            if path.relative_to(SOURCE_ROOT).as_posix().startswith("interface/cli/"):
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            assert not any(
                imported.startswith("accompaniment.research")
                for imported in _imported_modules(tree)
            ), f"{path.relative_to(SOURCE_ROOT)} imports research code"

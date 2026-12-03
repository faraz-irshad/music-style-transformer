import ast
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src" / "accompaniment"
MODEL = {"midi", "layer_a", "neural"}
PIPELINE = {"data", "train", "generate", "evaluate"}
MODULES = MODEL | PIPELINE | {"config", "api"}


def _local_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    dependencies: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                root = (node.module or "").split(".", 1)[0]
                if root in MODULES:
                    dependencies.add(root)
                elif not root:
                    dependencies.update(
                        alias.name for alias in node.names if alias.name in MODULES
                    )
            elif node.module == "accompaniment":
                dependencies.update(
                    alias.name for alias in node.names if alias.name in MODULES
                )
            elif node.module and node.module.startswith("accompaniment."):
                imported_module = node.module.split(".", 1)[1].split(".", 1)[0]
                if imported_module in MODULES:
                    dependencies.add(imported_module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == "accompaniment" and len(parts) > 1:
                    if parts[1] in MODULES:
                        dependencies.add(parts[1])
    return dependencies


def test_modules_are_flat_and_obey_dependency_rules():
    paths = {path.stem: path for path in SOURCE_ROOT.glob("*.py") if path.stem != "__init__"}
    assert set(paths) == MODULES
    assert not any(
        path.parent != SOURCE_ROOT
        for path in SOURCE_ROOT.rglob("*.py")
    )

    graph = {name: _local_imports(path) for name, path in paths.items()}
    for name in MODEL:
        assert graph[name] <= MODEL | {"config"}
    assert graph["api"] <= MODEL | {"config"}
    for name in PIPELINE:
        assert "api" not in graph[name]
        assert graph[name] <= MODEL | PIPELINE | {"config"}

    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(name: str) -> None:
        assert name not in visiting, f"import cycle includes {name}"
        if name in visited:
            return
        visiting.add(name)
        for dependency in graph[name]:
            visit(dependency)
        visiting.remove(name)
        visited.add(name)

    for module_name in MODULES:
        visit(module_name)

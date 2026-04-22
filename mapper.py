import ast
import os
import sys
import csv
from collections import defaultdict
from typing import Dict, Set, Optional


class SmartDependencyAnalyzer(ast.NodeVisitor):
    def __init__(self, file_path: str, project_root: str):
        self.file_path = file_path
        self.project_root = project_root
        self.weights = defaultdict(int)
        self.symbol_table: Dict[str, tuple] = {}
        self.module_aliases: Dict[str, str] = {}
        self.std_lib = sys.stdlib_module_names if hasattr(sys, 'stdlib_module_names') else set()
        
        filename = os.path.basename(file_path)
        self.namespace = self._extract_namespace(filename)
    
    def _extract_namespace(self, filename: str) -> Optional[str]:
        if not filename.endswith('.py'): return None
        name_without_ext = filename[:-3]
        if '_' in name_without_ext:
            return name_without_ext.split('_')[0]
        return None
    
    def visit_Import(self, node: ast.Import):
        for alias in node.names:
            module_name = alias.name
            local_name = alias.asname if alias.asname else alias.name
            self._add_dependency(module_name, weight=1)
            self.module_aliases[local_name] = module_name
            self.symbol_table[local_name] = (module_name, None)
        self.generic_visit(node)
    
    def visit_ImportFrom(self, node: ast.ImportFrom):
        module_name = self._resolve_import_module(node)
        
        if not module_name:
            self.generic_visit(node)
            return
        

        primary_match = self._add_dependency(module_name, weight=1)
        
        for alias in node.names:
            if alias.name == '*': continue
            
            original_name = alias.name
            local_name = alias.asname if alias.asname else alias.name
            

            source_module = module_name
            if not primary_match:
                potential_submodule = f"{module_name}.{original_name}"
                if self._add_dependency(potential_submodule, weight=1):
                    source_module = potential_submodule

        # Phase 3: Symbol Table Population (Implementation §Stage 1)
            self.symbol_table[local_name] = (source_module, original_name)
        
        self.generic_visit(node)
    
    def visit_Call(self, node: ast.Call):
        if isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name):
                obj_name = node.func.value.id
                if obj_name in self.module_aliases:
                    self._add_dependency(self.module_aliases[obj_name], weight=2)
                elif obj_name in self.symbol_table:
                    source_module, _ = self.symbol_table[obj_name]
                    self._add_dependency(source_module, weight=2)
        elif isinstance(node.func, ast.Name):
            func_name = node.func.id
            if func_name in self.symbol_table:
                source_module, _ = self.symbol_table[func_name]
                self._add_dependency(source_module, weight=2)
        self.generic_visit(node)
    
    def _resolve_import_module(self, node: ast.ImportFrom) -> Optional[str]:
        if node.level == 0: return node.module
        if node.level > 0 and self.namespace:
            if node.module: return f"{self.namespace}.{node.module}"
            else: return self.namespace
        return None
    
    def _add_dependency(self, module_name: str, weight: int) -> bool:
        """
        Returns True if the file was found and dependency added.
        """
        if not module_name: return False
        
        base = module_name.split('.')[0]
        if base in self.std_lib: return False
        
        flat_name = module_name.replace('.', '_') + ".py"
        potential_path = os.path.join(self.project_root, flat_name)
        
        if os.path.exists(potential_path):
            self.weights[flat_name] = max(self.weights[flat_name], weight)
            return True
        return False

    def get_dependencies(self) -> Dict[str, int]:
        return dict(self.weights)

import os

def _is_test_file(filename: str) -> bool:
    base = os.path.basename(filename)
    # Catch test_, tests_, and exact matches
    if base.startswith("test_") or base.startswith("tests_") or base in ("test.py", "tests.py"):
        return True
    if base.endswith("_test.py") or base.endswith("_tests.py"):
        return True
    
    parts = filename.replace("\\", "/").split("/")
    if "tests" in parts or "test" in parts:
        return True
        
    return False
def scan_directory(directory: str = ".") -> list:
    files = []
    for f in os.listdir(directory):
        if f.endswith(".py") and "_" in f and f != "mapper.py":
            if _is_test_file(f):
                continue # Silence test files
            files.append(f)
    return files

def analyze_codebase(directory: str = ".") -> list:
    print("=" * 60)
    print("MAPPER V2.1 - Dependency Analysis")
    print("=" * 60)
    
    files = scan_directory(directory)
    print(f"\n[1] Discovered {len(files)} Python files")
    
    all_edges = []
    
    for file in files:
        try:
            analyzer = SmartDependencyAnalyzer(file, directory)
            file_path = os.path.join(directory, file)
            with open(file_path, 'r', encoding='utf-8') as f:
                source_code = f.read()
            tree = ast.parse(source_code, filename=file)
            analyzer.visit(tree)
            
            dependencies = analyzer.get_dependencies()
            for target, weight in dependencies.items():
                all_edges.append({'Source': file, 'Target': target, 'Weight': weight})
        except Exception as e:
            print(f"Error parsing {file}: {e}")
            
    print(f"\n[2] Analysis Complete. Generated {len(all_edges)} edges.")
    return all_edges

def write_edges_csv(edges: list, output_file: str = "edges.csv"):
    if not edges: return
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['Source', 'Target', 'Weight'])
        writer.writeheader()
        writer.writerows(edges)
    print(f"[3] Written to '{output_file}'")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Map a flattened directory to a dependency graph edge list.")
    parser.add_argument("directory", nargs="?", default=".", help="The flattened directory to map")
    parser.add_argument("--output", default="edges.csv", help="The output CSV file")
    args = parser.parse_args()

    edges = analyze_codebase(args.directory)
    write_edges_csv(edges, args.output)
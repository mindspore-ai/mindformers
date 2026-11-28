# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Dependency checks for RFC step 3.8, runnable without an Ascend runtime."""
import ast
import importlib.util
from pathlib import Path
import subprocess
import unittest

try:
    import pytest
except ImportError:
    pytest = None

if pytest is not None:
    pytestmark = [pytest.mark.level0, pytest.mark.platform_x86_cpu, pytest.mark.env_onecard]


ROOT = Path(__file__).resolve().parents[4]
UTILS = ROOT / 'mindformers' / 'utils'
RETAINED = {'__init__', 'file_utils', 'parallel_utils', 'import_utils', 'image_utils', 'image_transforms'}


def module_symbols(path):
    """Read a module's bindings without executing its device-dependent imports."""
    tree = ast.parse(path.read_text(encoding='utf-8'))
    symbols = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            symbols.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            symbols.update(alias.asname or alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.Assign):
            symbols.update(target.id for target in node.targets if isinstance(target, ast.Name))
    return tree, symbols


class TestUtilsSunset(unittest.TestCase):
    """Prevent deletion of utilities from leaving dangling imports and exports."""

    def test_retained_modules_and_exports(self):
        """The package contains the RFC whitelist and only exports existing bindings."""
        self.assertEqual({path.stem for path in UTILS.glob('*.py')}, RETAINED)
        self.assertFalse((UTILS / 'safetensors' / '__init__.py').exists())
        tree, symbols = module_symbols(UTILS / '__init__.py')
        exports = next(ast.literal_eval(node.value) for node in tree.body
                       if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id == '__all__'
                               for target in node.targets))
        self.assertEqual(len(exports), len(set(exports)))
        self.assertLessEqual(set(exports), symbols)

    def test_repository_utils_imports(self):
        """Check every tracked Python caller, including tests, research and toolkit."""
        paths = subprocess.check_output(['git', 'ls-files', '-z', '--', '*.py'], cwd=ROOT).decode().split('\0')
        errors = []
        for name in filter(None, paths):
            path = ROOT / name
            if not path.exists():
                continue
            try:
                tree = ast.parse(path.read_text(encoding='utf-8-sig'))
            except SyntaxError:
                # Some repository files use syntax newer than this test interpreter.
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                    names = []
                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ''
                    if node.level:
                        package = name.split('/')[:-1]
                        module = '.'.join(package[:len(package) - node.level + 1] + module.split('.')).rstrip('.')
                    modules = [module]
                    names = [alias.name for alias in node.names if alias.name != '*']
                else:
                    continue
                for module in modules:
                    if module != 'mindformers.utils' and not module.startswith('mindformers.utils.'):
                        continue
                    suffix = module[len('mindformers.utils'):].lstrip('.')
                    target = UTILS / (suffix.replace('.', '/') + '.py') if suffix else UTILS / '__init__.py'
                    if not target.is_file():
                        errors.append(f'{name}:{node.lineno}: missing {module}')
                        continue
                    _, symbols = module_symbols(target)
                    for symbol in names:
                        if symbol not in symbols and not (UTILS / (symbol + '.py')).is_file():
                            errors.append(f'{name}:{node.lineno}: missing {module}.{symbol}')
        self.assertEqual(errors, [], '\n'.join(errors))

    def test_image_helpers(self):
        """Retained image geometry helpers still operate on channel-first/last arrays."""
        if importlib.util.find_spec('numpy') is None:
            self.skipTest('numpy is required for image helper execution')
        import numpy as np
        spec = importlib.util.spec_from_file_location('sunset_image_utils', UTILS / 'image_utils.py')
        image_utils = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(image_utils)
        for shape, channel_dim in (((3, 8, 12), image_utils.ChannelDimension.FIRST),
                                   ((8, 12, 3), image_utils.ChannelDimension.LAST)):
            image = np.zeros(shape)
            self.assertEqual(image_utils.infer_channel_dimension_format(image), channel_dim)
            self.assertEqual(image_utils.get_image_size(image), (8, 12))
            self.assertEqual(len(image_utils.divide_to_patches(image, 4, channel_dim)), 6)


if __name__ == '__main__':
    unittest.main()

"""模型/语料路径相对项目根解析，不依赖启动目录。"""

import os
import tempfile
import unittest

from sinai_nn.paths import PROJECT_ROOT, project_path, resolve_existing


class TestProjectPaths(unittest.TestCase):
    def test_project_path_points_to_repo(self):
        self.assertTrue(os.path.exists(project_path("checkpoints", "chat.npz")))
        self.assertEqual(project_path("data"), os.path.join(PROJECT_ROOT, "data"))

    def test_resolve_existing_falls_back_to_project_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = os.getcwd()
            try:
                os.chdir(tmp)
                resolved = resolve_existing("checkpoints/chat.npz")
                self.assertEqual(os.path.normcase(resolved),
                                 os.path.normcase(project_path("checkpoints", "chat.npz")))
                self.assertTrue(os.path.exists(resolved))
            finally:
                os.chdir(old)

    def test_absolute_path_unchanged(self):
        target = project_path("checkpoints", "chat.npz")
        self.assertEqual(resolve_existing(target), target)


if __name__ == "__main__":
    unittest.main()

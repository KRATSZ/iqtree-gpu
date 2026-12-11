"""Publication rollback and spectral assembly manifest regressions."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

import apply_iqtree
import prepare_spectral


class AssemblyTest(unittest.TestCase):
    def tree_snapshot(self, root):
        return {str(path.relative_to(root)): path.read_bytes() if path.is_file() else None
                for path in root.rglob("*")}

    def upstream(self, root):
        (root / "tree").mkdir()
        (root / "CMakeLists.txt").write_text(
            'project(iqtree)\nset(iqtree_VERSION_MAJOR "3")\nset(iqtree_VERSION_MINOR ".1")\n'
            'set(iqtree_VERSION_PATCH ".4")\n')
        (root / "tree/CMakeLists.txt").write_text("target_link_libraries(tree pll model alignment)\n")
        (root / "tree/phylotree.cpp").write_text(
            '#include "phylotree.h"\nvoid PhyloTree::setAlignment(Alignment *alignment) {\n    aln = alignment;\n}\n'
            "void PhyloTree::clearAllPartialLH(bool make_null) {\n}\n")
        (root / "tree/phylotreesse.cpp").write_text(
            '#include "phylotree.h"\n'
            "void PhyloTree::computeLikelihoodDerv(PhyloNeighbor *dad_branch, PhyloNode *dad, double *df, double *ddf) {\n"
            "}\ndouble PhyloTree::computeLikelihoodFromBuffer() {\n\tASSERT(current_it && current_it_back);\n}\n")
        for name in ("phylotree.h", "phylokernelnew.h"):
            (root / "tree" / name).touch()

    def run_assembly(self, root, entry=prepare_spectral):
        args = [entry.__name__, str(root)]
        if entry is prepare_spectral:
            args.append("linked")
        with patch("sys.argv", args):
            entry.main()

    def test_publish_failure_rolls_back_both_installers(self):
        for entry in (apply_iqtree, prepare_spectral):
            for fail_at in (2, 8):
                with self.subTest(entry=entry.__name__, fail_at=fail_at), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    self.upstream(root)
                    before = self.tree_snapshot(root)
                    replace = apply_iqtree.os.replace
                    calls = 0

                    def injected(source, target):
                        nonlocal calls
                        calls += 1
                        if calls == fail_at:
                            if fail_at == 8:
                                replace(source, target)
                            raise OSError("injected publication failure")
                        return replace(source, target)

                    with patch.object(prepare_spectral, "apply_patches"), patch.object(
                            apply_iqtree.os, "replace", side_effect=injected):
                        with self.assertRaisesRegex(OSError, "injected publication failure"):
                            self.run_assembly(root, entry)
                    self.assertEqual(self.tree_snapshot(root), before)

    def test_patch_failure_keeps_source_tree_intact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.upstream(root)
            before = self.tree_snapshot(root)

            def break_patches(stage, *args):
                (stage / "tree/phylotree.cpp").write_text("partial patch")
                (stage / "tree/new-file").touch()
                raise SystemExit("injected patch failure")

            with patch.object(prepare_spectral, "apply_patches", side_effect=break_patches):
                with self.assertRaisesRegex(SystemExit, "injected patch failure"):
                    self.run_assembly(root)
            self.assertEqual(self.tree_snapshot(root), before)

    def test_reinstall_repairs_old_theta_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.upstream(root)
            self.run_assembly(root, apply_iqtree)
            path = root / "tree/phylotreesse.cpp"
            installed = path.read_bytes()
            path.write_bytes(installed.replace(b"if (!theta_computed)",
                                               b"if (iqtreeCudaSelected() && !theta_computed)"))
            self.run_assembly(root, apply_iqtree)
            self.assertEqual(path.read_bytes(), installed)

    def test_manifest_idempotence_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.upstream(root)
            with patch.object(prepare_spectral, "apply_patches") as patches:
                self.run_assembly(root)
                before = self.tree_snapshot(root)
                self.run_assembly(root)
                self.assertEqual(self.tree_snapshot(root), before)
                self.assertEqual(patches.call_count, 2)
            manifest = root / prepare_spectral.MANIFEST
            listing = json.loads(manifest.read_text())
            self.assertIn("tree/gpu/likelihood_scaling.h", listing["files"])
            target = root / "tree/gpu/gpu_bridge.cpp"
            for label, mutate in (
                ("Modified assembly file", lambda: target.write_bytes(b"tampered")),
                ("Missing assembly file", target.unlink),
                ("Invalid assembly manifest", lambda: manifest.write_text('{"files":{}}')),
            ):
                with self.subTest(label=label):
                    mutate()
                    err = StringIO()
                    with redirect_stderr(err), redirect_stdout(StringIO()), self.assertRaises(SystemExit):
                        self.run_assembly(root)
                    self.assertIn(label, err.getvalue())
                    target.write_bytes(before["tree/gpu/gpu_bridge.cpp"])

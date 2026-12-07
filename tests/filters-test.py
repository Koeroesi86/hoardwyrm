"""Checks for the non-code filter rules and the documentation importer on made-up files: python tests/filters-test.py

The dedup-stage check needs numpy and pyarrow and is skipped without them.
"""

import importlib.util
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

from filters import ALLOWED_LICENSES, DOC_LICENSES, contentDropReason, nonCodeReason  # noqa: E402


def loadScript(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", ""), SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


docs = loadScript("data-docs")
LFS = "version https://git-lfs.github.com/spec/v1\noid sha256:" + "a" * 64 + "\nsize 12345\n"
QT = '<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE TS>\n<TS version="2.1" language="de_DE">\n</TS>\n'
CODE = 'export const markup = `<?xml version="1.0"?>`;\nexport const answer: number = 42;\n'


class NonCodeRules(unittest.TestCase):
    def testLfsPointerIsDroppedInAnyLanguage(self) -> None:
        for path in ("videos/1.ts", "model.py", "data.rs", "blob.go"):
            self.assertEqual(contentDropReason(LFS, len(LFS), path), "git-lfs-pointer")

    def testXmlIsDroppedOnlyForTypeScriptSuffixes(self) -> None:
        self.assertEqual(contentDropReason(QT, len(QT), "i18n/app_de.ts"), "xml-in-ts")
        self.assertEqual(nonCodeReason("﻿<TS version='2.1'>", "app.ts"), "xml-in-ts")
        self.assertIsNone(contentDropReason(QT, len(QT), "fixtures.py"))

    def testTypeScriptMentioningXmlIsKept(self) -> None:
        self.assertIsNone(contentDropReason(CODE, len(CODE), "xml.ts"))
        self.assertIsNone(nonCodeReason("<TSettings>value;", "cast.ts"))

    def testDocumentLicensesDoNotWidenTheStackAllowlist(self) -> None:
        self.assertFalse({"CC-BY-2.5-CA", "CC-BY-3.0", "CC-BY-4.0", "PSF-2.0"} & ALLOWED_LICENSES)
        self.assertTrue(all(set(source.licenses) <= DOC_LICENSES for source in docs.SOURCES))


class DocumentImport(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        base = Path(self.folder.name)
        self.root = base / "clone"
        (self.root / "src").mkdir(parents=True)
        (self.root / "code.rs").write_text("// ANCHOR: here\nfn one() {}\n// ANCHOR_END: here\nfn two() {}\nfn three() {}\n")
        (base / "secret.txt").write_text("outside the clone")

    def resolve(self, text: str) -> tuple[str, Counter]:
        stats: Counter = Counter()
        return docs.resolveIncludes(text, self.root / "src" / "page.md", self.root, stats), stats

    def testIncludeSelectors(self) -> None:
        self.assertEqual(self.resolve("{{#include ../code.rs:here}}")[0], "fn one() {}")
        self.assertEqual(self.resolve("{{#rustdoc_include ../code.rs:4:5}}")[0], "fn two() {}\nfn three() {}")
        self.assertEqual(self.resolve("{{#include ../code.rs:4}}")[0], "fn two() {}")
        self.assertNotIn("ANCHOR", self.resolve("{{#playground ../code.rs editable}}")[0])

    def testIncludeCannotLeaveTheClone(self) -> None:
        text, stats = self.resolve("{{#include ../../secret.txt}}")
        self.assertNotIn("outside", text)
        self.assertEqual(stats["unresolvedIncludes"], 1)

    def testGeneralPagesAreSpreadOverTheLanguages(self) -> None:
        general = next(source for source in docs.SOURCES if source.language == docs.GENERAL)
        chosen = [docs.languageOf(general, f"page-{number}.md") for number in range(100)]
        self.assertEqual(set(chosen), set(docs.LANGUAGES))
        self.assertEqual(chosen, [docs.languageOf(general, f"page-{number}.md") for number in range(100)])
        self.assertNotIn(docs.GENERAL, docs.LANGUAGES)

    def testPepWording(self) -> None:
        self.assertTrue(docs.publicDomainPep("This document is placed in the public\ndomain."))
        self.assertFalse(docs.publicDomainPep("public domain or under the Open Publication License"))
        self.assertFalse(docs.publicDomainPep("All rights reserved."))


class DedupBlocking(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("pyarrow") and importlib.util.find_spec("numpy"), "needs numpy and pyarrow")
    def testBlockCodes(self) -> None:
        import pyarrow as pa

        dedup = loadScript("data-dedup")
        table = pa.table({"repo": ["a/b", "openai/human-eval", "c/d", "e/f"], "path": ["x.ts", "y.ts", "v.ts", "z.py"], "content": [CODE, LFS, QT, LFS]})
        found = [dedup.BLOCK_REASONS[code] for code in dedup.blockCodes(table)]
        self.assertEqual(found, ["", "benchmark-repo", "xml-in-ts", "git-lfs-pointer"])


if __name__ == "__main__":
    unittest.main()

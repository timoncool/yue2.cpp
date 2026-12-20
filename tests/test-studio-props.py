"""Source contract for GET /props; no server or checkpoint required."""

import itertools
import re
import unittest
from pathlib import Path


source = (Path(__file__).resolve().parents[1] / "tools" / "yue-server.cpp").read_text(encoding="utf-8")
start = source.index("static void handle_props(")
handler = re.sub(r"//[^\n]*|/\*.*?\*/", "", source[start:source.index("\n}", start)], flags=re.S)
root_keys = re.findall(r'yyjson_mut_obj_add_\w+\(\s*doc,\s*root,\s*"([^"]+)"', handler)
flags = re.findall(r'yyjson_mut_obj_add_bool\(\s*doc,\s*root,\s*"([^"]+)",\s*(.*?)\);', handler, re.S)


class StudioProps(unittest.TestCase):
    def test_capabilities(self):
        for tokenizer, transcriber, text in itertools.product((False, True), repeat=3):
            with self.subTest(tokenizer=tokenizer, transcriber=transcriber, text=text):
                self.assertCountEqual(root_keys, [
                    "version", "model", "vae", "vae_decoder", "companion", "sample_rate",
                    "frame_rate", "context", "tokenize_text", "tokenize", "transcriber",
                    "tokenizer", "adapters", "defaults",
                ])
                conditions = {
                    "g_tokenizer != nullptr": text,
                    "!g_tokenizer_path.empty()": tokenizer,
                    "!g_transcriber_path.empty()": transcriber,
                }
                actual = {key: conditions[expr.strip()] for key, expr in flags}
                self.assertEqual(actual, {
                    "tokenize_text": text,
                    "tokenize": tokenizer,
                    "tokenizer": tokenizer,
                    "transcriber": transcriber,
                })

    def test_live_adapters(self):
        self.assertNotIn("g_pipeline.adapters", handler)
        self.assertEqual(handler.count("adapter_scan("), 1)
        loop = re.search(
            r"for\s*\(const auto & e : adapter_scan\(g_adapters_dir\)\)\s*\{(.*?)\n    \}",
            handler, re.S,
        )
        self.assertIsNotNone(loop)
        self.assertIn("yyjson_mut_val * adapters = yyjson_mut_arr(doc);", handler[:loop.start()])
        self.assertIn('yyjson_mut_obj_add_val(doc, root, "adapters", adapters);', handler[loop.end():])
        body = loop.group(1)
        self.assertIn("item = yyjson_mut_arr_add_obj(doc, adapters);", body)
        self.assertCountEqual(
            re.findall(r'yyjson_mut_obj_add_\w+\(doc, item, "([^"]+)"', body),
            ["name", "ok", "ar", "nar", "trigger", "error"],
        )
        for key, expr in (("ok", "e.info.ok"), ("ar", "e.info.ar_keys > 0"), ("nar", "e.info.nar_keys > 0")):
            self.assertIn(f'yyjson_mut_obj_add_bool(doc, item, "{key}", {expr});', body)
        for key in ("trigger", "error"):
            self.assertIn(f"if (!e.info.{key}.empty())", body)
            self.assertIn(f'yyjson_mut_obj_add_strncpy(doc, item, "{key}", e.info.{key}.c_str()', body)


if __name__ == "__main__":
    unittest.main()

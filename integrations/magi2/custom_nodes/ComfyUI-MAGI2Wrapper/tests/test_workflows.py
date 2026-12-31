"""Verify workflow and API serialization without ComfyUI, torch or model files."""
from itertools import combinations
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import nodes


EXAMPLES = Path(__file__).resolve().parent / "fixtures"
STOCK_WIDGETS = {
    "LoadImage": ["image", "upload"],
    "CreateVideo": ["fps", "bit_depth", "color_space", "chroma_subsampling", "codec"],
    "SaveVideo": ["filename_prefix", "format", "format.codec", "codec"],
}


def widget_order(node):
    kind = node["type"]
    if kind in STOCK_WIDGETS:
        return STOCK_WIDGETS[kind]
    # Use the actual node declarations, without scanning a ComfyUI installation.
    with patch.object(nodes, "_choices", return_value=(["auto"],)):
        fields = nodes.NODE_CLASS_MAPPINGS[kind].INPUT_TYPES()
    ports = {p["name"] for p in node["inputs"]}
    order = [k for k in (*fields["required"], *fields.get("optional", {})) if k not in ports]
    # Workflows exported before the opt-in cache setting have no trailing boolean.
    if kind == "MAGI2ModelLoader" and "keep_cache" not in node["widgets_values_named"]:
        order.remove("keep_cache")
    if kind == "MAGI2Sampler" and "sampler_name" not in node["widgets_values_named"]:
        order.remove("sampler_name")
    if "seed" in order:
        order.insert(order.index("seed") + 1, "control_after_generate")
    return order


class WorkflowTests(unittest.TestCase):
    def test_sampler_defaults(self):
        opts = nodes.MAGI2Sampler.INPUT_TYPES()["optional"]
        choices, settings = opts["sampler_name"]
        self.assertEqual(choices, ["euler", "unipc2_bh2_logsnr", "unipc2_bh2_shifted"])
        self.assertEqual(settings["default"], "euler")
        self.assertEqual(opts["first_frame"], ("MAGI2_FRAME",))

    def test_comfyui_template_discovery(self):
        # ComfyUI lists every top-level JSON here as a canvas template.
        # API prompts and gallery metadata must be in subdirectories.
        for path in EXAMPLES.glob("*.json"):
            with self.subTest(template=path.name):
                graph = json.loads(path.read_text(encoding="utf-8"))
                self.assertTrue(graph.get("nodes"))
                self.assertTrue(graph.get("links"))

    def test_examples(self):
        for mode in ("t2v", "i2v"):
            with self.subTest(mode=mode):
                graph = json.loads((EXAMPLES / f"{mode}.json").read_text(encoding="utf-8"))
                api = json.loads((EXAMPLES / "api" / f"{mode}_api.json").read_text(encoding="utf-8"))
                by_id = {n["id"]: n for n in graph["nodes"]}
                self.assertEqual(len(by_id), len(graph["nodes"]))
                self.assertEqual(set(api), {str(i) for i, n in by_id.items() if n["type"] != "MarkdownNote"})
                self.check_links(graph, by_id, api)
                self.check_layout(by_id)
                sampler = api["4"]["inputs"]
                self.assertEqual((sampler["width"], sampler["height"]), (640, 352))
                self.assertEqual(by_id[1]["widgets_values"], [0, 0, True, True, -1, -1])
                self.assertEqual(api["3"]["inputs"]["text_encoder"], "auto")
                self.assertEqual(by_id[6]["widgets_values_named"]["fps"], sampler["fps"])
                if mode == "i2v":
                    frame = api["9"]["inputs"]
                    self.assertEqual((frame["width"], frame["height"]), (sampler["width"], sampler["height"]))
                    self.assertEqual(sampler["seed"], 2026)
                    self.assertTrue((EXAMPLES / "media" / api["8"]["inputs"]["image"]).is_file())

    def test_published_renders(self):
        for video in EXAMPLES.rglob("*.mp4"):
            with self.subTest(video=video.relative_to(EXAMPLES)):
                workflow = video.with_name(video.stem + "-workflow.json")
                payload = video.with_name(video.stem + "-api.json")
                graph = json.loads(workflow.read_text(encoding="utf-8"))
                api = json.loads(payload.read_text(encoding="utf-8"))
                by_id = {node["id"]: node for node in graph["nodes"]}
                self.assertEqual(len(by_id), len(graph["nodes"]))
                self.assertEqual(set(api), {str(i) for i, n in by_id.items() if n["type"] != "MarkdownNote"})
                self.check_links(graph, by_id, api)
                self.check_layout(by_id)
                sampler = api["4"]["inputs"]
                self.assertEqual(sampler["steps"], 16)
                self.assertEqual(sampler["fps"], by_id[6]["widgets_values_named"]["fps"])
                if "9" in api:
                    frame = api["9"]["inputs"]
                    self.assertEqual((frame["width"], frame["height"]), (sampler["width"], sampler["height"]))
                    self.assertTrue((EXAMPLES / "media" / api["8"]["inputs"]["image"]).is_file())

    def check_links(self, graph, by_id, api):
        links = {link[0]: link[1:] for link in graph["links"]}
        self.assertEqual(len(links), len(graph["links"]))
        used = []
        for key, op in api.items():
            n = by_id[int(key)]
            self.assertEqual(n["type"], op["class_type"])
            named = n["widgets_values_named"]
            self.assertEqual(n["widgets_values"], [named[k] for k in widget_order(n)], key)
            # Upload button and seed controls are frontend-only. Wires override widget values.
            expected = {k: v for k, v in named.items() if k not in ("upload", "control_after_generate")}
            for slot, port in enumerate(n["inputs"]):
                link = port["link"]
                if link is None:
                    continue
                used.append(link)
                source, output, target, dest, kind = links[link]
                self.assertEqual((target, dest, kind), (n["id"], slot, port["type"]))
                out = by_id[source]["outputs"][output]
                self.assertIn(link, out["links"])
                self.assertEqual(out["type"], kind)
                expected[port["name"]] = [str(source), output]
            self.assertEqual(op["inputs"], expected, key)
        self.assertCountEqual(used, links.keys())

    def check_layout(self, by_id):
        # Allow room above each node for its title bar.
        for a, b in combinations(by_id.values(), 2):
            self.assertTrue(any(
                first["pos"][axis] + first["size"][axis] + gap <= second["pos"][axis]
                for first, second in ((a, b), (b, a)) for axis, gap in ((0, 0), (1, 32))
            ), f"Overlapping nodes {a['id']} and {b['id']}")

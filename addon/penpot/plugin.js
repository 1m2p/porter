// Push to Blender — Penpot side (sandbox code).
// Mirrors the Figma plugin: exports the selection as SVG, one layer per
// selected shape, and hands the payload to the UI iframe, which POSTs it to
// the Blender listener. The plugin itself is SERVED by that listener
// (http://localhost:8787/penpot/manifest.json), so there is nothing to host
// and the UI talks to its own origin — no CORS, no port mismatch possible.
//
// Differences vs the Figma sender (v1, by design):
// - No boolean flattening: Penpot resolves boolean geometry natively, so the
//   exported SVG should already be a clean path. Verify with real pushes.
// - No text outlining at export: Penpot's export API has no svgOutlineText
//   equivalent. "Convert text to shapes" falls back to converting in Blender.
// - No style-name map yet (colors still get semantic names in Blender).

penpot.ui.open("Push to Blender", "ui.html", { width: 300, height: 620 });

function bytesToString(bytes) {
  if (typeof TextDecoder !== "undefined") {
    return new TextDecoder("utf-8").decode(bytes);
  }
  // Chunked fallback if the sandbox lacks TextDecoder
  let out = "";
  const CHUNK = 8192;
  for (let i = 0; i < bytes.length; i += CHUNK) {
    out += String.fromCharCode.apply(null, bytes.subarray(i, i + CHUNK));
  }
  try {
    return decodeURIComponent(escape(out)); // latin1 -> utf8
  } catch (err) {
    return out;
  }
}

function shapeBounds(shape) {
  try {
    const b = shape.bounds;
    if (b && typeof b.x === "number") return b;
  } catch (err) { /* fall through */ }
  return { x: shape.x, y: shape.y, width: shape.width, height: shape.height };
}

function pushName(shapes) {
  if (shapes.length === 1) return shapes[0].name;
  return shapes[0].name + " +" + (shapes.length - 1);
}

penpot.ui.onMessage(async (msg) => {
  if (!msg) return;

  if (msg.type === "resize") {
    penpot.ui.resize(Math.max(260, Math.round(msg.w)), Math.max(480, Math.round(msg.h)));
    return;
  }

  if (msg.type !== "push") return;

  const nodes = penpot.selection;
  if (!nodes || !nodes.length) {
    penpot.ui.sendMessage({ type: "error", code: "no-selection" });
    return;
  }

  penpot.ui.sendMessage({
    type: "working",
    message: "Exporting " + nodes.length + " layer(s)…",
  });

  const layers = [];
  const skipped = [];
  for (const node of nodes) {
    try {
      const bytes = await node.export({ type: "svg" });
      const b = shapeBounds(node);
      layers.push({
        name: node.name,
        // Per-shape identity: each top-level shape is its own port in
        // Blender, so Overwrite replaces exactly what you re-port
        id: "penpot:" + node.id,
        x: b.x,
        y: b.y,
        width: b.width,
        height: b.height,
        svg: bytesToString(bytes),
      });
    } catch (err) {
      skipped.push(node.name);
    }
  }

  if (!layers.length) {
    penpot.ui.sendMessage({ type: "error", message: "Nothing exportable in the selection." });
    return;
  }

  const key = "penpot:" + nodes.map((n) => n.id).sort().join(",");
  penpot.ui.sendMessage({
    type: "payload",
    payload: {
      source: "penpot",
      name: pushName(nodes),
      key: key,
      layers: layers,
    },
    skipped: skipped,
    mode: msg.mode === "update" ? "update" : "transfer",
  });
});

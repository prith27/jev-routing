// Builds slides/deck.pptx (16:9) for the 8-minute class talk.
// Every number on a slide comes from slides/figures/numbers.json, written by make_figures.py from results/tables/.
//   python slides/build/make_figures.py && node slides/build/build_deck.js
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const QRCode = require("qrcode");

// ---- change these if needed
const DEMO_URL = "https://jev-routing-demo-dun.vercel.app";
const REPO_URL = "https://github.com/prith27/jev-routing";
const COURSE = "CIS 7000 Multi-Modal AI";
const APPLY_THEME = process.env.PPTX_APPLY_THEME; // optional path to the pptx skill's apply_theme.js

const ROOT = path.resolve(__dirname, "..", "..");
const FIG = path.join(ROOT, "slides", "figures");
const N = JSON.parse(fs.readFileSync(path.join(FIG, "numbers.json"), "utf8"));
const PAL = JSON.parse(fs.readFileSync(path.join(ROOT, "demo", "src", "routerColors.json"), "utf8"));
const hex = (c) => c.replace("#", "").toUpperCase();
const RC = Object.fromEntries(Object.entries(PAL.routers).map(([k, v]) => [k, hex(v.color)]));
RC.flat = "7F7F7F";
const RIGHT = hex(PAL.outcomes.right.color);
const WRONG = hex(PAL.outcomes.wrong.color);
const INK = "1F2937", MUTED = "6B7280", SOFT = "F3F4F6", LINE = "D1D5DB";
const f3 = (x) => x.toFixed(3);
const usd = (x) => "$" + x.toFixed(4);

const THEME = {
  name: "Jev Routing",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: INK, lt1: "FFFFFF", dk2: "374151", lt2: SOFT,
    accent1: RC.jev, accent2: RC.openai_decisions, accent3: RC.luna_stated, accent4: RC.trained, accent5: RC.dataset_id, accent6: RC.flat,
    hlink: "0B57D0", folHlink: "6D28D9",
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "Jev as a Routing Signal";
pres.author = "Prithvi Seshadri and Keshav Balaji";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const W = 13.333;

const NUM = { x: 12.2, y: 6.95, w: 0.8, h: 0.35, fontSize: 14, color: MUTED, align: "right" };
pres.defineSlideMaster({
  title: "TITLE_ONLY",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 0.35, w: 12.0, h: 0.95, fontSize: 36, bold: true, color: INK, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: NUM,
});
pres.defineSlideMaster({ title: "BLANK_NUM", background: { color: "FFFFFF" }, slideNumber: NUM });

let n = 0;
function addSlide(master, section) {
  n += 1;
  return pres.addSlide({ masterName: master, sectionTitle: section });
}
const T = (slide, text) => slide.addText(text, { placeholder: "title" });
const txt = (slide, text, o) => slide.addText(text, Object.assign({ isTextBox: true, fontFace: "Calibri", color: INK, margin: 0, valign: "top" }, o));
const card = (slide, x, y, w, h, fill = SOFT, name = "card") =>
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.15, fill: { color: fill }, line: { color: fill }, objectName: name });
function chip(slide, x, y, w, label, color) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.5, rectRadius: 0.25, fill: { color: "FFFFFF" }, line: { color: color, width: 2 } });
  slide.addShape(pres.shapes.OVAL, { x: x + 0.16, y: y + 0.16, w: 0.18, h: 0.18, fill: { color }, line: { color } });
  txt(slide, label, { x: x + 0.42, y, w: w - 0.5, h: 0.5, fontSize: 17, valign: "middle", bold: true });
}
function arrow(slide, x1, y1, x2, y2, color = MUTED) {
  slide.addShape(pres.shapes.LINE, { x: x1, y: y1, w: x2 - x1, h: y2 - y1, line: { color, width: 2.5, endArrowType: "triangle" } });
}
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
// place a PNG inside a box, keeping its aspect ratio, centered horizontally in the box
function fitImg(slide, file, x, y, maxW, maxH, altText) {
  const { w, h } = pngSize(file);
  let iw = maxW, ih = (maxW * h) / w;
  if (ih > maxH) { ih = maxH; iw = (maxH * w) / h; }
  slide.addImage({ path: file, x: x + (maxW - iw) / 2, y, w: iw, h: ih, altText });
  return { w: iw, h: ih, x: x + (maxW - iw) / 2 };
}
async function qr(url) {
  return QRCode.toDataURL(url, { margin: 1, width: 600, color: { dark: "#" + INK, light: "#FFFFFF" } });
}

(async () => {
  const qrDemo = await qr(DEMO_URL);
  const qrRepo = await qr(REPO_URL);

  // ===================================================== 1. Title
  pres.addSection({ title: "Talk" });
  let s = addSlide("BLANK_NUM", "Talk");
  // ladder motif on the right: three rungs, cheapest at the bottom
  [["GPT-5-medium", 1.35], ["GPT-5-chat", 2.85], ["Deepseek-v3-0324", 4.35]].forEach(([m, y], i) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 9.3, y, w: 3.3, h: 1.05, rectRadius: 0.15, fill: { color: i === 1 ? "FFFFFF" : SOFT }, line: { color: i === 1 ? RIGHT : LINE, width: i === 1 ? 3 : 1.5 } });
    txt(s, m, { x: 9.5, y, w: 2.9, h: 1.05, fontSize: 18, bold: true, valign: "middle", align: "center" });
  });
  arrow(s, 10.95, 4.35, 10.95, 3.92);
  arrow(s, 10.95, 2.85, 10.95, 2.42);
  txt(s, "Jev as a Routing Signal", { x: 0.7, y: 1.3, w: 8.2, h: 0.9, fontSize: 44, bold: true });
  txt(s, "Calibration vs. Discrimination in Cascade Routing on Hard Queries", { x: 0.7, y: 2.2, w: 8.2, h: 1.0, fontSize: 24, color: "374151" });
  txt(s, "Can a model trained to be honest about its confidence fix AI routing?", { x: 0.7, y: 3.55, w: 8.2, h: 1.0, fontSize: 26, italic: true, bold: true, color: RC.jev });
  txt(s, "Prithvi Seshadri and Keshav Balaji", { x: 0.7, y: 5.0, w: 8.2, h: 0.45, fontSize: 22, bold: true });
  txt(s, `University of Pennsylvania  |  ${COURSE}`, { x: 0.7, y: 5.45, w: 8.2, h: 0.45, fontSize: 20, color: MUTED });
  s.addNotes(
    "Prithvi: Hi everyone. I'm Prithvi, this is Keshav. Our question today is simple: if you take a model that was trained to be honest about its own confidence, does it fix AI routing? Short answer, not really, and the reason is more interesting than the answer."
  );

  // ===================================================== 2. The problem
  s = addSlide("TITLE_ONLY", "Talk");
  T(s, "Cascades should save money. Often they don't");
  const L = N.ladder;
  const boxes = [{ x: 0.7, w: 3.45 }, { x: 4.95, w: 3.45 }, { x: 9.2, w: 3.45 }];
  L.forEach((r, i) => {
    const b = boxes[i];
    const h = 1.75;
    const y = 1.55;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: b.x, y, w: b.w, h, rectRadius: 0.15, fill: { color: SOFT }, line: { color: LINE, width: 1.5 } });
    txt(s, ["Cheap", "Mid", "Top"][i], { x: b.x + 0.25, y: y + 0.18, w: b.w - 0.5, h: 0.35, fontSize: 15, bold: true, color: MUTED });
    txt(s, r.model, { x: b.x + 0.25, y: y + 0.55, w: b.w - 0.5, h: 0.5, fontSize: 22, bold: true });
    txt(s, `${usd(r.cost)} per query`, { x: b.x + 0.25, y: y + 1.12, w: b.w - 0.5, h: 0.45, fontSize: 20, color: "374151" });
  });
  arrow(s, 4.2, 2.42, 4.9, 2.42);
  arrow(s, 8.45, 2.42, 9.15, 2.42);
  const ratio = L[2].cost / L[0].cost;
  txt(s, `If the router doubts the answer, move up a rung. The top model costs about ${Math.round(ratio)}x the cheap one.`, { x: 0.7, y: 3.55, w: 12, h: 0.5, fontSize: 21, bold: true });
  card(s, 0.7, 4.4, 11.95, 2.2);
  txt(s, "24.6%  /  23.2%", { x: 1.0, y: 4.65, w: 4.6, h: 1.0, fontSize: 48, bold: true, color: WRONG });
  txt(s, "accuracy of the two routers LLMRouterBench reports on hard queries", { x: 1.0, y: 5.65, w: 4.6, h: 0.8, fontSize: 17, color: "374151" });
  txt(s, "LLMRouterBench (Findings of ACL 2026): several routers don't reliably beat a simple baseline.", { x: 6.1, y: 4.75, w: 6.3, h: 1.6, fontSize: 22, valign: "middle" });
  s.addNotes(
    "Prithvi: Here's the setup. A cascade router tries the cheap model first, here Deepseek at under a tenth of a cent per query. " +
    "If a confidence score says the answer is probably wrong, it escalates to GPT-5-chat, and then to GPT-5-medium, which costs about 48 times more. " +
    "Done right, you only pay for the expensive model when you need it. " +
    "The problem is that it often doesn't work. A big benchmark, LLMRouterBench, found that several routers, including commercial ones, don't reliably beat just using one model. " +
    "And on hard queries, the two routers they report get only about 24 and 23 percent accuracy. Those hard queries are exactly where routing should help most."
  );

  // ===================================================== 3. Two kinds of good confidence
  s = addSlide("TITLE_ONLY", "Talk");
  T(s, "Two kinds of good confidence");
  const toys = [
    { name: "A  Flat", sc: [0.5, 0.5, 0.5, 0.5], cal: "Calibrated", auc: "0.5", note: "no threshold helps" },
    { name: "B  Overconfident", sc: [0.99, 0.98, 0.95, 0.94], cal: "Not calibrated", auc: "1.0", note: "works only at 0.965" },
    { name: "C  Good", sc: [0.95, 0.9, 0.2, 0.3], cal: "Calibrated", auc: "1.0", note: "works at 0.5" },
  ];
  const lx = 3.2, lw = 5.6;
  toys.forEach((t, i) => {
    const y = 1.85 + i * 1.27;
    txt(s, t.name, { x: 0.7, y: y - 0.05, w: 2.4, h: 0.6, fontSize: 21, bold: true, valign: "middle" });
    s.addShape(pres.shapes.LINE, { x: lx, y: y + 0.45, w: lw, h: 0, line: { color: "9CA3AF", width: 2 } });
    [0, 0.5, 1].forEach((v) => txt(s, String(v), { x: lx + v * lw - 0.3, y: y + 0.55, w: 0.6, h: 0.3, fontSize: 13, color: MUTED, align: "center" }));
    // spread points that sit (almost) on top of each other so all four stay visible, keeping them on the line
    const raw = t.sc.map((v) => lx + v * lw);
    const order = raw.map((x, k) => [x, k]).sort((a, b) => a[0] - b[0]);
    const pos = order.map((o) => o[0]);
    for (let a = 1; a < pos.length; a++) if (pos[a] - pos[a - 1] < 0.34) pos[a] = pos[a - 1] + 0.34;
    const groups = [];
    pos.forEach((x, a) => { if (a === 0 || pos[a] - pos[a - 1] > 0.341) groups.push([a]); else groups[groups.length - 1].push(a); });
    groups.forEach((gr) => {
      const want = gr.reduce((acc, a) => acc + order[a][0], 0) / gr.length;
      const have = gr.reduce((acc, a) => acc + pos[a], 0) / gr.length;
      let shift = want - have;
      const right = pos[gr[gr.length - 1]] + shift, left = pos[gr[0]] + shift;
      if (right > lx + lw) shift -= right - (lx + lw);
      if (left < lx) shift += lx - left;
      gr.forEach((a) => (pos[a] += shift));
    });
    const cxs = [];
    order.forEach((o, a) => (cxs[o[1]] = pos[a]));
    t.sc.forEach((v, k) => {
      const cx = cxs[k], cy = y + 0.22;
      if (k < 2) s.addShape(pres.shapes.OVAL, { x: cx - 0.13, y: cy - 0.13, w: 0.26, h: 0.26, fill: { color: RIGHT }, line: { color: "FFFFFF", width: 1 } });
      else txt(s, "✕", { x: cx - 0.2, y: cy - 0.2, w: 0.4, h: 0.4, fontSize: 20, bold: true, color: WRONG, align: "center", valign: "middle" });
    });
    txt(s, [{ text: `AUROC ${t.auc}`, options: { bold: true } }, { text: `   ${t.cal}`, options: { color: MUTED } }], { x: 9.2, y: y, w: 3.6, h: 0.4, fontSize: 19 });
    txt(s, t.note, { x: 9.2, y: y + 0.42, w: 3.6, h: 0.4, fontSize: 17, color: "374151" });
  });
  txt(s, [{ text: "●", options: { color: RIGHT } }, { text: " right answer     " }, { text: "✕", options: { color: WRONG, bold: true } }, { text: " wrong answer" }],
    { x: 9.2, y: 1.38, w: 3.6, h: 0.4, fontSize: 16, color: MUTED });
  card(s, 0.7, 5.75, 5.85, 1.05);
  card(s, 6.8, 5.75, 5.85, 1.05);
  txt(s, [{ text: "Calibration: ", options: { bold: true } }, { text: "does 0.8 mean right 80% of the time? (ECE)" }], { x: 0.95, y: 5.75, w: 5.4, h: 1.05, fontSize: 19, valign: "middle" });
  txt(s, [{ text: "Discrimination: ", options: { bold: true } }, { text: "is right scored above wrong? (AUROC, 0.5 = coin flip)" }], { x: 7.05, y: 5.75, w: 5.4, h: 1.05, fontSize: 19, valign: "middle" });
  s.addNotes(
    "Prithvi: The usual fix people suggest is better uncertainty. But that hides two different things. " +
    "Calibration asks whether the numbers mean what they say: if a router says 0.8, is it right 80 percent of the time? " +
    "Discrimination asks whether right answers get higher scores than wrong ones. We measure it with AUROC, where 0.5 is a coin flip. " +
    "Look at these three toy routers, each scoring two right answers and two wrong ones. " +
    "Router A gives everything 0.5. It is perfectly calibrated and completely useless, because no threshold separates right from wrong. " +
    "Router B ranks perfectly but is overconfident, so it only works if you tune the threshold to about 0.965. Router C has both. " +
    "So the punchline is: without discrimination, no threshold helps. Without calibration, you just have to tune the threshold."
  );

  // ===================================================== 4. Our question and Jev
  s = addSlide("TITLE_ONLY", "Talk");
  T(s, "Our question: does a calibration-trained model help?");
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.7, y: 1.6, w: 5.4, h: 4.9, rectRadius: 0.15, fill: { color: "FFFFFF" }, line: { color: RC.jev, width: 3 } });
  txt(s, "Jev  (TypeSafe AI)", { x: 1.0, y: 1.85, w: 4.8, h: 0.6, fontSize: 28, bold: true, color: RC.jev });
  txt(s, "Sold as trained for calibrated decisions.", { x: 1.0, y: 2.6, w: 4.8, h: 0.9, fontSize: 22 });
  txt(s, "If calibration is the bottleneck, Jev should fix routing.", { x: 1.0, y: 3.55, w: 4.8, h: 1.0, fontSize: 22, bold: true });
  txt(s, "We treat that as a vendor claim to test.", { x: 1.0, y: 4.85, w: 4.8, h: 0.9, fontSize: 20, color: MUTED, italic: true });
  const hyps = [
    ["H1", "Jev is better calibrated than the other routers"],
    ["H2", "Seeing only the query, Jev ranks no better"],
    ["H3", "Ranking predicts routing gains, calibration does not"],
    ["H4", "Seeing the answer matters more than calibration training"],
    ["H5", "One fitted temperature recovers Jev's calibration edge"],
  ];
  hyps.forEach(([h, t], i) => {
    const y = 1.65 + i * 0.97;
    s.addShape(pres.shapes.OVAL, { x: 6.6, y, w: 0.75, h: 0.75, fill: { color: INK }, line: { color: INK } });
    txt(s, h, { x: 6.6, y, w: 0.75, h: 0.75, fontSize: 18, bold: true, color: "FFFFFF", align: "center", valign: "middle" });
    txt(s, t, { x: 7.6, y, w: 5.1, h: 0.75, fontSize: 20, valign: "middle" });
  });
  s.addNotes(
    "Prithvi: This is where Jev comes in. Jev is a hosted model from TypeSafe AI, and it is sold as trained for calibrated decisions. " +
    "So it is a natural experiment. If calibration is what holds routing back, a calibration-trained model should fix it. If it doesn't, the bottleneck is somewhere else. " +
    "We treated the calibration claim as something to test, not something to assume. " +
    "We wrote down five hypotheses before the full run. The two most important: we expected Jev to be better calibrated, and we expected ranking, not calibration, to be what predicts routing gains."
  );

  // ===================================================== 5. What we built
  s = addSlide("TITLE_ONLY", "Talk");
  T(s, "What we built");
  const flow = [
    ["LLMRouterBench", "13 models, 7 datasets\nrecorded answers and costs\nzero model inference"],
    ["Sample", "1,000 hard + 1,000 regular\nhard = 1 or 2 of 13 right\ntest: 602 (301 + 301)"],
    ["4 routers", ""],
    ["Simulate the cascade", "sweep the threshold\ntrack accuracy and cost"],
  ];
  const fw = 2.85, fg = 0.3;
  flow.forEach(([h, b], i) => {
    const x = 0.7 + i * (fw + fg);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.55, w: fw, h: 2.75, rectRadius: 0.15, fill: { color: SOFT }, line: { color: SOFT } });
    txt(s, h, { x: x + 0.2, y: 1.7, w: fw - 0.4, h: 0.5, fontSize: 20, bold: true });
    if (b) txt(s, b, { x: x + 0.2, y: 2.3, w: fw - 0.4, h: 1.9, fontSize: 17, color: "374151" });
    if (i < flow.length - 1) arrow(s, x + fw + 0.02, 2.9, x + fw + fg - 0.02, 2.9);
  });
  const rx = 0.7 + 2 * (fw + fg) + 0.2;
  [["jev", "Jev"], ["openai_decisions", "Luna (Decisions)"], ["luna_stated", "Luna (chat)"], ["trained", "Trained"]].forEach(([k, l], i) => {
    s.addShape(pres.shapes.OVAL, { x: rx, y: 2.43 + i * 0.47, w: 0.22, h: 0.22, fill: { color: RC[k] }, line: { color: RC[k] } });
    txt(s, l, { x: rx + 0.32, y: 2.3 + i * 0.47, w: 2.2, h: 0.38, fontSize: 17, bold: true, valign: "middle" });
  });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.7, y: 4.6, w: 5.85, h: 1.15, rectRadius: 0.15, fill: { color: "FFFFFF" }, line: { color: LINE, width: 1.5 } });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 6.8, y: 4.6, w: 5.85, h: 1.15, rectRadius: 0.15, fill: { color: "FFFFFF" }, line: { color: LINE, width: 1.5 } });
  txt(s, [{ text: "Query only:  ", options: { bold: true } }, { text: "pay only the accepted model" }], { x: 0.95, y: 4.6, w: 5.4, h: 1.15, fontSize: 20, valign: "middle" });
  txt(s, [{ text: "Query + answer:  ", options: { bold: true } }, { text: "pay every model run" }], { x: 7.05, y: 4.6, w: 5.4, h: 1.15, fontSize: 20, valign: "middle" });
  txt(s, "Controls:", { x: 0.7, y: 6.05, w: 1.5, h: 0.5, fontSize: 19, bold: true, valign: "middle", color: MUTED });
  chip(s, 2.2, 6.05, 1.5, "Flat", RC.flat);
  chip(s, 3.9, 6.05, 2.75, "Dataset ID only", RC.dataset_id);
  chip(s, 6.85, 6.05, 3.25, "Temperature scaling", INK);
  s.addNotes(
    "Prithvi: Here's what we built. We used LLMRouterBench, which has recorded answers and costs from 13 models on 7 datasets, so we never had to run a model ourselves. Everything is a simulation over real outputs. " +
    "We sampled a thousand hard and a thousand regular questions. Hard means only one or two of the thirteen models got it right. The test set is 602 questions, half hard, half regular. " +
    "Four routers score every answer: Jev; OpenAI's Luna behind the same decisions interface as Jev, which is our like-for-like control; the same Luna as a chat model; and a classifier trained on embeddings. " +
    "We run two modes. In query only, the router decides before anything runs, so you pay only for the accepted model. In query plus answer, the router reads each answer, so you pay for every model you ran. " +
    "And three controls: a flat score, a classifier that only knows the dataset name, and temperature scaling. Keshav will take you through the results."
  );

  // ===================================================== 6. Result 1
  s = addSlide("TITLE_ONLY", "Talk");
  T(s, "Result 1: on hard questions, it's a coin flip");
  fitImg(s, path.join(FIG, "s6_hard_vs_regular.png"), 0.6, 1.5, 9.4, 4.9, "Within-rung AUROC on regular vs hard questions for Jev, Luna Decisions and Luna chat, query only");
  card(s, 10.2, 1.7, 2.45, 4.6);
  txt(s, "Regular", { x: 10.4, y: 1.9, w: 2.1, h: 0.4, fontSize: 18, bold: true, color: MUTED });
  txt(s, "the router can tell", { x: 10.4, y: 2.3, w: 2.1, h: 0.8, fontSize: 19 });
  txt(s, "Hard", { x: 10.4, y: 3.5, w: 2.1, h: 0.4, fontSize: 18, bold: true, color: WRONG });
  txt(s, "right and wrong look the same", { x: 10.4, y: 3.9, w: 2.1, h: 1.2, fontSize: 19 });
  txt(s, "Query only, 301 hard and 301 regular test questions.", { x: 0.7, y: 6.55, w: 9, h: 0.35, fontSize: 14, color: MUTED });
  const wr = N.wr_qo;
  s.addNotes(
    `Keshav: Here's our first result. On the x axis is discrimination, how well each router ranks right answers above wrong ones. The dashed line at 0.5 is a coin flip. ` +
    `On regular questions, the hollow circles, Jev scores ${f3(wr.regular.jev)} and Luna as a chat model ${f3(wr.regular.luna_stated)}. That's real signal. ` +
    `Now look at the filled dots, the hard questions. Jev drops to ${f3(wr.hard.jev)}, Luna Decisions ${f3(wr.hard.openai_decisions)}, Luna chat ${f3(wr.hard.luna_stated)}. All three sit right on the coin flip line. ` +
    "So exactly on the questions where routing should matter most, these general-purpose routers cannot tell a right answer from a wrong one. Calibrated or not."
  );

  // ===================================================== 7. Live demo
  s = addSlide("TITLE_ONLY", "Talk");
  T(s, "See it yourself");
  s.addImage({ data: qrDemo, x: 0.9, y: 1.7, w: 3.6, h: 3.6, altText: "QR code to the demo" });
  txt(s, DEMO_URL.replace("https://", ""), { x: 0.6, y: 5.45, w: 4.2, h: 0.5, fontSize: 17, bold: true, align: "center", color: "0B57D0" });
  txt(s, "Scan, pick a router, flip between regular and hard.", { x: 0.6, y: 5.95, w: 4.2, h: 0.8, fontSize: 17, color: MUTED, align: "center" });
  const shot = pngSize(path.join(FIG, "demo_screenshot.png"));
  const sh = (7.35 * shot.h) / shot.w;
  s.addShape(pres.shapes.RECTANGLE, { x: 5.3, y: 1.5, w: 7.35, h: sh, fill: { color: "FFFFFF" }, line: { color: LINE, width: 1.5 }, shadow: { type: "outer", color: "000000", opacity: 0.18, blur: 8, offset: 3, angle: 90 } });
  s.addImage({ path: path.join(FIG, "demo_screenshot.png"), x: 5.3, y: 1.5, w: 7.35, h: sh, altText: "Screenshot of the interactive demo" });
  s.addNotes(
    "Keshav: You can try this yourself. Scan the code, it works on your phone. " +
    "At the top, you can watch a question climb the ladder. The router scores the cheap model's answer, and if the score clears the dashed threshold line, it ships that answer. If not, it moves up a rung. You see whether the shipped answer was right and what it cost compared to always using the top model. " +
    "Then the second section shows the result we just saw, live: green piles are right answers, red piles are wrong answers. On regular questions the piles separate. Switch to hard and they sit on top of each other. " +
    "Pick any router, and the same thing happens. Feel free to play with it during the rest of the talk."
  );

  // ===================================================== 8. Result 2
  s = addSlide("TITLE_ONLY", "Talk");
  T(s, "Result 2: it's not the ladder, it's mostly the dataset");
  txt(s, `${N.n_solv} hard questions the ladder can solve`, { x: 0.7, y: 1.45, w: 5.9, h: 0.45, fontSize: 21, bold: true });
  txt(s, `Oracle ${f3(N.solv_oracle_acc)} vs Best Single ${f3(N.solv_bs_acc)} accuracy, but routers stay at chance:`, { x: 0.7, y: 1.92, w: 5.9, h: 0.75, fontSize: 18, color: "374151" });
  fitImg(s, path.join(FIG, "s8_solvable.png"), 0.7, 2.75, 5.9, 4.0, "Within-rung AUROC on hard questions solvable on the ladder");
  txt(s, "A model that knows only the benchmark name does as well", { x: 6.95, y: 1.45, w: 5.7, h: 0.8, fontSize: 21, bold: true });
  txt(s, "Hard questions, query only:", { x: 6.95, y: 2.25, w: 5.7, h: 0.4, fontSize: 18, color: "374151" });
  fitImg(s, path.join(FIG, "s8_dataset.png"), 6.95, 2.75, 5.7, 4.0, "Trained router vs dataset-ID control on hard questions");
  s.addNotes(
    `Keshav: A fair objection is that maybe the ladder just has nothing to route between on hard questions. So we looked at the ${N.n_solv} hard questions where at least one of our three models gets it right. ` +
    `There, a perfect router gets every single one right, ${f3(N.solv_oracle_acc)}, versus ${f3(N.solv_bs_acc)} for always using the top model. So there is room. But the routers still score ${f3(N.wr_qo.hard_solvable.jev)}, ${f3(N.wr_qo.hard_solvable.openai_decisions)} and ${f3(N.wr_qo.hard_solvable.luna_stated)}. Coin flip. ` +
    `On the right: the only router above chance on hard questions is the one trained on labeled data, at ${f3(N.wr_qo.hard.trained)}. But a classifier that knows nothing except the benchmark name gets ${f3(N.wr_qo.hard.dataset_id)}. So most of what labels buy you is knowing which dataset a question came from.`
  );

  // ===================================================== 9. Result 3
  s = addSlide("TITLE_ONLY", "Talk");
  T(s, "Result 3: calibration is not the bottleneck");
  const e = N.ece_qo, wa = N.wr_qo.all_raw;
  const cards = [
    { h: "Jev vs Luna (Decisions), same interface", rows: [["ECE", `${f3(e.jev)}  vs  ${f3(e.openai_decisions)}`, "same calibration", INK], ["AUROC", `${f3(wa.jev)}  vs  ${f3(wa.openai_decisions)}`, "Jev ranks better", RC.jev]] },
    { h: "One fitted temperature (Luna chat)", rows: [["ECE", `${f3(e.luna_stated)} → ${f3(e["luna_stated+T"])}`, "calibration improved", RIGHT], ["Routing", `${f3(N.rauc_qo.luna_stated)} → ${f3(N.rauc_qo["luna_stated+T"])}`, "routing unchanged", INK]] },
    { h: "Same model, different interface", rows: [["AUROC", `${f3(wa.luna_stated)}`, "Luna as chat", RC.luna_stated], ["AUROC", `${f3(wa.openai_decisions)}`, "Luna (Decisions)", RC.openai_decisions]] },
  ];
  cards.forEach((c, i) => {
    const x = 0.7 + i * 4.08;
    card(s, x, 1.55, 3.8, 4.95);
    txt(s, c.h, { x: x + 0.25, y: 1.75, w: 3.3, h: 0.85, fontSize: 19, bold: true });
    c.rows.forEach(([lab, val, note, col], k) => {
      const y = 2.8 + k * 1.8;
      txt(s, lab, { x: x + 0.25, y, w: 3.3, h: 0.35, fontSize: 15, bold: true, color: MUTED });
      txt(s, val, { x: x + 0.25, y: y + 0.32, w: 3.4, h: 0.75, fontSize: 34, bold: true, color: col });
      txt(s, note, { x: x + 0.25, y: y + 1.05, w: 3.3, h: 0.4, fontSize: 18, color: "374151" });
    });
  });
  txt(s, "Query only, all test questions. Lower ECE is better calibrated; higher AUROC ranks better.", { x: 0.7, y: 6.6, w: 11.5, h: 0.35, fontSize: 14, color: MUTED });
  s.addNotes(
    `Keshav: Third result: calibration is not what's missing. Left: Jev and Luna behind the same interface have the same calibration error, ${f3(e.jev)} versus ${f3(e.openai_decisions)}. Where Jev wins is ranking, ${f3(wa.jev)} versus ${f3(wa.openai_decisions)}. ` +
    `Middle: one fitted number, a temperature, cuts Luna chat's calibration error from ${f3(e.luna_stated)} to ${f3(e["luna_stated+T"])}. And the routing curve does not move at all. With one shared threshold, rescaling the scores cannot change what a router can achieve. ` +
    `Right: the same OpenAI model ranks at ${f3(wa.luna_stated)} as a chat model and ${f3(wa.openai_decisions)} behind its decisions interface. The interface matters more than calibration training.`
  );

  // ===================================================== 10. Takeaways
  s = addSlide("TITLE_ONLY", "Talk");
  T(s, "Takeaways");
  const take = [
    ["1", "No router beat Best Single on cost and accuracy."],
    ["2", "On hard questions, general confidence is at chance, calibrated or not."],
    ["3", "Try a cheap per-task acceptance rate before a fancy confidence model."],
    ["4", "Evaluate routers within a rung and within a dataset."],
  ];
  take.forEach(([k, t], i) => {
    const y = 1.6 + i * 1.08;
    s.addShape(pres.shapes.OVAL, { x: 0.7, y, w: 0.72, h: 0.72, fill: { color: i === 1 ? RC.jev : INK }, line: { color: i === 1 ? RC.jev : INK } });
    txt(s, k, { x: 0.7, y, w: 0.72, h: 0.72, fontSize: 22, bold: true, color: "FFFFFF", align: "center", valign: "middle" });
    txt(s, t, { x: 1.65, y, w: 7.1, h: 0.72, fontSize: 22, valign: "middle", bold: i === 1 });
  });
  txt(s, "Limits: simulated, 301 hard test questions, same 7 datasets for train and test.", { x: 0.7, y: 6.05, w: 8.2, h: 0.6, fontSize: 16, color: MUTED });
  [[qrDemo, "Demo"], [qrRepo, "Code"]].forEach(([d, l], i) => {
    const x = 8.85 + i * 2.0;
    s.addImage({ data: d, x, y: 1.7, w: 1.85, h: 1.85, altText: `QR code: ${l}` });
    txt(s, l, { x, y: 3.6, w: 1.85, h: 0.4, fontSize: 18, bold: true, align: "center" });
  });
  txt(s, "Thank you. Questions?", { x: 8.85, y: 4.5, w: 3.6, h: 0.6, fontSize: 24, bold: true, align: "center", color: RC.jev });
  s.addNotes(
    "Prithvi: To wrap up. No router beat simply using the best single model on cost and accuracy. " +
    "On hard questions, general-purpose confidence is at chance, whether it's calibrated or not. " +
    "So before buying a fancy confidence model, try something cheap: a per-task acceptance rate learned from a few hundred labeled examples. " +
    "And if you evaluate routers, measure them within a rung and within a dataset, or you will mistake knowing the model or the benchmark for real signal. " +
    "Our limits: this is a simulation, we have 301 hard test questions, and we train and test on the same seven datasets. Thanks, happy to take questions."
  );

  // ===================================================== Backup
  pres.addSection({ title: "Backup" });
  s = addSlide("BLANK_NUM", "Backup");
  txt(s, "Backup", { x: 0.7, y: 2.8, w: 12, h: 1.2, fontSize: 54, bold: true });
  txt(s, "Slides for questions", { x: 0.7, y: 4.0, w: 12, h: 0.6, fontSize: 24, color: MUTED });
  s.addNotes("Backup slides for questions.");

  // B1 scorecard
  s = addSlide("TITLE_ONLY", "Backup");
  T(s, "B1. Hypothesis scorecard");
  const score = [
    ["H1", "Jev is better calibrated", "Mixed", "D97706"],
    ["H2", "Seeing only the query, Jev ranks no better", "Not supported", WRONG],
    ["H3", "Ranking predicts routing, calibration does not", "Suggestive", "D97706"],
    ["H4", "Seeing the answer matters far more", "Not supported", WRONG],
    ["H5", "Temperature scaling recovers the calibration edge", "Holds for the chat LLM, but cannot affect routing", RIGHT],
  ];
  score.forEach(([h, claim, verdict, col], i) => {
    const y = 1.6 + i * 1.0;
    card(s, 0.7, y, 11.95, 0.85);
    txt(s, h, { x: 0.95, y, w: 0.8, h: 0.85, fontSize: 20, bold: true, valign: "middle" });
    txt(s, claim, { x: 1.8, y, w: 5.6, h: 0.85, fontSize: 19, valign: "middle" });
    txt(s, verdict, { x: 7.5, y, w: 5.0, h: 0.85, fontSize: 19, bold: true, color: col, valign: "middle" });
  });
  s.addNotes("Backup. H1 is mixed: Jev is better calibrated than the chat model but not than its same-interface control. H2 is not supported: Jev ranks better overall, though not on hard questions. H3 is suggestive, with few non-independent points. H4 is not supported. H5 holds for the chat model, but with one shared threshold it cannot change routing.");

  // B2 cost-accuracy
  s = addSlide("TITLE_ONLY", "Backup");
  T(s, "B2. Cost-accuracy curves, L3 ladder (paper Figure 2)");
  fitImg(s, path.join(ROOT, "results", "figures", "fig2_cost_accuracy_L3.png"), 0.7, 1.45, 11.95, 5.4, "Cost-accuracy curves, L3 ladder");
  s.addNotes("Backup. Every router sits near the random router's curve and far below the oracle frontier, in both modes. Router cost is included.");

  // B3 fixed threshold
  s = addSlide("TITLE_ONLY", "Backup");
  T(s, "B3. At a fixed threshold of 0.5, calibration shows");
  fitImg(s, path.join(FIG, "b3_fixed_threshold.png"), 0.7, 1.5, 11.95, 5.2, "Test accuracy at threshold 0.5");
  s.addNotes(`Backup. When nobody tunes the threshold, calibration matters: the overconfident Luna chat router accepts the cheap answer too often and reaches ${f3(N.fixed_acc["Luna (chat)"])}. The calibrated trained router lands closest to Best Single, but the equally calibrated dataset-ID control does not, so calibration is necessary but not sufficient.`);

  // B4 L13
  s = addSlide("TITLE_ONLY", "Backup");
  T(s, "B4. All 13 models: routers stay near random");
  fitImg(s, path.join(FIG, "b4_l13.png"), 0.7, 1.6, 11.95, 5.0, "Routing AUC on the 13-model ladder");
  s.addNotes(`Backup. On the thirteen-model ladder, query only, Jev reaches routing AUC ${f3(N.l13["Jev"])} and Luna Decisions ${f3(N.l13["Luna (Decisions)"])}, below a random router at ${f3(N.l13["Random router"])}, while the oracle reaches ${f3(N.l13["Oracle"])}.`);

  // B5 noise
  s = addSlide("TITLE_ONLY", "Backup");
  T(s, "B5. Run-to-run noise (pilot, 50 queries, 3 draws)");
  const nz = N.noise;
  const nrows = [["Luna (Decisions)", nz.dec_qo, RC.openai_decisions, "deterministic"], ["Jev", nz.jev_qo, RC.jev, "nearly deterministic"],
    ["Luna (chat), query only", nz.luna_qo, RC.luna_stated, "noisy"], ["Luna (chat), query + answer", nz.luna_qa, RC.luna_stated, "noisy"]];
  nrows.forEach(([lab, v, col, note], i) => {
    const y = 1.65 + i * 1.12;
    card(s, 0.7, y, 11.95, 0.95);
    s.addShape(pres.shapes.OVAL, { x: 0.95, y: y + 0.36, w: 0.24, h: 0.24, fill: { color: col }, line: { color: col } });
    txt(s, lab, { x: 1.35, y, w: 5.4, h: 0.95, fontSize: 21, bold: true, valign: "middle" });
    txt(s, f3(v), { x: 6.9, y, w: 2.0, h: 0.95, fontSize: 30, bold: true, valign: "middle" });
    txt(s, note, { x: 9.0, y, w: 3.5, h: 0.95, fontSize: 19, color: MUTED, valign: "middle" });
  });
  txt(s, "Correlation of two draws of the same request. The full run averages three Luna chat draws.", { x: 0.7, y: 6.25, w: 11.9, h: 0.45, fontSize: 16, color: MUTED });
  s.addNotes("Backup. In the pilot we sent identical requests three times. The Decisions model was deterministic, Jev nearly so, and Luna chat, which reasons before answering, was noisy. That is why the full run averages three Luna chat draws on validation and test.");

  // B6 spend
  s = addSlide("TITLE_ONLY", "Backup");
  T(s, "B6. What it cost");
  txt(s, `$${N.spend_usd.toFixed(2)}`, { x: 0.7, y: 2.0, w: 6, h: 1.6, fontSize: 96, bold: true, color: RIGHT });
  txt(s, "total API spend for the whole project", { x: 0.7, y: 3.65, w: 6, h: 0.5, fontSize: 22, color: "374151" });
  txt(s, `${N.spend_calls.toLocaleString("en-US")}`, { x: 7.0, y: 2.0, w: 5.6, h: 1.6, fontSize: 96, bold: true });
  txt(s, "logged API calls, including pilots", { x: 7.0, y: 3.65, w: 5.6, h: 0.5, fontSize: 22, color: "374151" });
  txt(s, "Jev cost as reported by the provider; OpenAI cost from tokens times list price. Every call is logged in results/tables/spend.csv.", { x: 0.7, y: 5.3, w: 11.9, h: 0.8, fontSize: 18, color: MUTED });
  s.addNotes(`Backup. The whole project cost about ${N.spend_usd.toFixed(2)} dollars across roughly ${Math.round(N.spend_calls / 1000)} thousand logged calls, because every model answer was precomputed and only the routers were called.`);

  // B7 limitations
  s = addSlide("TITLE_ONLY", "Backup");
  T(s, "B7. Limitations");
  const lim = [
    "Simulated from recorded outputs and costs, not deployed.",
    "Hard is defined from the outcomes we evaluate; HLE and SimpleQA dominate; 301 hard test queries.",
    "Jev and Luna Decisions scored once per request; phrasings chosen on 100 validation queries.",
    "OpenAI routers judge answers from two OpenAI models; self-preference not tested.",
    "Jev's calibration training is an unverified vendor claim; its endpoint is alpha.",
    "Thresholds set from probabilities and costs were not studied.",
    "Trained router and dataset-ID control use the same 7 datasets for train and test.",
    "L13 covers two routers; cross-router correlations rest on few points.",
  ];
  txt(s, lim.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < lim.length - 1 } })), { x: 0.7, y: 1.5, w: 11.9, h: 5.2, fontSize: 19, paraSpaceAfter: 8 });
  s.addNotes("Backup. The main limitations, summarized in Section 5 of the paper.");

  const out = path.join(ROOT, "slides", "deck.pptx");
  await pres.writeFile({ fileName: out });
  if (APPLY_THEME) {
    const { applyTheme } = require(APPLY_THEME);
    await applyTheme(out, THEME);
  }
  console.log(`wrote ${out} (${n} slides)`);
})();

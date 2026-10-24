const pptxgen = require("pptxgenjs");
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";            // 13.3 x 7.5
pres.author = "SurgVideoRAG";
pres.title = "SurgVideoRAG Architectures";

const INK = "0E3A43", TEAL = "028090", SEA = "00A896", MUTE = "4A6168";
const TINT = "EAF5F4", CHIP = "D7EFEC", WHITE = "FFFFFF", LINE = "BcD9D6";
const sh = () => ({ type: "outer", color: "000000", blur: 7, offset: 2, angle: 90, opacity: 0.12 });

function card(slide, x, y, w, h, fill) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: 0.09, fill: { color: fill }, line: { color: LINE, width: 1 }, shadow: sh()
  });
}
function arrow(slide, x, y) {
  slide.addText(">", { x, y, w: 0.3, h: 0.4, fontSize: 20, bold: true, color: TEAL, align: "center", valign: "middle", margin: 0 });
}

/* ===================== SLIDE 1 ===================== */
let s = pres.addSlide();
s.background = { color: WHITE };
s.addText("SurgVideoRAG: System Architecture", { x: 0.6, y: 0.35, w: 12.1, h: 0.6, fontSize: 34, bold: true, color: INK, fontFace: "Calibri", margin: 0 });
s.addText("Multi-channel Video-RAG context feeding a multi-agent chain-of-thought reasoner (Gemini)", { x: 0.6, y: 0.98, w: 12.1, h: 0.4, fontSize: 15, color: MUTE, fontFace: "Calibri", margin: 0 });

// pipeline flow row
const fy = 1.7, fh = 2.2, fw = 2.18, gap = 0.34;
let fx = 0.6;
const stages = [
  ["Video to frames", ["decord", "32 keyframes"], TINT],
  ["Video-RAG channels", ["ASR  -  Whisper", "DET  -  SurgSAM-2", "PHASE  -  SurgVLP", "KG  -  instrument rules"], CHIP],
  ["Context fusion", ["Contriever", "+ FAISS retrieval"], TINT],
  ["SurgRAW orchestrator", ["multi-agent CoT", "Gemini 3.5 Flash"], CHIP],
  ["Answer", ["MCQ letter", "+ reasoning trace"], TINT],
];
stages.forEach((st, i) => {
  card(s, fx, fy, fw, fh, st[2]);
  s.addText(st[0], { x: fx + 0.12, y: fy + 0.18, w: fw - 0.24, h: 0.5, fontSize: 14, bold: true, color: INK, align: "center", fontFace: "Calibri", margin: 0 });
  s.addText(st[1].map((t, k) => ({ text: t, options: { breakLine: k < st[1].length - 1, bullet: false } })),
    { x: fx + 0.14, y: fy + 0.75, w: fw - 0.28, h: fh - 0.9, fontSize: 11.5, color: MUTE, align: "center", valign: "top", fontFace: "Calibri", margin: 0, lineSpacingMultiple: 1.15 });
  if (i < stages.length - 1) arrow(s, fx + fw + 0.03, fy + fh / 2 - 0.2);
  fx += fw + gap;
});

// two notebooks row
const ny = 4.45, nh = 2.45, nw = 5.95;
card(s, 0.6, ny, nw, nh, WHITE);
card(s, 0.6 + nw + 0.5, ny, nw, nh, WHITE);
s.addText([{ text: "Notebook 2  -  Base + general eval", options: {} }], { x: 0.85, y: ny + 0.18, w: nw - 0.5, h: 0.4, fontSize: 16, bold: true, color: TEAL, fontFace: "Calibri", margin: 0 });
s.addText([
  { text: "Full SurgVideoRAG inference pipeline (above)", options: { bullet: true, breakLine: true } },
  { text: "Evaluation lane reuses the orchestrator", options: { bullet: true, breakLine: true } },
  { text: "Scores open VQA sets: SSG-VQA, PSI-AVA, Surgical-VQA", options: { bullet: true, breakLine: true } },
  { text: "Open alternative to the gated SurgCOTBench", options: { bullet: true } },
], { x: 0.9, y: ny + 0.72, w: nw - 0.55, h: nh - 0.9, fontSize: 12.5, color: INK, fontFace: "Calibri", margin: 0, paraSpaceAfter: 5 });

const n2x = 0.6 + nw + 0.5;
s.addText([{ text: "Notebook 1  -  Base + ENT-VQA generator", options: {} }], { x: n2x + 0.25, y: ny + 0.18, w: nw - 0.5, h: 0.4, fontSize: 16, bold: true, color: TEAL, fontFace: "Calibri", margin: 0 });
s.addText([
  { text: "Playlist videos -> frames + ASR narration", options: { bullet: true, breakLine: true } },
  { text: "Gemini synthesizes grounded MCQs (vision + voiceover)", options: { bullet: true, breakLine: true } },
  { text: "Writes an ENT benchmark in SurgCOTBench schema", options: { bullet: true, breakLine: true } },
  { text: "Same orchestrator then answers + is scored", options: { bullet: true } },
], { x: n2x + 0.3, y: ny + 0.72, w: nw - 0.55, h: nh - 0.9, fontSize: 12.5, color: INK, fontFace: "Calibri", margin: 0, paraSpaceAfter: 5 });

s.addNotes(
  "This is a RETRIEVAL system, not a trained model. Gemini does the reasoning; the surgical models only supply retrieval context. " +
  "Flow: a surgical video is sampled to 32 keyframes (decord). Four parallel Video-RAG channels extract evidence: ASR (Whisper) transcribes the voiceover; DET (SurgSAM-2, SAM2 + EndoVis-18 fine-tuned weights) segments instruments; PHASE (SurgVLP zero-shot) classifies the surgical phase per frame; KG applies instrument-action and phase-instrument consistency rules (this replaces the OCR channel of the original Video-RAG). " +
  "These are fused into a Video-RAG context with Contriever embeddings + FAISS retrieval, then passed to the SurgRAW orchestrator, a hierarchical multi-agent chain-of-thought workflow over Gemini 3.5 Flash, which produces the final MCQ answer plus a reasoning trace. " +
  "Two notebooks share this core. Notebook 2 adds an evaluation lane that scores the orchestrator on OPEN surgical-VQA datasets (SSG-VQA, PSI-AVA, Surgical-VQA) - the no-approval alternative to the gated SurgCOTBench - measuring GENERAL (laparoscopic/robotic) surgical competence. Notebook 1 adds an ENT-VQA generator: it turns a narrated ENT playlist into a benchmark by having Gemini synthesize grounded multiple-choice questions from each keyframe and its voiceover, written in the same CSV schema, then evaluates the orchestrator on it. " +
  "Key honesty points to deliver verbally: (1) making it 'good at ENT' is a DATA/retrieval problem, not fine-tuning - put ENT knowledge in the index. (2) The ENT benchmark uses Gemini-generated 'silver' labels - same model writes and answers, so there is self-confirmation risk; spot-check before reporting numbers. (3) DET still uses generic grid-point prompts, the weakest link."
);

/* ===================== SLIDE 2 ===================== */
let s2 = pres.addSlide();
s2.background = { color: WHITE };
s2.addText("Publishable Research Directions", { x: 0.6, y: 0.35, w: 12.1, h: 0.6, fontSize: 34, bold: true, color: INK, fontFace: "Calibri", margin: 0 });
s2.addText("Four distinct contributions this architecture can support, with target venues", { x: 0.6, y: 0.98, w: 12.1, h: 0.4, fontSize: 15, color: MUTE, fontFace: "Calibri", margin: 0 });

const papers = [
  ["1", "First ENT Surgical Video-RAG", "Domain transfer of laparoscopic VLMs to otologic surgery: ENT phase taxonomy, ENT knowledge graph, training-free adaptation.", "MICCAI / IPCAI / IJCARS"],
  ["2", "Auto-synthesizing VQA benchmarks", "Scalable surgical VQA benchmark creation from narrated lecture videos via ASR + VLM - weak supervision, no manual labels.", "MICCAI (AMAI) / NeurIPS D&B"],
  ["3", "Training-free multi-channel Video-RAG", "System + ablation paper: SAM2 detection, zero-shot VLM phase, KG consistency, and RAG fused without any fine-tuning.", "IJCARS / WACV / MICCAI"],
  ["4", "Cross-domain VLM generalization", "Empirical study: how laparoscopic-pretrained SurgVLP transfers to ENT, and RAG-grounding vs fine-tuning as adaptation.", "MICCAI workshop / ISBI / EMBC"],
];
const cw = 5.95, ch = 2.45, cgx = 0.6, cgy = 1.7, colgap = 0.5, rowgap = 0.35;
papers.forEach((p, i) => {
  const col = i % 2, row = Math.floor(i / 2);
  const x = cgx + col * (cw + colgap), y = cgy + row * (ch + rowgap);
  card(s2, x, y, cw, ch, WHITE);
  s2.addShape(pres.shapes.OVAL, { x: x + 0.28, y: y + 0.3, w: 0.62, h: 0.62, fill: { color: TEAL } });
  s2.addText(p[0], { x: x + 0.28, y: y + 0.3, w: 0.62, h: 0.62, fontSize: 22, bold: true, color: WHITE, align: "center", valign: "middle", margin: 0 });
  s2.addText(p[1], { x: x + 1.1, y: y + 0.28, w: cw - 1.35, h: 0.7, fontSize: 16, bold: true, color: INK, fontFace: "Calibri", margin: 0, valign: "middle" });
  s2.addText(p[2], { x: x + 1.1, y: y + 1.0, w: cw - 1.35, h: 0.95, fontSize: 12.5, color: MUTE, fontFace: "Calibri", margin: 0, lineSpacingMultiple: 1.1 });
  s2.addText([{ text: "Target: ", options: { bold: true, color: SEA } }, { text: p[3], options: { color: SEA } }],
    { x: x + 1.1, y: y + ch - 0.5, w: cw - 1.35, h: 0.35, fontSize: 12, fontFace: "Calibri", margin: 0 });
});

s2.addNotes(
  "Four publishable angles, ordered by novelty: \n" +
  "1. First ENT Surgical Video-RAG - the strongest novelty hook. No prior surgical-VQA / multi-agent-CoT work targets ENT (all are laparoscopic or robotic). Contributions: an ENT surgical-phase taxonomy, an ENT instrument-action knowledge graph, and a training-free pipeline that adapts laparoscopic-pretrained models to ENT via retrieval. Venues: MICCAI, IPCAI, or the journal IJCARS. \n" +
  "2. Automatic VQA benchmark synthesis - the ENT generator IS a method: using ASR + a VLM to auto-generate grounded VQA from narrated surgery videos, a scalable weak-supervision alternative to costly manual annotation (how SSG-VQA and SurgCOTBench were partly built). Frame it as data-centric AI. Venues: MICCAI AMAI workshop, or NeurIPS Datasets & Benchmarks. Caveat to address head-on: validate silver labels against clinicians and against a different judge model to avoid self-confirmation bias. \n" +
  "3. Training-free multi-channel Video-RAG - a systems + ablation paper. Contribution is the combination (SAM2 instrument detection + zero-shot VLM phase + KG consistency + RAG) and a rigorous ablation showing each channel's marginal value, plus KG-grounded consistency as a hallucination-reduction mechanism. Venues: IJCARS, WACV, MICCAI. \n" +
  "4. Cross-domain VLM generalization study - empirical: quantify how far laparoscopic-pretrained SurgVLP transfers to ENT, and compare RAG-grounding vs lightweight fine-tuning (the PeskaVLP ASR-contrastive recipe on the ENT playlist) as adaptation strategies. Good for a workshop, ISBI, or EMBC. \n" +
  "Strategy tip to say aloud: papers 2 and 3 are achievable NOW with what is built; paper 1 is the high-impact target once an ENT eval set exists; paper 4 is the natural follow-up if fine-tuning is pursued. Be transparent about limitations (silver labels, grid-point DET prompts, laparoscopic-biased backbones) - reviewers in this community reward honesty about them."
);

pres.writeFile({ fileName: "SurgVideoRAG_Architectures.pptx" }).then(f => console.log("WROTE", f));

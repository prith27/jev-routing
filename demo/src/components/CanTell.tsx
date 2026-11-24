import { useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, XAxis, YAxis } from "recharts";
import type { DemoData, Mode, RouterId } from "../data";
import { MODE_HELP, MODE_NAMES, RIGHT_COLOR, ROUTER_COLORS, ROUTER_NAMES, WRONG_COLOR } from "../constants";
import { auroc, histogram } from "../stats";
import { Segmented } from "./Controls";

const BINS = 20;

function verdict(a: number, hard: boolean): string {
  const who = hard ? "Hard questions" : "Regular questions";
  if (a < 0.6) return `${who}: the piles overlap. The router is guessing.`;
  if (a < 0.7) return `${who}: the piles barely separate. The router has a weak signal.`;
  return `${who}: the piles separate. The router can tell.`;
}

export function CanTell({ data }: { data: DemoData }) {
  const [router, setRouter] = useState<RouterId>("jev");
  const [hard, setHard] = useState(false);
  const [mode, setMode] = useState<Mode>("qo");
  const [rung, setRung] = useState(1);

  const view = useMemo(() => {
    const p: number[] = [];
    const y: number[] = [];
    data.queries.forEach((q, i) => {
      if (q.hard !== hard) return;
      p.push(data.scores[router][mode][i][rung]);
      y.push(q.correct[rung]);
    })
    const right = p.filter((_, i) => y[i] === 1);
    const wrong = p.filter((_, i) => y[i] === 0);
    const hr = histogram(right, BINS);
    const hw = histogram(wrong, BINS);
    const bins = hr.map((_, b) => ({
      bin: ((b + 0.5) / BINS).toFixed(3),
      right: +(100 * hr[b]).toFixed(1),
      wrong: +(100 * hw[b]).toFixed(1),
    }));
    return { a: auroc(p, y), nRight: right.length, nWrong: wrong.length, bins };
  }, [data, router, hard, mode, rung]);

  const paper = data.paperWithinRung[router][mode][hard ? "hard" : "regular"];
  const aTxt = Number.isNaN(view.a) ? "n/a" : view.a.toFixed(2);
  const summary = `Histogram of ${ROUTER_NAMES[router]}'s scores on ${data.models[rung]}: ${view.nRight} right answers and ${view.nWrong} wrong answers. AUROC ${aTxt}.`;

  return (
    <section id="tell" className="section" aria-labelledby="tell-h">
      <h2 id="tell-h">1. Can the router tell?</h2>
      <p className="lede">
        A router gives every answer a score: how likely is this model to be right? A useful router scores right answers higher
        than wrong ones. Pick a router and compare the two piles.
      </p>

      <div className="controls">
        <Segmented
          label="Router"
          value={router}
          onChange={setRouter}
          options={data.routers.map((r) => ({ value: r, label: ROUTER_NAMES[r], color: ROUTER_COLORS[r] }))}
        />
        <Segmented label="Questions" value={hard ? "hard" : "regular"} onChange={(v) => setHard(v === "hard")}
          options={[{ value: "regular", label: "Regular" }, { value: "hard", label: "Hard" }]} />
        <Segmented label="Router sees" value={mode} onChange={setMode}
          options={[{ value: "qo", label: MODE_NAMES.qo }, { value: "qa", label: MODE_NAMES.qa }]} />
        <Segmented label="Model being judged" value={rung} onChange={setRung}
          options={data.models.map((m, k) => ({ value: k, label: `${k + 1}. ${m}` }))} />
      </div>
      <p className="help">{MODE_HELP[mode]}</p>

      <div className="tell-grid">
        <figure className="chart-card">
          <div className="legend" aria-hidden="true">
            <span><span className="key key-right" /> Right answers</span>
            <span><span className="key key-wrong" /> Wrong answers</span>
          </div>
          <div className="chart" role="img" aria-label={summary}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={view.bins} barGap="-100%" barCategoryGap={1} margin={{ top: 8, right: 8, bottom: 28, left: 0 }}>
                <defs>
                  <pattern id="hatch-wrong" patternUnits="userSpaceOnUse" width="7" height="7" patternTransform="rotate(45)">
                    <rect width="7" height="7" fill={WRONG_COLOR} fillOpacity="0.18" />
                    <line x1="0" y1="0" x2="0" y2="7" stroke={WRONG_COLOR} strokeWidth="3" />
                  </pattern>
                </defs>
                <CartesianGrid vertical={false} stroke="#e5e5e5" />
                <XAxis dataKey="bin" type="category" ticks={["0.025", "0.275", "0.525", "0.775", "0.975"]}
                  tickFormatter={(v: string) => (Math.round(Number(v) * 4) / 4).toFixed(2)} tick={{ fontSize: 15, fill: "#333" }}
                  label={{ value: "router's score", position: "insideBottom", offset: -18, fontSize: 15, fill: "#333" }} />
                <YAxis unit="%" tick={{ fontSize: 15, fill: "#333" }} width={52} allowDecimals={false} />
                <Bar dataKey="wrong" fill="url(#hatch-wrong)" stroke={WRONG_COLOR} strokeWidth={1.5} isAnimationActive={false} />
                <Bar dataKey="right" fill={RIGHT_COLOR} fillOpacity={0.55} stroke={RIGHT_COLOR} strokeWidth={1.5} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <figcaption className="small">
            Score 0 means surely wrong, 1 means surely right. Bars show the share of each pile in each score bin. {view.nRight} right and {view.nWrong} wrong answers from {data.models[rung]}
            {view.nRight < 30 ? ". Few right answers here, so this one number is noisy." : "."}
          </figcaption>
        </figure>

        <div className="score-card" aria-live="polite">
          <div className="big-label">AUROC</div>
          <div className="big-number">{aTxt}</div>
          <div className="scale">0.5 = coin flip, 1.0 = perfect</div>
          <p className="verdict">{Number.isNaN(view.a) ? "" : verdict(view.a, hard)}</p>
          <p className="small">
            Paper, averaged over all three models: <strong>{paper.toFixed(3)}</strong> for {ROUTER_NAMES[router]}, {MODE_NAMES[mode].toLowerCase()}, {hard ? "hard" : "regular"} questions.
          </p>
        </div>
      </div>
    </section>
  );
}

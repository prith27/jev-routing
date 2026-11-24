import { useState } from "react";
import { RIGHT_COLOR, WRONG_COLOR } from "../constants";
import { auroc } from "../stats";
import { ThresholdSlider } from "./Controls";

// Table 1 of the paper: two right (R) and two wrong (W) answers per router.
const TOYS = [
  { name: "A. Flat", scores: [0.5, 0.5, 0.5, 0.5], calibrated: "Yes", note: "Honest numbers, no ranking. Useless." },
  { name: "B. Overconfident", scores: [0.99, 0.98, 0.95, 0.94], calibrated: "No", note: "Perfect ranking, wrong numbers. Works only if you tune the line to 0.965." },
  { name: "C. Good", scores: [0.95, 0.9, 0.2, 0.3], calibrated: "Roughly", note: "Perfect ranking, honest numbers. Works at 0.5." },
];
const RIGHT = [1, 1, 0, 0];

function Line({ scores, tau }: { scores: number[]; tau: number }) {
  const W = 360;
  const H = 100;
  const x = (v: number) => 16 + v * (W - 32);
  // spread identical scores vertically so every dot stays visible
  const ys = scores.map((s, i) => 58 - scores.slice(0, i).filter((t) => Math.abs(t - s) < 0.03).length * 16);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="toy-line" role="img"
      aria-label={`Scores: right answers ${scores[0]} and ${scores[1]}, wrong answers ${scores[2]} and ${scores[3]}; threshold ${tau.toFixed(2)}.`}>
      <line x1={x(0)} x2={x(1)} y1={70} y2={70} stroke="#888" strokeWidth={2} />
      {[0, 0.5, 1].map((t) => (
        <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={65} y2={75} stroke="#888" />
          <text x={x(t)} y={94} textAnchor={t === 0 ? "start" : t === 1 ? "end" : "middle"} fontSize={15} fill="#333">{t}</text>
        </g>
      ))}
      <line x1={x(tau)} x2={x(tau)} y1={2} y2={78} stroke="#111" strokeWidth={2.5} strokeDasharray="5 3" />
      {scores.map((s, i) =>
        RIGHT[i] ? (
          <circle key={i} cx={x(s)} cy={ys[i]} r={9} fill={RIGHT_COLOR} stroke="#fff" strokeWidth={1.5} />
        ) : (
          <g key={i} transform={`translate(${x(s)} ${ys[i]})`} stroke={WRONG_COLOR} strokeWidth={4} strokeLinecap="round">
            <line x1={-8} y1={-8} x2={8} y2={8} />
            <line x1={-8} y1={8} x2={8} y2={-8} />
          </g>
        ),
      )}
    </svg>
  );
}

export function Toy() {
  const [tau, setTau] = useState(0.5);
  return (
    <section id="idea" className="section" aria-labelledby="idea-h">
      <h2 id="idea-h">3. Two kinds of confidence</h2>
      <p className="lede">
        <strong>Ranking</strong>: are right answers scored above wrong ones? <strong>Calibration</strong>: does 0.8 mean right 80% of the time?
        Ranking is what a router needs. On hard questions, that is what goes missing.
      </p>
      <div className="legend" aria-hidden="true">
        <span><span className="toy-key right" /> Right answer</span>
        <span><span className="toy-key wrong">{"\u2717"}</span> Wrong answer</span>
        <span className="legend-note">At or above the line ships, below moves up</span>
      </div>
      <ThresholdSlider id="tau-toy" value={tau} onChange={setTau} />
      <div className="toy-grid">
        {TOYS.map((t) => {
          const shippedBad = t.scores.filter((s, i) => !RIGHT[i] && s >= tau).length;
          const wasted = t.scores.filter((s, i) => RIGHT[i] && s < tau).length;
          return (
            <article key={t.name} className="toy-card">
              <h3>{t.name}</h3>
              <Line scores={t.scores} tau={tau} />
              <dl className="toy-stats">
                <div><dt>Bad answers shipped</dt><dd className={shippedBad ? "bad" : "good"}>{shippedBad}</dd></div>
                <div><dt>Wasted escalations</dt><dd className={wasted ? "bad" : "good"}>{wasted}</dd></div>
                <div><dt>Ranking (AUROC)</dt><dd>{auroc(t.scores, RIGHT).toFixed(1)}</dd></div>
                <div><dt>Calibrated?</dt><dd>{t.calibrated}</dd></div>
              </dl>
              <p className="small">{t.note}</p>
            </article>
          );
        })}
      </div>
      <p className="small">Made-up example (Table 1 of the paper), not a result.</p>
    </section>
  );
}

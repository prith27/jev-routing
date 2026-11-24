import { useMemo, useState } from "react";
import { Bar, BarChart, ResponsiveContainer, XAxis, YAxis } from "recharts";
import type { DemoData, Mode, RouterId } from "../data";
import { MODE_HELP, MODE_NAMES, RIGHT_COLOR, ROUTER_COLORS, ROUTER_NAMES, WRONG_COLOR } from "../constants";
import { auroc, histogram } from "../stats";
import { Segmented } from "./Controls";

const BINS = 20;

function Coin() {
  return (
    <svg className="coin" viewBox="0 0 40 40" aria-hidden="true">
      <circle cx="20" cy="20" r="17" fill="#f2c94c" stroke="#a87f00" strokeWidth="3" />
      <text x="20" y="26" textAnchor="middle" fontSize="16" fontWeight="800" fill="#6b5200">?</text>
    </svg>
  );
}

function Panel(props: { data: DemoData; router: RouterId; mode: Mode; rung: number; hard: boolean }) {
  const { data, router, mode, rung, hard } = props;
  const v = useMemo(() => {
    const p: number[] = [];
    const y: number[] = [];
    data.queries.forEach((q, i) => {
      if (q.hard !== hard) return;
      p.push(data.scores[router][mode][i][rung]);
      y.push(q.correct[rung]);
    });
    const right = p.filter((_, i) => y[i] === 1);
    const wrong = p.filter((_, i) => y[i] === 0);
    const hr = histogram(right, BINS);
    const hw = histogram(wrong, BINS);
    return {
      a: auroc(p, y),
      nRight: right.length,
      nWrong: wrong.length,
      bins: hr.map((_, b) => ({ bin: ((b + 0.5) / BINS).toFixed(3), right: 100 * hr[b], wrong: 100 * hw[b] })),
    };
  }, [data, router, mode, rung, hard]);

  const a = v.a;
  const tells = a >= 0.6;
  const id = hard ? "hard" : "reg";
  return (
    <figure className={hard ? "panel hard" : "panel"}>
      <figcaption className="panel-title">{hard ? "Hard questions" : "Regular questions"}</figcaption>
      <div className="panel-score">
        <span className="panel-num">{Number.isNaN(a) ? "n/a" : a.toFixed(2)}</span>
        <span className={tells ? "panel-verdict good" : "panel-verdict bad"}>
          {tells ? <span className="verdict-icon" aria-hidden="true">{"✓"}</span> : <Coin />}
          {tells ? "It can tell" : "Coin flip"}
        </span>
      </div>
      <div className="mini-chart" role="img"
        aria-label={`${hard ? "Hard" : "Regular"} questions: scores for ${v.nRight} right and ${v.nWrong} wrong answers. AUROC ${a.toFixed(2)}.`}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={v.bins} barGap="-100%" barCategoryGap={1} margin={{ top: 4, right: 4, bottom: 0, left: 4 }}>
            <defs>
              <pattern id={`hatch-${id}`} patternUnits="userSpaceOnUse" width="7" height="7" patternTransform="rotate(45)">
                <rect width="7" height="7" fill={WRONG_COLOR} fillOpacity="0.15" />
                <line x1="0" y1="0" x2="0" y2="7" stroke={WRONG_COLOR} strokeWidth="3" />
              </pattern>
            </defs>
            <XAxis dataKey="bin" ticks={["0.025", "0.525", "0.975"]} tickFormatter={(t: string) => (Number(t) < 0.1 ? "0" : Number(t) > 0.9 ? "1" : "0.5")}
              tick={{ fontSize: 15, fill: "#333" }} tickLine={false} axisLine={{ stroke: "#999" }} />
            <YAxis hide />
            <Bar dataKey="wrong" fill={`url(#hatch-${id})`} stroke={WRONG_COLOR} strokeWidth={1.2} isAnimationActive={false} />
            <Bar dataKey="right" fill={RIGHT_COLOR} fillOpacity={0.55} stroke={RIGHT_COLOR} strokeWidth={1.2} isAnimationActive={false} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="axis-note"><span>surely wrong</span><span>router's score</span><span>surely right</span></div>
      {v.nRight < 30 && <p className="small">Only {v.nRight} right answers on this model; check the paper average below too.</p>}
    </figure>
  );
}

export function CanTell({ data }: { data: DemoData }) {
  const [router, setRouter] = useState<RouterId>("jev");
  const [mode, setMode] = useState<Mode>("qo");
  const [rung, setRung] = useState(1);
  const pw = data.paperWithinRung[router][mode];

  return (
    <section id="tell" className="section" aria-labelledby="tell-h">
      <h2 id="tell-h">2. Can the router tell right from wrong?</h2>
      <p className="lede">
        Green: answers that were right. Red: answers that were wrong. A good router pushes green to the right and red to the left.
      </p>

      <div className="controls">
        <Segmented label="Router" value={router} onChange={setRouter}
          options={data.routers.map((r) => ({ value: r, label: ROUTER_NAMES[r], color: ROUTER_COLORS[r] }))} />
      </div>

      <div className="legend" aria-hidden="true">
        <span><span className="key key-right" /> Right answers</span>
        <span><span className="key key-wrong" /> Wrong answers</span>
        <span className="legend-note">Number = AUROC (0.5 coin flip, 1.0 perfect)</span>
      </div>

      <div className="panels">
        <Panel data={data} router={router} mode={mode} rung={rung} hard={false} />
        <Panel data={data} router={router} mode={mode} rung={rung} hard={true} />
      </div>

      <p className="small paper-avg">
        Paper, averaged over all three models ({MODE_NAMES[mode].toLowerCase()}): {ROUTER_NAMES[router]} scores {pw.regular.toFixed(2)} on regular and {pw.hard.toFixed(2)} on hard questions.
      </p>

      <details className="more">
        <summary>More options</summary>
        <div className="controls">
          <Segmented label="Router sees" value={mode} onChange={setMode}
            options={[{ value: "qo", label: MODE_NAMES.qo }, { value: "qa", label: MODE_NAMES.qa }]} />
          <Segmented label="Model being judged" value={rung} onChange={setRung}
            options={data.models.map((m, k) => ({ value: k, label: m }))} />
        </div>
        <p className="small">
          {MODE_HELP[mode]}
        </p>
      </details>
    </section>
  );
}

import { useMemo, useState } from "react";
import type { DemoData, Mode } from "../data";
import { MODE_HELP, MODE_NAMES, ROUTER_COLORS, ROUTER_NAMES } from "../constants";
import { formatUsd, runCascade } from "../stats";
import { OutcomeBadge, Segmented, ThresholdSlider } from "./Controls";

const PREVIEW = 280;

export function Climb({ data }: { data: DemoData }) {
  const curated = useMemo(() => data.curated.map((id) => data.queries.findIndex((q) => q.id === id)).filter((i) => i >= 0), [data]);
  const [qi, setQi] = useState(curated[0]);
  const [tau, setTau] = useState(0.5);
  const [mode, setMode] = useState<Mode>("qo");
  const [open, setOpen] = useState(false);
  const q = data.queries[qi];
  const K = data.models.length;
  const text = q.text ?? "";
  const long = text.length > PREVIEW;

  const rows = data.routers.map((r) => {
    const res = runCascade(data.scores[r][mode][qi], data.routerCost[r][mode][qi], q.correct, q.cost, tau, mode);
    return { key: r, name: ROUTER_NAMES[r], color: ROUTER_COLORS[r], ...res };
  });
  const bestSingle = { stop: K - 1, right: q.correct[K - 1] === 1, cost: q.cost[K - 1] };
  const firstRight = q.correct.findIndex((c) => c === 1);
  const oStop = firstRight >= 0 ? firstRight : K - 1;
  const oracle = {
    stop: oStop,
    right: q.correct[oStop] === 1,
    cost: mode === "qo" ? q.cost[oStop] : q.cost.slice(0, oStop + 1).reduce((a, b) => a + b, 0),
  };

  const label = (i: number) => {
    const x = data.queries[i];
    const t = (x.text ?? "").replace(/\s+/g, " ");
    return `${x.hard ? "Hard" : "Regular"} (${x.ds}): ${t.length > 60 ? t.slice(0, 57) + "..." : t}`;
  };

  return (
    <section id="climb" className="section" aria-labelledby="climb-h">
      <h2 id="climb-h">2. Watch a question climb</h2>
      <p className="lede">
        A cascade tries the cheapest model first. If the router's score clears the threshold, it ships that answer; otherwise
        it moves up a rung. The top model always answers.
      </p>

      <div className="controls">
        <div className="control">
          <label className="control-label" htmlFor="q-pick">Question</label>
          <select id="q-pick" value={qi} onChange={(e) => { setQi(Number(e.target.value)); setOpen(false); }}>
            {curated.map((i) => <option key={i} value={i}>{label(i)}</option>)}
          </select>
        </div>
      </div>

      <blockquote className="question">
        <div className="q-meta">
          <span className={q.hard ? "tag hard" : "tag"}>{q.hard ? "Hard" : "Regular"}</span>
          <span className="tag plain">{q.ds}</span>
          {q.hard && <span className="tag plain">{q.solv ? "some model on the ladder gets it right" : "no model on the ladder gets it right"}</span>}
        </div>
        <p className="q-text">{long && !open ? text.slice(0, PREVIEW) + "..." : text}</p>
        {long && (
          <button type="button" className="link-btn" onClick={() => setOpen(!open)} aria-expanded={open}>
            {open ? "Show less" : "Show more"}
          </button>
        )}
      </blockquote>

      <div className="controls">
        <Segmented label="Router sees" value={mode} onChange={setMode}
          options={[{ value: "qo", label: MODE_NAMES.qo }, { value: "qa", label: MODE_NAMES.qa }]} />
        <ThresholdSlider id="tau-climb" value={tau} onChange={setTau} />
      </div>
      <p className="help">{MODE_HELP[mode]}</p>

      <div className="climb-grid">
        <ol className="ladder" aria-label="The three models, most expensive at the top">
          {[...data.models.keys()].reverse().map((k) => (
            <li key={k} className="rung-card">
              <div className="rung-head">
                <div>
                  <div className="rung-name">{k + 1}. {data.models[k]}</div>
                  <div className="small">{formatUsd(q.cost[k])} for this question{k === K - 1 ? ", always answers if reached" : ""}</div>
                </div>
                <OutcomeBadge right={q.correct[k] === 1} />
              </div>
              {k < K - 1 ? (
                <ul className="score-bars" aria-label={`Router scores for ${data.models[k]}`}>
                  {data.routers.map((r) => {
                    const p = data.scores[r][mode][qi][k];
                    const pass = p >= tau;
                    return (
                      <li key={r} className="score-row">
                        <span className="sr-name">{ROUTER_NAMES[r]}</span>
                        <span className="bar-track">
                          <span className="bar-fill" style={{ width: `${p * 100}%`, background: ROUTER_COLORS[r] }} />
                          <span className="tau-mark" style={{ left: `${tau * 100}%` }} aria-hidden="true" />
                        </span>
                        <span className="sr-val">{p.toFixed(2)} {pass ? "accept" : "pass up"}</span>
                      </li>
                    );
                  })}
                </ul>
              ) : (
                <p className="small">Top rung: not scored, it always accepts.</p>
              )}
            </li>
          ))}
        </ol>

        <div className="results">
          <table>
            <caption>Where each router stops at threshold {tau.toFixed(2)} ({MODE_NAMES[mode].toLowerCase()})</caption>
            <thead>
              <tr><th scope="col">Router</th><th scope="col">Stops at</th><th scope="col">Shipped answer</th><th scope="col">Total cost</th></tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.key}>
                  <th scope="row"><span className="dot" style={{ background: r.color }} aria-hidden="true" />{r.name}</th>
                  <td>{r.stop + 1}. {data.models[r.stop]}</td>
                  <td><OutcomeBadge right={r.right} prefix="" /></td>
                  <td>{formatUsd(r.cost)}</td>
                </tr>
              ))}
              <tr className="ref">
                <th scope="row">Best Single (always the top model)</th>
                <td>{K}. {data.models[K - 1]}</td>
                <td><OutcomeBadge right={bestSingle.right} prefix="" /></td>
                <td>{formatUsd(bestSingle.cost)}</td>
              </tr>
              <tr className="ref">
                <th scope="row">Oracle (cheapest right model)</th>
                <td>{oracle.stop + 1}. {data.models[oracle.stop]}</td>
                <td><OutcomeBadge right={oracle.right} prefix="" /></td>
                <td>{formatUsd(oracle.cost)}</td>
              </tr>
            </tbody>
          </table>
          <p className="small">
            Cost rules from the paper. Query only: the accepted model plus the router's fee for each rung it scored.
            Query + answer: every model run up to the accepted one, plus the router's fees.
          </p>
        </div>
      </div>
    </section>
  );
}

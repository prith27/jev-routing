import { useEffect, useMemo, useState } from "react";
import type { DemoData, Mode, RouterId } from "../data";
import { MODE_HELP, MODE_NAMES, ROUTER_COLORS, ROUTER_NAMES } from "../constants";
import { formatUsd, runCascade } from "../stats";
import { OutcomeBadge, Segmented, ThresholdSlider } from "./Controls";

const STEP_MS = 1100;
const reduceMotion = () => typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

/** Three stacked squares (top model on top) showing where a router stopped and whether that answer was right. */
function MiniLadder({ stop, right, K }: { stop: number; right: boolean; K: number }) {
  return (
    <span className="mini-ladder" aria-hidden="true">
      {[...Array(K).keys()].reverse().map((k) => (
        <span key={k} className={k === stop ? (right ? "mini on right" : "mini on wrong") : k < stop ? "mini passed" : "mini"}>
          {k === stop ? (right ? "✓" : "✗") : k < stop ? "↑" : ""}
        </span>
      ))}
    </span>
  );
}

export function Climb({ data }: { data: DemoData }) {
  const curated = useMemo(() => data.curated.map((id) => data.queries.findIndex((q) => q.id === id)).filter((i) => i >= 0), [data]);
  const [qi, setQi] = useState(curated[0]);
  const [router, setRouter] = useState<RouterId>("jev");
  const [tau, setTau] = useState(0.5);
  const [mode, setMode] = useState<Mode>("qo");
  const [step, setStep] = useState(0);
  const [run, setRun] = useState(0);
  const [open, setOpen] = useState(false);

  const q = data.queries[qi];
  const K = data.models.length;
  const res = runCascade(data.scores[router][mode][qi], data.routerCost[router][mode][qi], q.correct, q.cost, tau, mode);

  // animate the question climbing one rung at a time until the router accepts
  useEffect(() => {
    if (reduceMotion()) {
      setStep(res.stop);
      return;
    }
    setStep(0);
    let s = 0;
    const id = window.setInterval(() => {
      s += 1;
      if (s > res.stop) window.clearInterval(id);
      else setStep(s);
    }, STEP_MS);
    return () => window.clearInterval(id);
  }, [qi, router, tau, mode, run, res.stop]);

  const done = step >= res.stop;
  const best = { stop: K - 1, right: q.correct[K - 1] === 1, cost: q.cost[K - 1] };
  const firstRight = q.correct.findIndex((c) => c === 1);
  const oStop = firstRight >= 0 ? firstRight : K - 1;
  const oracle = { stop: oStop, right: q.correct[oStop] === 1, cost: mode === "qo" ? q.cost[oStop] : q.cost.slice(0, oStop + 1).reduce((a, b) => a + b, 0) };
  const others = data.routers.map((r) => ({ r, ...runCascade(data.scores[r][mode][qi], data.routerCost[r][mode][qi], q.correct, q.cost, tau, mode) }));

  const text = (q.text ?? "").trim();
  const long = text.length > 220;
  const label = (i: number) => {
    const x = data.queries[i];
    const t = (x.text ?? "").replace(/\s+/g, " ");
    return `${x.hard ? "Hard" : "Regular"}: ${t.length > 58 ? t.slice(0, 55) + "..." : t}`;
  };

  return (
    <section id="how" className="section" aria-labelledby="how-h">
      <h2 id="how-h">1. How a cascade works</h2>
      <p className="lede">Try the cheap model first. Move up only if the router doubts the answer.</p>

      <div className="controls">
        <div className="control grow">
          <label className="control-label" htmlFor="q-pick">Question</label>
          <select id="q-pick" value={qi} onChange={(e) => { setQi(Number(e.target.value)); setOpen(false); }}>
            {curated.map((i) => <option key={i} value={i}>{label(i)}</option>)}
          </select>
        </div>
        <Segmented label="Router" value={router} onChange={setRouter}
          options={data.routers.map((r) => ({ value: r, label: ROUTER_NAMES[r], color: ROUTER_COLORS[r] }))} />
      </div>

      <div className="question">
        <span className={q.hard ? "tag hard" : "tag"}>{q.hard ? "Hard" : "Regular"}</span>
        <p className="q-text">{long && !open ? text.slice(0, 220) + "..." : text}</p>
        {long && (
          <button type="button" className="link-btn" onClick={() => setOpen(!open)} aria-expanded={open}>{open ? "Show less" : "Show more"}</button>
        )}
      </div>

      <div className="flow">
        <ol className="flow-ladder" aria-label={`${ROUTER_NAMES[router]} on this question: stops at ${data.models[res.stop]}, answer ${res.right ? "right" : "wrong"}`}>
          {[...Array(K).keys()].reverse().map((k) => {
            const p = data.scores[router][mode][qi][k];
            const reached = k <= step;
            const current = k === step;
            const isTop = k === K - 1;
            const accepts = isTop || p >= tau;
            return (
              <li key={k} className={`flow-rung${reached ? " reached" : ""}${current ? " current" : ""}`}>
                <div className="rung-id">
                  <span className="rung-step">{k === 0 ? "Cheap" : k === K - 1 ? "Top" : "Mid"}</span>
                  <span className="rung-model">{data.models[k]}</span>
                  <span className="rung-cost">{formatUsd(q.cost[k])}</span>
                </div>
                <div className="rung-gauge">
                  {isTop ? (
                    <span className="gauge-note">{reached ? "Last stop: always answers" : ""}</span>
                  ) : (
                    <span className="gauge" aria-hidden="true">
                      <span className="gauge-fill" style={{ width: reached ? `${p * 100}%` : "0%", background: ROUTER_COLORS[router] }} />
                      <span className="gauge-tau" style={{ left: `${tau * 100}%` }} />
                    </span>
                  )}
                  {!isTop && reached && <span className="gauge-val">{p.toFixed(2)}</span>}
                </div>
                <div className="rung-out">
                  {reached && (accepts && current ? (
                    <span className={q.correct[k] ? "stamp right" : "stamp wrong"}>{q.correct[k] ? "✓ Ship: right" : "✗ Ship: wrong"}</span>
                  ) : !accepts ? (
                    <span className="stamp up">{"↑"} Move up</span>
                  ) : null)}
                </div>
              </li>
            );
          })}
        </ol>

        <div className={done ? "flow-result show" : "flow-result"} aria-live="polite">
          {done && (
            <>
              <div className="result-big">
                <span className={res.right ? "result-icon right" : "result-icon wrong"} aria-hidden="true">{res.right ? "✓" : "✗"}</span>
                <div>
                  <div className="result-line">{res.right ? "Right answer" : "Wrong answer"} from {data.models[res.stop]}</div>
                  <div className="result-cost">{formatUsd(res.cost)} <span className="vs">vs {formatUsd(best.cost)} for always using the top model</span></div>
                </div>
              </div>
              <button type="button" className="replay" onClick={() => setRun(run + 1)}>{"↻"} Replay</button>
            </>
          )}
        </div>
      </div>

      <div className="controls">
        <ThresholdSlider id="tau-climb" value={tau} onChange={setTau} />
      </div>

      <h3 className="strip-h">Every router on this question</h3>
      <ul className="strip">
        {others.map((o) => (
          <li key={o.r} className={o.r === router ? "strip-item sel" : "strip-item"}>
            <MiniLadder stop={o.stop} right={o.right} K={K} />
            <span className="strip-name"><span className="dot" style={{ background: ROUTER_COLORS[o.r] }} aria-hidden="true" />{ROUTER_NAMES[o.r]}</span>
            <span className="strip-meta"><OutcomeBadge right={o.right} prefix="" /> {formatUsd(o.cost)}</span>
          </li>
        ))}
        <li className="strip-item ref">
          <MiniLadder stop={best.stop} right={best.right} K={K} />
          <span className="strip-name">Always top model</span>
          <span className="strip-meta"><OutcomeBadge right={best.right} prefix="" /> {formatUsd(best.cost)}</span>
        </li>
        <li className="strip-item ref">
          <MiniLadder stop={oracle.stop} right={oracle.right} K={K} />
          <span className="strip-name">Perfect router</span>
          <span className="strip-meta"><OutcomeBadge right={oracle.right} prefix="" /> {formatUsd(oracle.cost)}</span>
        </li>
      </ul>

      <details className="more">
        <summary>More options</summary>
        <Segmented label="Router sees" value={mode} onChange={setMode}
          options={[{ value: "qo", label: MODE_NAMES.qo }, { value: "qa", label: MODE_NAMES.qa }]} />
        <p className="small">{MODE_HELP[mode]} Costs follow the paper: query only pays for the accepted model; query + answer pays for every model run. Router fees are included.</p>
      </details>
    </section>
  );
}

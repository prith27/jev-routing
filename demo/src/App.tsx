import { useEffect, useState } from "react";
import { loadData, type DemoData } from "./data";
import { PAPER_URL, REPO_URL } from "./constants";
import { CanTell } from "./components/CanTell";
import { Climb } from "./components/Climb";
import { Toy } from "./components/Toy";

export default function App() {
  const [data, setData] = useState<DemoData | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    loadData().then(setData).catch((e: Error) => setErr(e.message));
  }, []);

  return (
    <>
      <a className="skip" href="#main">Skip to content</a>
      <header className="site-header">
        <div className="wrap">
          <p className="kicker">Paper demo</p>
          <h1>Jev as a Routing Signal: Calibration vs. Discrimination in Cascade Routing on Hard Queries</h1>
          <p className="authors">Prithvi Seshadri and Keshav Balaji, University of Pennsylvania</p>
          <p className="summary">On hard questions, general AI confidence is a coin flip, calibrated or not.</p>
        </div>
      </header>
      <nav className="topnav" aria-label="Sections">
        <div className="wrap">
          <a href="#tell">Can the router tell?</a>
          <a href="#climb">Watch a question climb</a>
          <a href="#idea">The idea in 30 seconds</a>
        </div>
      </nav>
      <main id="main" className="wrap">
        {err && <p role="alert" className="error">Could not load the data: {err}</p>}
        {!data && !err && <p className="loading">Loading the test-set scores...</p>}
        {data && (
          <>
            <CanTell data={data} />
            <Climb data={data} />
          </>
        )}
        <Toy />
      </main>
      <footer className="site-footer">
        <div className="wrap">
          <p>All numbers from the test split ({data?.nTest ?? 602} queries), L3 ladder.</p>
          <p>
            <a href={PAPER_URL}>Read the paper (PDF)</a>
            <span aria-hidden="true"> · </span>
            <a href={REPO_URL}>Code on GitHub</a>
          </p>
        </div>
      </footer>
    </>
  );
}

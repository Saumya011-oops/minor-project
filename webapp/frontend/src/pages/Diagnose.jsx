import React, { useEffect, useRef, useState } from "react";
import { api, pretty } from "../api.js";
import { Leaf } from "../App.jsx";

export const bandTone = { None: "ok", Trace: "ok", Low: "ok", Moderate: "warn", High: "bad", Severe: "bad" };
const urgTone = { none: "ok", low: "ok", medium: "warn", high: "bad", urgent: "bad", unknown: "warn" };
const urgText = { none: "No action needed", low: "Low urgency", medium: "Act this week", high: "Act soon", urgent: "Act today", unknown: "Not sure yet" };

export default function Diagnose() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [over, setOver] = useState(false);
  const pick = useRef();
  const cam = useRef();

  useEffect(() => () => preview && URL.revokeObjectURL(preview), [preview]);

  async function analyse(f) {
    if (!f) return;
    setError(""); setResult(null); setBusy(true);
    setFile(f); setPreview(URL.createObjectURL(f));
    try { setResult(await api.predict(f)); }
    catch (e) { setError(e.message === "Failed to fetch" ? "Cannot reach the analysis server. Is the backend running on port 8000?" : e.message); }
    finally { setBusy(false); }
  }
  const reset = () => { setFile(null); setPreview(null); setResult(null); setError(""); };

  if (result) return <Result r={result} preview={preview} file={file} onAgain={reset} />;

  return (
    <>
      <div className="page-head">
        <p className="mono">Tomato · 10 conditions</p>
        <h1>Read the leaf before the whole row goes.</h1>
        <p>Photograph one leaf, close up. You get the likely condition, how much of the leaf is affected, and what to do next.</p>
      </div>

      {busy ? (
        <div className="card loading" role="status">
          <Leaf className="leafspin" />
          <p style={{ marginTop: 12 }}>Examining the leaf…</p>
        </div>
      ) : (
        <div
          className={"drop" + (over ? " over" : "")}
          onDragOver={(e) => { e.preventDefault(); setOver(true); }}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => { e.preventDefault(); setOver(false); analyse(e.dataTransfer.files[0]); }}
          onClick={() => pick.current.click()}
          role="button" tabIndex={0}
          onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && pick.current.click()}
        >
          <Leaf />
          <h2>Drop a leaf photo here</h2>
          <p>JPG, PNG or WebP, up to 25 MB</p>
          <div className="row">
            <button className="btn" onClick={(e) => { e.stopPropagation(); pick.current.click(); }}>Choose a photo</button>
            <button className="btn ghost" onClick={(e) => { e.stopPropagation(); cam.current.click(); }}>Use camera</button>
          </div>
          <input ref={pick} type="file" accept="image/*" hidden onChange={(e) => analyse(e.target.files[0])} />
          <input ref={cam} type="file" accept="image/*" capture="environment" hidden onChange={(e) => analyse(e.target.files[0])} />
        </div>
      )}
      {error && <div className="err" role="alert">{error}</div>}

      <div className="how">
        <div><b>01 / FRAME</b><p>One leaf fills most of the frame, in daylight, in focus.</p></div>
        <div><b>02 / READ</b><p>Two deep networks (DINOv2 and ConvNeXt) name the condition; SAM 2 finds the leaf and a U-Net marks every lesion.</p></div>
        <div><b>03 / ACT</b><p>Get a plan sized to how bad it is, and correct us if we're wrong so the photo can be used for future training.</p></div>
      </div>
    </>
  );
}

function Result({ r, preview, onAgain }) {
  const [view, setView] = useState("photo");
  const [fb, setFb] = useState(null);
  const [classes, setClasses] = useState([]);
  const [saved, setSaved] = useState(false);
  const [metrics, setMetrics] = useState(null);
  useEffect(() => {
    api.diseases().then(setClasses).catch(() => {});
    api.model().then((m) => setMetrics(m.metrics)).catch(() => {});
  }, []);
  const adv = r.advice;
  const fmt = (x) => (x == null ? "–" : (x * 100).toFixed(1) + "%");

  const top = r.top[0];
  const sev = r.severity;
  const pct = Math.round(top.confidence * 100);
  const tone = bandTone[sev.band] || "ok";

  async function send(label) {
    setFb(label);
    try { await api.feedback(r.id, label); setSaved(true); } catch { setSaved(false); }
  }

  return (
    <div className="plate">
      <figure className="specimen">
        <div className="toggle">
          <button aria-pressed={view === "photo"} onClick={() => setView("photo")}>Photo</button>
          <button aria-pressed={view === "lesion"} onClick={() => setView("lesion")}>{r.healthy ? "Leaf map" : "Damage map"}</button>
        </div>
        <div className="imgs">
          <img src={view === "photo" ? preview : sev.overlay} alt={view === "photo" ? "Uploaded leaf" : "Leaf outlined in yellow, damaged area in red"} />
        </div>
        <figcaption>
          <span>Specimen № {r.id.slice(0, 6)}</span>
          <span>Solanum lycopersicum</span>
        </figcaption>
      </figure>

      <div className="verdict">
        <p className="mono">
          {r.low_confidence ? "Best guess · low confidence" : r.info.kind === "None" ? "Finding" : r.info.kind + " · finding"}
        </p>
        <h2>{r.low_confidence ? `Possibly ${r.info.common.toLowerCase()}` : r.info.common}</h2>
        {r.info.latin && !r.low_confidence && <p className="latin">{r.info.latin}</p>}

        <div className="meter">
          <div className="lab"><span className="mono">Model confidence</span><span className="val">{pct}%</span></div>
          <div className="ruler" role="meter" aria-valuenow={pct} aria-valuemin="0" aria-valuemax="100" aria-label="Model confidence">
            <i className={r.low_confidence ? "warn" : ""} style={{ width: pct + "%" }} />
          </div>
        </div>

        {!r.healthy && !r.not_leaf && (
          <div className="meter">
            <div className="lab">
              <span className="mono">Leaf area affected</span>
              <span className="val">{sev.percent}% <span className={"tag " + tone} style={{ verticalAlign: "middle" }}>{sev.band}</span></span>
            </div>
            <div className="ruler" role="meter" aria-valuenow={sev.percent} aria-valuemin="0" aria-valuemax="100" aria-label="Leaf area affected">
              <i className={tone === "bad" ? "bad" : tone === "warn" ? "warn" : ""} style={{ width: Math.min(100, sev.percent) + "%" }} />
            </div>
            <div className="ruler-scale mono"><span>Trace &lt;1</span><span>Low &lt;10</span><span>Mod. &lt;25</span><span>High &lt;50</span><span>Severe</span></div>
            <p style={{ fontSize: 12, color: "var(--ink-3)", marginTop: 6 }}>
              Diseased area ÷ leaf area. Open the damage map to see what was measured (leaf outlined in yellow, lesions in red).
            </p>
          </div>
        )}

        {r.warnings.map((w, i) => <div className="notice" key={i}>{w}</div>)}

        {r.low_confidence ? null : (
          <>
            <div className="sec">
              <h3>What we measured</h3>
              <div className="alts">
                <div className="alt"><span>Leaves found</span><span className="mono">{sev.leaves}</span></div>
                {!r.healthy && <div className="alt"><span>Lesion spots</span><span className="mono">{sev.spots}</span></div>}
                <div className="alt"><span>Leaf share of photo</span><span className="mono">{Math.round(sev.leaf_area_frac * 100)}%</span></div>
                <div className="alt"><span>Diseased leaf area</span><span className="mono">{sev.percent}%</span></div>
              </div>
            </div>
            <div className="sec">
              <h3>What it looks like</h3>
              <p style={{ color: "var(--ink-2)" }}>{r.info.symptoms}</p>
            </div>
          </>
        )}

        {adv && (
          <div className="sec">
            <h3>What to do <span className={"tag " + (urgTone[adv.urgency] || "ok")} style={{ verticalAlign: "middle", marginLeft: 6 }}>{urgText[adv.urgency] || adv.urgency}</span></h3>
            <p style={{ color: "var(--ink-2)", marginBottom: 6 }}>{adv.summary}</p>
            {adv.could_also_be && (
              <div className="notice">Could also be <b>{adv.could_also_be.common}</b> ({Math.round(adv.could_also_be.confidence * 100)}%). {adv.could_also_be.tip}</div>
            )}
            <ol style={{ paddingLeft: 20, color: "var(--ink-2)" }}>{adv.steps.map((a, i) => <li key={i} style={{ margin: "4px 0" }}>{a}</li>)}</ol>
            {adv.recheck_days && <p className="mono" style={{ fontSize: 12, marginTop: 8 }}>Re-check this plant in {adv.recheck_days} day{adv.recheck_days > 1 ? "s" : ""}.</p>}
          </div>
        )}

        <div className="sec">
          <h3>Also considered</h3>
          <div className="alts">
            {r.alternatives.map((a) => (
              <div className="alt" key={a.label}><span>{a.common}</span><span className="mono">{Math.round(a.confidence * 100)}%</span></div>
            ))}
          </div>
        </div>

        <div className="feedback">
          <p style={{ fontSize: 14, marginBottom: 8 }}>
            {saved ? "Thanks. Saved to the field set for future training." : "Is this wrong? Tell us what it really is:"}
          </p>
          {!saved && (
            <select value={fb || ""} onChange={(e) => send(e.target.value)} aria-label="Correct condition">
              <option value="" disabled>Choose the real condition…</option>
              {classes.map((c) => <option key={c.label} value={c.label}>{c.common}</option>)}
            </select>
          )}
        </div>

        <div style={{ marginTop: 22, display: "flex", gap: 10, flexWrap: "wrap" }}>
          <button className="btn" onClick={onAgain}>Scan another leaf</button>
          <button className="btn ghost" onClick={() => (location.hash = "journal")}>Open journal</button>
        </div>
        <p className="disclaimer">
          An automated estimate. Tested accuracy: {fmt(metrics?.classifier?.lab)} on clean studio photos and {fmt(metrics?.classifier?.field_mean)} on real field photos from three datasets, so use it as a prompt to look closer.
        </p>
      </div>
    </div>
  );
}

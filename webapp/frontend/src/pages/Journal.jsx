import React, { useEffect, useState } from "react";
import { api, pretty } from "../api.js";

const tone = { None: "ok", Trace: "ok", Low: "ok", Moderate: "warn", High: "bad", Severe: "bad" };

export default function Journal({ go }) {
  const [items, setItems] = useState(null);
  const [stats, setStats] = useState(null);
  const [err, setErr] = useState("");

  const load = () =>
    Promise.all([api.history(), api.stats()])
      .then(([h, s]) => { setItems(h); setStats(s); })
      .catch(() => setErr("Cannot reach the server."));
  useEffect(() => { load(); }, []);

  async function remove(id) {
    await api.remove(id);
    load();
  }

  return (
    <>
      <div className="page-head">
        <p className="mono">Field journal</p>
        <h1>Every leaf you've checked.</h1>
        <p>Corrected labels are copied into the field set, the same folder the training pipeline reads.</p>
      </div>
      {err && <div className="err">{err}</div>}
      {stats && (
        <div className="stats">
          <div className="card stat"><span className="mono">Scans</span><b>{stats.total}</b></div>
          <div className="card stat"><span className="mono">Low confidence</span><b>{stats.low_confidence}</b></div>
          <div className="card stat"><span className="mono">Corrections</span><b>{stats.feedback}</b></div>
          <div className="card stat"><span className="mono">Field images saved</span><b>{stats.field_images}</b></div>
        </div>
      )}
      {items && items.length === 0 && (
        <div className="card empty">
          <p>No scans yet.</p>
          <button className="btn" style={{ marginTop: 14 }} onClick={() => go("diagnose")}>Scan your first leaf</button>
        </div>
      )}
      <div className="grid">
        {(items || []).map((it) => (
          <article className="card entry" key={it.id}>
            <img src={it.image_url} alt="" loading="lazy" />
            <h3>{pretty(it.feedback_label || it.label)}</h3>
            <p className="mono">{new Date(it.created * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}</p>
            <div className="meta">
              <span className={"tag " + (it.low_confidence ? "warn" : tone[it.band] || "ok")}>
                {it.feedback_label ? "Corrected" : it.low_confidence ? "Unsure" : Math.round(it.confidence * 100) + "%"}
              </span>
              <button className="x" onClick={() => remove(it.id)}>Delete</button>
            </div>
          </article>
        ))}
      </div>
    </>
  );
}

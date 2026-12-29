import React, { useEffect, useState } from "react";
import { api } from "../api.js";

export default function Library() {
  const [d, setD] = useState([]);
  useEffect(() => { api.diseases().then(setD).catch(() => {}); }, []);
  return (
    <>
      <div className="page-head">
        <p className="mono">Library</p>
        <h1>The ten things this tool can name.</h1>
        <p>Nine conditions and the healthy leaf, the classes the model was trained on. A scan gives a plan sized to the damage measured on your leaf; this is the general reference.</p>
      </div>
      <div className="lib">
        {d.map((x) => (
          <article className="card" key={x.label}>
            <span className="tag" style={{ marginBottom: 10 }}>{x.kind}</span>
            <h3>{x.common}</h3>
            {x.latin && <div className="latin">{x.latin}</div>}
            <p>{x.symptoms}</p>
            <details>
              <summary>General guidance</summary>
              <ul>{x.action.map((a, i) => <li key={i}>{a}</li>)}</ul>
              <p><b>Prevention:</b> {x.prevention}</p>
            </details>
          </article>
        ))}
      </div>
    </>
  );
}

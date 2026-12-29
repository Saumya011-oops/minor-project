import React, { useEffect, useState } from "react";
import { api } from "../api.js";

const pc = (x) => (x == null ? "–" : (x * 100).toFixed(1) + "%");
const SEG_SHORT = {
  "Unsupervised colour pipeline (M2 pseudo-mask generator)": "Colour rules (old)",
  "Pseudo-label U-Net (M2, PlantVillage pseudo-masks)": "Pseudo-label U-Net (old)",
  "Basic U-Net (scratch)": "Basic U-Net",
  "U-Net ResNet34 (ImageNet)": "ResNet34 U-Net",
  "U-Net ResNet34 + healthy negatives": "ResNet34 U-Net + healthy (serving)",
};

function Bar({ label, value, field, strong }) {
  return (
    <div className={"bar" + (field ? " field" : "")}>
      <div className="lab"><span>{strong ? <b>{label}</b> : label}</span><b>{pc(value)}</b></div>
      <div className="track"><i style={{ width: (value || 0) * 100 + "%" }} /></div>
    </div>
  );
}

export default function Model() {
  const [m, setM] = useState(null);
  const [err, setErr] = useState("");
  useEffect(() => { api.model().then(setM).catch(() => setErr("Cannot reach the server.")); }, []);
  const c = m?.metrics?.classifier || {};
  const seg = (m?.metrics?.segmentation || []).slice().sort((a, b) => a.dice - b.dice);
  const sv = m?.metrics?.severity || {};
  const healthy = Object.values(sv.healthy_class0 || {});

  return (
    <>
      <div className="page-head">
        <p className="mono">The model</p>
        <h1>Tested on photos it never saw.</h1>
        <p>
          A classifier trained on clean studio photos scored {pc(c.baseline_field)} on real field photos.
          Stronger pretrained networks, field data and an ensemble raised that to {pc(c.field_mean)}.
        </p>
      </div>
      {err && <div className="err">{err}</div>}

      <div className="two">
        <section className="card box">
          <h2>Disease accuracy</h2>
          <p>Held-out test photos; every setting was chosen on separate validation photos.</p>
          <div className="bars">
            <Bar label="Studio photos (PlantVillage)" value={c.lab} />
            {Object.entries(c.domains || {}).map(([d, v]) => <Bar key={d} label={`Field · ${d}`} value={v} field />)}
            <Bar label="Field average (3 datasets)" value={c.field_mean} field strong />
            <Bar label="Starting point (MobileNetV2, field)" value={c.baseline_field} field />
          </div>
          <p style={{ marginTop: 16, fontSize: 13, color: "var(--ink-3)" }}>
            Serving: <span className="mono" style={{ textTransform: "none" }}>{m?.file}</span>
          </p>
        </section>

        <section className="card box">
          <h2>Lesion segmentation</h2>
          <p>Dice overlap with human-drawn lesion masks (PlantSeg test).</p>
          <div className="bars">
            {seg.map((s) => <Bar key={s.name} label={SEG_SHORT[s.name] || s.name} value={s.dice}
                                 strong={s.name.includes("healthy")} />)}
          </div>
        </section>
      </div>

      <div className="two" style={{ marginTop: 18 }}>
        <section className="card box">
          <h2>Severity</h2>
          <p>Diseased area ÷ leaf area, compared with human lesion masks on {sv.n ?? "–"} field photos.</p>
          <div className="alts">
            <div className="alt"><span>Within one severity class</span><span className="mono">{pc(sv.class_within1)}</span></div>
            <div className="alt"><span>Mean error</span><span className="mono">{sv.mae == null ? "–" : sv.mae.toFixed(1) + " pts"}</span></div>
            <div className="alt"><span>Leaf mask overlap (SAM 2, studio)</span><span className="mono">{pc(sv.leaf_iou)}</span></div>
            {Object.entries(sv.healthy_class0 || {}).map(([g, v]) => (
              <div className="alt" key={g}><span>Healthy leaves read as &lt;1% · {g.startsWith("field") ? "field photos" : "studio photos"}</span><span className="mono">{pc(v)}</span></div>
            ))}
          </div>
        </section>

        <section className="card box">
          <h2>How a photo is read</h2>
          <p>Every upload goes through the same pipeline.</p>
          <div className="flow">
            <span>validate</span><b>→</b><span>quality check</span><b>→</b><span>DINOv2 + ConvNeXt</span><b>→</b><span>condition</span>
          </div>
          <div className="flow">
            <span>U-Net lesions</span><b>→</b><span>SAM 2 leaf</span><b>→</b><span>lesion ÷ leaf</span><b>→</b><span>severity class</span>
          </div>
          <div className="flow">
            <span>condition + severity + confidence</span><b>→</b><span>action plan</span>
          </div>
          <p style={{ marginTop: 18, fontSize: 14, color: "var(--ink-2)" }}>
            SAM 2 is pointed at each lesion, so it outlines the leaf that carries it. Healthy predictions are 0%.
            Classes: Trace &lt;1%, Low &lt;10%, Moderate &lt;25%, High &lt;50%, Severe above.
            {healthy.length > 0 && " The U-Net was also trained on healthy leaves, so it does not invent damage."}
          </p>
        </section>
      </div>
    </>
  );
}

async function json(res) {
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try { msg = (await res.json()).detail || msg; } catch {}
    throw new Error(msg);
  }
  return res.json();
}

export const api = {
  predict(file) {
    const fd = new FormData();
    fd.append("file", file);
    return fetch("/api/predict", { method: "POST", body: fd }).then(json);
  },
  history: () => fetch("/api/history").then(json),
  stats: () => fetch("/api/stats").then(json),
  model: () => fetch("/api/model").then(json),
  diseases: () => fetch("/api/diseases").then(json),
  remove: (id) => fetch(`/api/history/${id}`, { method: "DELETE" }).then(json),
  feedback: (id, label) =>
    fetch(`/api/history/${id}/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label }),
    }).then(json),
};

export const pretty = (label) =>
  label.replace("Tomato___", "").replace(/_/g, " ").replace("Tomato ", "").replace(" Two-spotted spider mite", "");

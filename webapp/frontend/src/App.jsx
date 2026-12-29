import React, { useEffect, useState } from "react";
import Diagnose from "./pages/Diagnose.jsx";
import Journal from "./pages/Journal.jsx";
import Library from "./pages/Library.jsx";
import Model from "./pages/Model.jsx";

export const Leaf = ({ className }) => (
  <svg className={className} viewBox="0 0 32 32" fill="none" aria-hidden="true">
    <path d="M16 2.5C7.5 8 5.5 17.5 16 29.5 26.5 17.5 24.5 8 16 2.5Z" fill="currentColor" opacity=".16" />
    <path d="M16 2.5C7.5 8 5.5 17.5 16 29.5 26.5 17.5 24.5 8 16 2.5Z" stroke="currentColor" strokeWidth="1.6" strokeLinejoin="round" />
    <path d="M16 6v23M16 12l-4.5 4M16 17l5-4.2M16 22l-4-3.2" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" />
  </svg>
);

const PAGES = [
  ["diagnose", "Diagnose"],
  ["journal", "Journal"],
  ["library", "Library"],
  ["model", "The model"],
];

export default function App() {
  const read = () => (PAGES.find(([k]) => k === location.hash.slice(1)) || PAGES[0])[0];
  const [page, setPage] = useState(read);
  useEffect(() => {
    const on = () => setPage(read());
    addEventListener("hashchange", on);
    return () => removeEventListener("hashchange", on);
  }, []);
  const go = (k) => { location.hash = k; window.scrollTo(0, 0); };

  return (
    <>
      <header className="top">
        <div className="wrap">
          <a className="brand" href="#diagnose" onClick={() => go("diagnose")}>
            <Leaf /> <span className="t">Leaf <em>Ledger</em></span>
          </a>
          <nav aria-label="Main">
            {PAGES.map(([k, label]) => (
              <button key={k} aria-current={page === k ? "page" : undefined} onClick={() => go(k)}>{label}</button>
            ))}
          </nav>
        </div>
      </header>
      <main>
        <div className="wrap">
          {page === "diagnose" && <Diagnose />}
          {page === "journal" && <Journal go={go} />}
          {page === "library" && <Library />}
          {page === "model" && <Model />}
        </div>
      </main>
      <footer>
        <div className="wrap">
          Minor project · tomato leaf disease classification (DINOv2 + ConvNeXt) and severity estimation (U-Net + SAM 2).
          Advice here is general guidance, not a replacement for a local agronomist.
        </div>
      </footer>
    </>
  );
}

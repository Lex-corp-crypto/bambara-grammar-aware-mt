import { useEffect, useState } from "react";

const EXAMPLES = [
  "Bonjour, comment vas-tu aujourd'hui ?",
  "L'enfant va à l'école chaque matin avec ses amis.",
  "Je n'ai pas encore fini mon travail, mais j'arriverai bientôt.",
  "Le bambara est la principale langue véhiculaire du Mali.",
];

const FALLBACK_INFO = {
  model: "NLLB-200 distillé 600M (baseline ajustée, 100 %)",
  license: "CC-BY-NC-4.0 (usage non commercial uniquement)",
  model_loaded: false,
  scores: [
    { modele: "Transformer entraîné de zéro", test_in: 8.86, test_in_norm: 8.07, test_ood: 7.36 },
    { modele: "NLLB-200 600M (sans réglage fin)", test_in: 22.43, test_in_norm: 22.39, test_ood: 30.42 },
    { modele: "NLLB-200 600M ajusté (100 %, déployé)", test_in: 26.33, test_in_norm: 26.11, test_ood: 31.65, highlight: true },
  ],
  figures: [
    {
      id: "fig1",
      file: "/figures/fig1_foret.png",
      title: "Écarts appariés par blocs (chrF++)",
      caption: "Synthèse des intervalles de confiance à 95 % entre variantes et référence sur les blocs expérimentaux.",
    },
    {
      id: "fig2",
      file: "/figures/fig2_duree.png",
      title: "Coût du format selon la durée d'entraînement",
      caption: "Comparaison de l'impact des formats d'étiquettes intercalées entre 1 et 5 époques.",
    },
    {
      id: "fig3",
      file: "/figures/fig3_dose_reponse.png",
      title: "Courbe dose-réponse de la qualité des étiquettes",
      caption: "Évolution du score chrF++ des étiquettes expertes (CorBaMa) aux étiquettes bruitées et contrôles triviaux.",
    },
  ],
};

export default function App() {
  const [tab, setTab] = useState("translator");
  const [info, setInfo] = useState(FALLBACK_INFO);
  const [sourceText, setSourceText] = useState("");
  const [translation, setTranslation] = useState("");
  const [meta, setMeta] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [copied, setCopied] = useState(false);
  const [zoomFig, setZoomFig] = useState(null);

  useEffect(() => {
    fetch("/api/info")
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data) setInfo(data);
      })
      .catch(() => {});
  }, []);

  async function handleTranslate(customText) {
    const textToSend = (customText ?? sourceText).trim();
    if (!textToSend) return;

    setLoading(true);
    setError("");
    setCopied(false);

    try {
      const res = await fetch("/api/translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: textToSend }),
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Erreur lors de la traduction.");
      }

      setTranslation(data.translation);
      setMeta({ latency_ms: data.latency_ms, decoding: data.decoding });
    } catch (err) {
      setError(err.message || "Impossible de joindre le serveur FastAPI.");
    } finally {
      setLoading(false);
    }
  }

  function handleKeyDown(e) {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      handleTranslate();
    }
  }

  async function handleCopy() {
    if (!translation) return;
    await navigator.clipboard.writeText(translation);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  }

  return (
    <div className="app-shell">
      <header className="header">
        <div className="header-inner">
          <div className="brand">
            <h1>Traduction Français → Bambara</h1>
            <p>Mémoire de recherche — Apport de la grammaire explicite en TA à faibles ressources</p>
          </div>

          <nav className="nav" aria-label="Navigation principale">
            <button
              className={`nav-btn ${tab === "translator" ? "active" : ""}`}
              onClick={() => setTab("translator")}
            >
              Traducteur
            </button>
            <button
              className={`nav-btn ${tab === "lab" ? "active" : ""}`}
              onClick={() => setTab("lab")}
            >
              Laboratoire &amp; Résultats
            </button>
            <button
              className={`nav-btn ${tab === "about" ? "active" : ""}`}
              onClick={() => setTab("about")}
            >
              Protocole
            </button>
          </nav>
        </div>
      </header>

      <main className="main">
        {tab === "translator" && (
          <section className="card">
            <div className="status-row">
              <span className={`pill ${info.model_loaded ? "ok" : "warn"}`}>
                {info.model_loaded
                  ? `Modèle actif (${info.device || "local"})`
                  : "API hors ligne ou modèle non chargé"}
              </span>
              <span className="pill">Direction : Français → Bambara · Beam 4 · Trigrammes bloqués</span>
            </div>

            <div className="translator-grid">
              <div className="pane">
                <div className="pane-header">
                  <span>Français (source)</span>
                  <span>{sourceText.length} / 1500</span>
                </div>
                <textarea
                  className="textarea"
                  value={sourceText}
                  onChange={(e) => setSourceText(e.target.value)}
                  onKeyDown={handleKeyDown}
                  maxLength={1500}
                  placeholder="Saisis une phrase en français… (Ctrl+Entrée pour traduire)"
                />
              </div>

              <div className="pane">
                <div className="pane-header">
                  <span>Bambara (sortie)</span>
                  <button
                    className="btn btn-sm"
                    onClick={handleCopy}
                    disabled={!translation}
                  >
                    {copied ? "Copié" : "Copier"}
                  </button>
                </div>
                <div className="output-box" aria-live="polite">
                  {loading ? (
                    <span className="output-placeholder">Traduction en cours…</span>
                  ) : translation ? (
                    translation
                  ) : (
                    <span className="output-placeholder">
                      La traduction en bambara apparaîtra ici.
                    </span>
                  )}
                </div>
              </div>
            </div>

            <div className="actions-bar">
              <div style={{ display: "flex", gap: "0.6rem" }}>
                <button
                  className="btn btn-primary"
                  onClick={() => handleTranslate()}
                  disabled={loading || !sourceText.trim()}
                >
                  {loading ? "Traduction…" : "Traduire"}
                </button>
                <button
                  className="btn"
                  onClick={() => {
                    setSourceText("");
                    setTranslation("");
                    setError("");
                    setMeta(null);
                  }}
                  disabled={loading && !sourceText}
                >
                  Effacer
                </button>
              </div>

              {meta && (
                <span className="pill">
                  {meta.latency_ms} ms · {meta.decoding}
                </span>
              )}
            </div>

            {error && <div className="error-banner">{error}</div>}

            <div className="examples">
              <span className="examples-label">Exemples rapides :</span>
              {EXAMPLES.map((ex) => (
                <button
                  key={ex}
                  className="chip"
                  onClick={() => {
                    setSourceText(ex);
                    handleTranslate(ex);
                  }}
                >
                  {ex}
                </button>
              ))}
            </div>
          </section>
        )}

        {tab === "lab" && (
          <div className="stack">
            <section className="card">
              <h2 className="section-title">Scores de référence (chrF++)</h2>
              <p className="section-sub">
                Évaluation sur les 500 premières phrases de chaque jeu (français → bambara, recherche en faisceau de largeur 4 sans répétition de trigrammes).
              </p>

              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Modèle</th>
                      <th className="num">test_in</th>
                      <th className="num">test_in_norm</th>
                      <th className="num">test_ood</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(info.scores || []).map((row) => (
                      <tr key={row.modele} className={row.highlight ? "highlight" : ""}>
                        <td>{row.modele}</td>
                        <td className="num">{row.test_in.toFixed(2)}</td>
                        <td className="num">{row.test_in_norm.toFixed(2)}</td>
                        <td className="num">{row.test_ood.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            <section className="card">
              <h2 className="section-title">Figures expérimentales</h2>
              <p className="section-sub">
                Clique sur une figure pour l&apos;afficher en grand format.
              </p>

              <div className="figures-grid">
                {(info.figures || []).map((fig) => (
                  <article key={fig.id} className="figure-card">
                    <div
                      className="figure-img-wrap"
                      onClick={() => setZoomFig(fig)}
                      role="button"
                      tabIndex={0}
                      onKeyDown={(e) => e.key === "Enter" && setZoomFig(fig)}
                    >
                      <img
                        src={fig.file}
                        alt={fig.title}
                        onError={(e) => {
                          e.currentTarget.style.display = "none";
                        }}
                      />
                    </div>
                    <div className="figure-body">
                      <h3>{fig.title}</h3>
                      <p>{fig.caption}</p>
                    </div>
                  </article>
                ))}
              </div>
            </section>
          </div>
        )}

        {tab === "about" && (
          <section className="card">
            <h2 className="section-title">Cadre méthodologique &amp; limites</h2>
            <p className="section-sub">
              Ce démonstrateur accompagne l&apos;étude évaluant si l&apos;insertion explicite de classes grammaticales améliore un modèle neuronal pré-entraîné sur une langue peu dotée.
            </p>

            <div className="info-grid">
              <div className="info-box">
                <h3>Modèle déployé</h3>
                <p>
                  {info.model}. Le sens bambara → français n&apos;est pas activé sur cette démonstration, seuls les poids français → bambara ayant été conservés.
                </p>
              </div>
              <div className="info-box">
                <h3>Données &amp; étiquettes</h3>
                <p>
                  Corpus parallèles Bayelemabaga et Jeli (découpages figés par empreintes SHA256), complétés pour l&apos;étude par 11 classes grammaticales issues du CorBaMa.
                </p>
              </div>
              <div className="info-box">
                <h3>Protocole statistique</h3>
                <p>
                  Comparaisons appariées par blocs complets (une graine et toutes les variantes dans une même session) avec test t de Student, contrôles sans grammaire (constante, hachage) et gradient de bruit.
                </p>
              </div>
              <div className="info-box">
                <h3>Licence &amp; usage</h3>
                <p>
                  {info.license}. Interface de démonstration académique réalisée dans le cadre du projet de soutenance avec RobotsMali.
                </p>
              </div>
            </div>
          </section>
        )}
      </main>

      <footer className="footer">
        <div className="footer-inner">
          <span>Projet de soutenance · Traduction français → bambara (NLLB-200)</span>
          <span>Usage académique et non commercial (CC-BY-NC-4.0)</span>
        </div>
      </footer>

      {zoomFig && (
        <div className="modal-backdrop" onClick={() => setZoomFig(null)}>
          <div className="modal-content" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <strong>{zoomFig.title}</strong>
              <button className="btn btn-sm" onClick={() => setZoomFig(null)}>
                Fermer
              </button>
            </div>
            <img src={zoomFig.file} alt={zoomFig.title} />
            <p style={{ margin: "0.75rem 0 0", fontSize: "0.9rem", color: "var(--text-muted)" }}>
              {zoomFig.caption}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}

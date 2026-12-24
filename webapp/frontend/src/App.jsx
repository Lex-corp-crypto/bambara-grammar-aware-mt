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
    { modele: "NLLB-200 600M ajusté (10 %, 5 époques, moy. 15 blocs)", test_in: 24.15, test_in_norm: 24.10, test_ood: 30.57 },
    { modele: "NLLB-200 600M ajusté (100 %, déployé)", test_in: 26.33, test_in_norm: 26.11, test_ood: 31.65, highlight: true },
  ],
  figures: [
    {
      id: "fig1",
      file: "/figures/fig1_foret.svg",
      title: "Écart à la baseline, par variante (chrF++)",
      caption: "Écart de chrF++ à la baseline avec 10 % des données, moyenne et intervalle de confiance à 95 %. Un petit gain apparaît pour les étiquettes expertes, à règles, bruitées et pour l'étiquette constante ; il n'apparaît ni pour les étiquettes aléatoires ni pour les étiquettes arbitraires (hachage).",
    },
    {
      id: "fig2",
      file: "/figures/fig2_duree.svg",
      title: "Coût du format selon la durée d'entraînement",
      caption: "Insérer des étiquettes dans le texte coûte environ un point à une époque d'entraînement ; ce coût disparaît à cinq époques.",
    },
    {
      id: "fig3",
      file: "/figures/fig3_dose_reponse.svg",
      title: "Gain selon la qualité des étiquettes",
      caption: "Le gain ne croît pas avec l'accord des étiquettes avec la référence experte : pas de relation dose-réponse.",
    },
  ],
};

const ECARTS = [
  {
    nom: "Étiquettes expertes (CorBaMa)",
    n: 15,
    v: [["+0,26", "−0,01 ; +0,52", false], ["+0,57", "+0,40 ; +0,74", true], ["+0,49", "+0,22 ; +0,75", true]],
  },
  {
    nom: "Étiquette constante (sans information)",
    n: 5,
    v: [["+0,53", "−0,13 ; +1,18", false], ["+0,59", "+0,03 ; +1,15", true], ["+0,70", "−0,24 ; +1,64", false]],
  },
  {
    nom: "Étiquettes à règles (65 % d'accord)",
    n: 5,
    v: [["+0,39", "+0,09 ; +0,70", true], ["+0,44", "+0,19 ; +0,68", true], ["+0,59", "+0,14 ; +1,04", true]],
  },
  {
    nom: "Étiquettes bruitées (50 % d'accord)",
    n: 5,
    v: [["+0,46", "−0,04 ; +0,97", false], ["+0,51", "+0,13 ; +0,88", true], ["+0,25", "−0,06 ; +0,57", false]],
  },
  {
    nom: "Étiquette arbitraire (hachage du mot)",
    n: 5,
    v: [["+0,06", "−0,45 ; +0,56", false], ["+0,12", "−0,11 ; +0,36", false], ["+0,42", "−0,34 ; +1,19", false]],
  },
  {
    nom: "Étiquette aléatoire",
    n: 5,
    v: [["+0,03", "−0,35 ; +0,42", false], ["−0,02", "−0,33 ; +0,29", false], ["−0,41", "−1,18 ; +0,36", false]],
  },
];

const CORPUS = [
  ["train_bay", "Entraînement (Bayelemabaga)", "36 813", "e4d1e9dd1d6d5cfe"],
  ["train_jeli", "Non utilisé pour la traduction (Jeli)", "24 632", "9d6681749446063b"],
  ["dev", "Validation", "2 036", "b7a0ffd3c658577b"],
  ["test_in", "Test dans le domaine", "4 528", "c505937ccc0f6e50"],
  ["test_ood", "Test hors domaine (Jeli, oral)", "1 381", "325e7a3816516e82"],
];

const CLASSES = [
  "nom", "pronom", "auxiliaire", "verbe", "ponctuation", "postposition",
  "conjonction", "déterminant", "particule", "adjectif", "adverbe",
];

export default function App() {
  const [tab, setTab] = useState("translator");
  const [info, setInfo] = useState(FALLBACK_INFO);
  const [sourceText, setSourceText] = useState("");
  const [translation, setTranslation] = useState("");
  const [sentences, setSentences] = useState([]);
  const [meta, setMeta] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [copied, setCopied] = useState(false);
  const [zoomFig, setZoomFig] = useState(null);

  useEffect(() => {
    let alive = true;
    let timer = null;
    async function pollInfo() {
      try {
        const res = await fetch("/api/info");
        if (!res.ok) throw new Error();
        const data = await res.json();
        if (!alive) return;
        setInfo(data);
        if (!data.model_loaded) {
          timer = setTimeout(pollInfo, 3000);
        }
      } catch {
        if (alive) timer = setTimeout(pollInfo, 5000);
      }
    }
    pollInfo();
    return () => {
      alive = false;
      if (timer) clearTimeout(timer);
    };
  }, []);

  useEffect(() => {
    if (!zoomFig) return;
    const onKeyDown = (e) => {
      if (e.key === "Escape") setZoomFig(null);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [zoomFig]);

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
      setSentences(Array.isArray(data.sentences) ? data.sentences : []);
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
            <p>Mémoire de recherche · Université Internationale Privée d&apos;Excellence</p>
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
              <span className={`pill ${info.model_loaded ? "ok" : "warn"}`} role="status">
                {info.model_loaded
                  ? `Modèle actif (${info.device || "local"})`
                  : "API hors ligne ou chargement du modèle…"}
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
                <div className="output-box" aria-live="polite" lang="bm">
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

            {sentences.length > 1 && !loading && (
              <details className="sentence-details">
                <summary>Phrase par phrase ({sentences.length})</summary>
                <ul className="sentence-list">
                  {sentences.map((p, i) => (
                    <li key={i}>
                      <span className="sentence-src">{p.source}</span>
                      <strong className="sentence-tgt" lang="bm">{p.translation}</strong>
                    </li>
                  ))}
                </ul>
              </details>
            )}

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
                    setSentences([]);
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

            {error && <div className="error-banner" role="alert">{error}</div>}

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

            <p className="table-note">
              Prototype de recherche : les traductions peuvent contenir des erreurs et ne remplacent pas un traducteur humain.
            </p>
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

              <p className="table-note">
                L&apos;ajustement sur 100 % des données apporte environ +3,9 / +3,7 / +1,2 points par rapport au modèle sans réglage fin. <em>test_in_norm</em> reprend les phrases de <em>test_in</em>, normalisées ; <em>test_ood</em> est hors domaine.
              </p>
            </section>

            <section className="card">
              <h2 className="section-title">L&apos;information grammaticale aide-t-elle ?</h2>
              <p className="section-sub">
                Question centrale du mémoire. Écart de chrF++ à la baseline avec 10 % des données (5 époques), moyenne et intervalle de confiance à 95 % ; en gras, l&apos;intervalle exclut zéro.
              </p>

              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Étiquettes ajoutées au texte</th>
                      <th className="num">Blocs</th>
                      <th className="num">test_in</th>
                      <th className="num">test_in_norm</th>
                      <th className="num">test_ood</th>
                    </tr>
                  </thead>
                  <tbody>
                    {ECARTS.map((row) => (
                      <tr key={row.nom}>
                        <td>{row.nom}</td>
                        <td className="num">{row.n}</td>
                        {row.v.map(([mean, ci, net], idx) => (
                          <td key={idx} className={`num ${net ? "net" : ""}`}>
                            {mean}
                            <small className="ci">[{ci}]</small>
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <p className="table-note">
                Une étiquette constante, sans aucune information grammaticale, donne un gain comparable à celui des étiquettes expertes : ces résultats ne montrent pas que le contenu grammatical aide, dans ce cadre.
              </p>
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
          <div className="stack">
            <section className="card">
              <h2 className="section-title">Cadre méthodologique &amp; limites</h2>
              <p className="section-sub">
                Ce démonstrateur accompagne l&apos;étude évaluant si l&apos;insertion explicite de classes grammaticales améliore un modèle neuronal pré-entraîné sur une langue peu dotée.
              </p>

              <div className="info-grid">
                <div className="info-box">
                  <h3>Modèle déployé</h3>
                  <p>
                    {info.model}, ajusté sur Bayelemabaga (36 799 paires, vocabulaire réduit). Décodage par faisceau de {info?.decoding?.num_beams ?? 4} sans répétition de trigrammes. Seul le sens français → bambara est déployé.
                  </p>
                </div>
                <div className="info-box">
                  <h3>Étiquettes grammaticales (11 classes)</h3>
                  <p>
                    Issues du CorBaMa fourni par RobotsMali : {CLASSES.join(", ")}. Elles servent aux expériences du mémoire, pas au traducteur en ligne qui n&apos;en utilise aucune ; les données CorBaMa ne sont pas diffusées.
                  </p>
                </div>
                <div className="info-box">
                  <h3>Comparaison par blocs</h3>
                  <p>
                    Les scores variant d&apos;environ un point entre sessions de calcul, chaque bloc regroupe une graine et toutes les variantes dans la même session, évaluées par un test t apparié (IC 95 %).
                  </p>
                </div>
                <div className="info-box">
                  <h3>Licence &amp; usage</h3>
                  <p>
                    {info.license}. Interface de démonstration académique ; les traductions automatiques peuvent contenir des erreurs.
                  </p>
                </div>
              </div>
            </section>

            <section className="card">
              <h2 className="section-title">Découpages des corpus</h2>
              <p className="section-sub">
                Entraînement sur Bayelemabaga (corpus parallèle français–bambara) ; Jeli (langue orale) sert uniquement de test hors domaine. Chaque fichier est identifié par son empreinte SHA256 (16 premiers caractères), car le dépôt public a été modifié le 7 décembre 2026.
              </p>

              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Fichier</th>
                      <th>Rôle</th>
                      <th className="num">Phrases</th>
                      <th>SHA256</th>
                    </tr>
                  </thead>
                  <tbody>
                    {CORPUS.map(([file, role, count, sha]) => (
                      <tr key={file}>
                        <td><code>{file}</code></td>
                        <td>{role}</td>
                        <td className="num">{count}</td>
                        <td><code>{sha}</code></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </div>
        )}
      </main>

      <footer className="footer">
        <div className="footer-inner">
          <span>Projet de soutenance · Traduction français → bambara (NLLB-200) · Bayelemabaga &amp; Jeli</span>
          <span>Usage académique et non commercial (CC-BY-NC-4.0)</span>
        </div>
      </footer>

      {zoomFig && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label={zoomFig.title}
          onClick={() => setZoomFig(null)}
        >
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

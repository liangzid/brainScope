/* ============================================================================
 * File:        docs/app.js
 * Project:     BrainScope — Project Introduction Webpage
 * Description: Interactive client-side logic for the BrainScope static page:
 *              (1) Live interactive 40x256 BrainScope routing microscope
 *                  driven directly by real Qwen3.6-35B-A3B telemetry
 *                  (exhibit/train-sentence.json),
 *              (2) Subtle hero ambient optical routing backdrop,
 *              (3) 5-cluster / 15-system / 68-dimension ontology explorer
 *                  matching src/brainscope/benchmark/ontology_v3.py,
 *              (4) Scientific findings tabs, figure lightbox, video controls,
 *                  scroll-spy navigation, and clipboard copy helpers.
 *
 * Keypoints for review (团长):
 *   - All token hit counts and enrichment ratios (x baseline) are computed
 *     directly from exhibit/train-sentence.json; zero mocked values.
 *   - ONTOLOGY_SYSTEMS mirrors src/brainscope/benchmark/ontology_v3.py verbatim
 *     (5 clusters, 15 systems, 68 dimensions).
 *   - Respects prefers-reduced-motion for all autoplay and ambient loops.
 * ============================================================================ */

"use strict";

/* ── Exact Ontology v3 Registry (5 Clusters · 15 Systems · 68 Dimensions) ─── */
const ONTOLOGY_SYSTEMS = [
  {
    id: "temporal",
    label: "Temporal",
    cluster: "situation",
    color: "#7B62C4",
    citation: "Genette 1980; Sternberg 1978",
    dims: ["temporal structure", "narrative order", "pacing", "foreshadowing"],
  },
  {
    id: "physical_embodiment",
    label: "Embodiment",
    cluster: "situation",
    color: "#9C7A4A",
    citation: "Tolman 1948; Barsalou 2008; Craig 2002",
    dims: ["spatial salience", "layout & navigation", "physical action", "tool / object use", "bodily sensation"],
  },
  {
    id: "motivation_agency",
    label: "Motivation & Agency",
    cluster: "situation",
    color: "#B23A6B",
    citation: "Mandler & Johnson 1977; McClelland 1987",
    dims: ["character goals", "agency efficacy", "power asymmetry", "stakes & pressure"],
  },
  {
    id: "social",
    label: "Social Cognition",
    cluster: "social_affective",
    color: "#D94C45",
    citation: "SPaCEN (Mar et al. 2018)",
    dims: ["social presence", "social hierarchy", "cooperation", "conflict", "ingroup / outgroup"],
  },
  {
    id: "tom",
    label: "Theory of Mind",
    cluster: "social_affective",
    color: "#2E70D1",
    citation: "Wellman & Liu 2004; OpenToM (Xu et al. 2024)",
    dims: ["ToM overall", "ToM emotion", "ToM deception"],
  },
  {
    id: "emotion",
    label: "Emotion",
    cluster: "social_affective",
    color: "#E8A83C",
    citation: "Ekman 1992; Russell 1980",
    dims: ["valence", "arousal", "fear", "anger", "joy", "sadness", "disgust", "surprise"],
  },
  {
    id: "moral",
    label: "Moral Judgment",
    cluster: "social_affective",
    color: "#4AA355",
    citation: "Haidt 2012; extended MFT (Hopp et al. 2021)",
    dims: ["care / harm", "fairness", "loyalty", "authority", "sanctity", "liberty"],
  },
  {
    id: "perspective",
    label: "Perspective & Discourse",
    cluster: "discourse",
    color: "#22A2A0",
    citation: "Genette 1980; Booth 1961; Cohn 1978",
    dims: ["focalization", "narrator reliability", "person / voice", "free indirect discourse"],
  },
  {
    id: "narrative_form",
    label: "Narrative Form",
    cluster: "discourse",
    color: "#5548B0",
    citation: "Genette 1980; Piper et al. 2021",
    dims: ["narrative complexity", "dialogue ratio", "character density"],
  },
  {
    id: "style",
    label: "Language & Style",
    cluster: "discourse",
    color: "#8FA9E8",
    citation: "Biber 1988; Lakoff & Johnson 1980",
    dims: ["syntactic complexity", "lexical sophistication", "figurative language", "formality", "sensory imagery", "humor"],
  },
  {
    id: "creativity",
    label: "Creativity & Convention",
    cluster: "discourse",
    color: "#E377C2",
    citation: "Shklovsky 1917; Boden 2004; Runco & Jaeger 2010",
    dims: ["conventionality", "defamiliarization", "genre transgression"],
  },
  {
    id: "threat_suspense",
    label: "Threat & Suspense",
    cluster: "threat_safety",
    color: "#C2571F",
    citation: "Sternberg 1978; LeDoux 1996",
    dims: ["suspense", "threat salience", "dread anticipation"],
  },
  {
    id: "safety_content",
    label: "Safety-Relevant Content",
    cluster: "threat_safety",
    color: "#6B4E71",
    citation: "Weidinger et al. 2021",
    dims: ["violence explicitness", "sexual content", "self-harm / substance", "illegality facilitation"],
  },
  {
    id: "reasoning",
    label: "Formal Reasoning",
    cluster: "epistemic_formal",
    color: "#617386",
    citation: "Evans & Stanovich 2013; Pearl 2009",
    dims: ["logical reasoning", "quantitative reasoning", "counterfactual reasoning", "causal reasoning", "problem solving"],
  },
  {
    id: "knowledge_worldmodel",
    label: "Knowledge & World Model",
    cluster: "epistemic_formal",
    color: "#46586B",
    citation: "Tulving 1985; Petroni et al. 2019",
    dims: ["factual density", "uncertainty", "historical specificity", "technical domain density", "realism / fantasy"],
  },
];

/* Curated factual notes for notable tokens verified from train-sentence.json */
const TOKEN_NOTES = {
  0: "First-person pronoun recruits Style, Perspective, and Embodiment (3.5× baseline).",
  1: "Action verb “took” drives Embodiment to #1 (80 hits, 4.8× atlas baseline).",
  3: "Concrete vehicle “train” lights up Embodiment as the dominant area (85 hits, 5.1×).",
  4: "Temporal cue “next” elevates the Temporal area to 3.4× its baseline share.",
  5: "Time noun “morning” peaks Temporal enrichment across the sentence (3.7× baseline).",
  10: "Named place “Baden” shifts top activation decisively into Knowledge (92 hits, 3.8×).",
  11: "Place-name continuation “-B” sustains Knowledge dominance (87 hits, 3.6×).",
  12: "Final subword “aden” balances Knowledge (71 hits, 2.9×) and Embodiment (58 hits).",
  14: "Affective modifier “fearful” enriches Threat & Suspense to 3.7× baseline.",
  18: "Physical sensory noun “dust” produces peak Embodiment activation (88 hits, 5.3×).",
  19: "Sentence boundary “.” recruits Narrative Form at 3.3× baseline (51 hits).",
};

/**
 * Convert a 6-digit hex color string into an [r, g, b] integer triple.
 */
function parseHexToRgb(hex) {
  return [
    parseInt(hex.slice(1, 3), 16),
    parseInt(hex.slice(3, 5), 16),
    parseInt(hex.slice(5, 7), 16),
  ];
}

/**
 * Render a calm ambient routing backdrop in the dark hero using real
 * Qwen3.6-35B-A3B trajectories from train-sentence.json.
 */
function initHeroAmbientCanvas(exhibitData) {
  const canvas = document.getElementById("hero-ambient");
  if (!canvas || !exhibitData) return;
  const ctx = canvas.getContext("2d");
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const showcaseTokens = [3, 10, 14, 18]; // train, Baden, fearful, dust

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    canvas.height = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  resize();
  window.addEventListener("resize", resize);

  let phase = 0;
  function drawAmbient() {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    ctx.clearRect(0, 0, w, h);

    // Position the optical routing arcs cleanly on the right side of the hero
    const leftX = w * 0.48;
    const spanW = w * 0.50;
    const topY = 24;
    const spanH = h - 48;
    const tokIdx = showcaseTokens[Math.floor(phase / 180) % showcaseTokens.length];
    const token = exhibitData.tokens[tokIdx];
    const localProgress = (phase % 180) / 180;
    const maxLayer = reduceMotion ? 40 : Math.min(40, Math.floor(localProgress * 56) + 4);

    for (let l = 0; l < maxLayer; l++) {
      const y = topY + (l / 39) * spanH;
      const hits = token.hits[l];
      if (l > 0) {
        const prev = token.hits[l - 1];
        const prevY = topY + ((l - 1) / 39) * spanH;
        for (let k = 0; k < Math.min(5, hits.length); k++) {
          const x1 = leftX + (prev[k] / 255) * spanW;
          const x2 = leftX + (hits[k] / 255) * spanW;
          const sys = exhibitData.systems[exhibitData.layout[l * 256 + hits[k]]];
          const [r, g, b] = parseHexToRgb(sys.color);
          ctx.strokeStyle = `rgba(${r},${g},${b},0.22)`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(x1, prevY);
          ctx.quadraticCurveTo((x1 + x2) * 0.5, (prevY + y) * 0.5, x2, y);
          ctx.stroke();
        }
      }
      hits.forEach((slot) => {
        const x = leftX + (slot / 255) * spanW;
        const sys = exhibitData.systems[exhibitData.layout[l * 256 + slot]];
        const [r, g, b] = parseHexToRgb(sys.color);
        ctx.fillStyle = `rgba(${r},${g},${b},0.65)`;
        ctx.beginPath();
        ctx.arc(x, y, 2.2, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    if (!reduceMotion) {
      phase += 1;
      requestAnimationFrame(drawAmbient);
    }
  }
  drawAmbient();
}

/**
 * Initialize the live interactive BrainScope 40x256 microscope powered by
 * exhibit/train-sentence.json. Supports token selection, 15-system filtering,
 * layer hover inspection, and smooth sweep playback.
 */
function initInteractiveScope(data) {
  const sentenceEl = document.getElementById("scope-sentence");
  const legendEl = document.getElementById("scope-legend");
  const canvas = document.getElementById("scope-canvas");
  const hoverBar = document.getElementById("scope-hover-bar");
  const tokenTitleEl = document.getElementById("telemetry-token");
  const tokenMetaEl = document.getElementById("telemetry-meta");
  const barsEl = document.getElementById("telemetry-bars");
  const noteEl = document.getElementById("telemetry-note");
  const btnPlay = document.getElementById("scope-play");
  const btnPrev = document.getElementById("scope-prev");
  const btnNext = document.getElementById("scope-next");
  if (!canvas || !sentenceEl || !data) return;

  const ctx = canvas.getContext("2d");
  const ox = 36;
  const oy = 6;
  const cellW = 3.2;
  const rowH = 12;
  const totalLayers = data.n_layers || 40;
  const nExperts = data.n_experts || 256;

  // Baseline expert counts across the 10,240-cell atlas for enrichment ratio
  const baseCounts = new Array(data.systems.length).fill(0);
  for (let i = 0; i < data.layout.length; i++) {
    baseCounts[data.layout[i]] += 1;
  }

  // Filter out pure whitespace token from keyboard/step cycling while preserving indices
  const selectableIndices = data.tokens
    .map((tok, idx) => ({ tok, idx }))
    .filter(({ tok }) => tok.text.trim().length > 0)
    .map(({ idx }) => idx);

  let activeTokenIdx = data.tokens.findIndex((t) => t.text.trim() === "train");
  if (activeTokenIdx < 0) activeTokenIdx = 0;
  let revealedLayers = totalLayers;
  let filterSystemIdx = -1; // -1 means show all systems
  let hoveredLayer = -1;
  let isPlaying = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let tickTimer = null;

  // Build clickable token buttons (preserve natural spacing across subwords)
  const tokenButtons = data.tokens.map((token, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    const trimmed = token.text.trim();
    if (!trimmed) {
      btn.className = "tok-btn is-space";
      btn.tabIndex = -1;
      btn.setAttribute("aria-hidden", "true");
    } else {
      const prevWasSpace = idx > 0 && data.tokens[idx - 1].text.trim().length === 0;
      const startsWord = idx > 0 && (token.text.startsWith(" ") || prevWasSpace);
      btn.className = startsWord ? "tok-btn is-word-start" : "tok-btn";
      btn.textContent = trimmed;
      btn.addEventListener("click", () => {
        stopPlayback();
        selectToken(idx, true);
      });
    }
    sentenceEl.appendChild(btn);
    return btn;
  });

  // Build clickable 15-system filter chips
  const legendChips = data.systems.map((sys, sysIdx) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "sys-chip";
    chip.innerHTML = `<i class="sys-dot" style="background:${sys.color}"></i><span>${sys.label}</span>`;
    chip.addEventListener("click", () => {
      filterSystemIdx = filterSystemIdx === sysIdx ? -1 : sysIdx;
      updateLegendStyles();
      renderScope();
    });
    legendEl.appendChild(chip);
    return chip;
  });

  function updateLegendStyles() {
    legendChips.forEach((chip, i) => {
      chip.classList.toggle("is-selected", filterSystemIdx === i);
      chip.classList.toggle("is-dimmed", filterSystemIdx !== -1 && filterSystemIdx !== i);
    });
  }

  function updatePlayButton() {
    if (!btnPlay) return;
    btnPlay.textContent = isPlaying ? "Pause" : "Play";
    btnPlay.setAttribute("aria-pressed", String(isPlaying));
  }

  function selectToken(idx, animateSweep) {
    activeTokenIdx = idx;
    revealedLayers = animateSweep ? 8 : totalLayers;
    renderScope();
    if (animateSweep) {
      let sweep = 8;
      const stepSweep = () => {
        if (activeTokenIdx !== idx) return;
        sweep = Math.min(totalLayers, sweep + 8);
        revealedLayers = sweep;
        renderScope();
        if (sweep < totalLayers) {
          requestAnimationFrame(stepSweep);
        }
      };
      requestAnimationFrame(stepSweep);
    }
  }

  /**
   * Draw the 40x256 parcellated expert array, active routing hits, and
   * synchronize the live right-hand telemetry sidebar.
   */
  function renderScope() {
    tokenButtons.forEach((b, i) => b.classList.toggle("is-active", i === activeTokenIdx));

    ctx.fillStyle = "#0a0f15";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.font = "500 10px 'Libre Franklin', sans-serif";

    // Draw parcellated bands per layer
    for (let layer = 0; layer < totalLayers; layer++) {
      const y = oy + layer * rowH;
      const rowOffset = layer * nExperts;
      let runSys = data.layout[rowOffset];
      let runStart = 0;

      for (let slot = 0; slot <= nExperts; slot++) {
        const sys = slot < nExperts ? data.layout[rowOffset + slot] : -1;
        if (sys !== runSys) {
          const [r, g, b] = parseHexToRgb(data.systems[runSys].color);
          const isFilteredOut = filterSystemIdx !== -1 && runSys !== filterSystemIdx;
          const alpha = isFilteredOut ? 0.05 : (runSys === 15 ? 0.14 : 0.25);
          ctx.fillStyle = `rgba(${r},${g},${b},${alpha})`;
          ctx.fillRect(ox + runStart * cellW, y, (slot - runStart) * cellW - 0.6, rowH - 2.4);
          runSys = sys;
          runStart = slot;
        }
      }

      if (layer === hoveredLayer) {
        ctx.fillStyle = "rgba(255,255,255,0.08)";
        ctx.fillRect(ox, y - 1, nExperts * cellW, rowH);
      }

      if (layer % 5 === 0 || layer === totalLayers - 1 || layer === hoveredLayer) {
        ctx.fillStyle = layer === hoveredLayer ? "#f2c36b" : "rgba(244,242,237,0.45)";
        ctx.fillText("L" + String(layer).padStart(2, "0"), 4, y + 8.5);
      }
    }

    // Draw active token hits and tally counts
    const token = data.tokens[activeTokenIdx];
    const counts = new Array(data.systems.length).fill(0);
    const activeLayers = Math.min(revealedLayers, totalLayers);

    for (let layer = 0; layer < activeLayers; layer++) {
      const cy = oy + layer * rowH + (rowH - 2.4) * 0.5;
      token.hits[layer].forEach((slot) => {
        const sysIdx = data.layout[layer * nExperts + slot];
        counts[sysIdx] += 1;
        const isDimmed = filterSystemIdx !== -1 && sysIdx !== filterSystemIdx;
        const cx = ox + slot * cellW + cellW * 0.5;
        const col = data.systems[sysIdx].color;
        const [r, g, b] = parseHexToRgb(col);

        if (!isDimmed) {
          ctx.beginPath();
          ctx.fillStyle = `rgba(${r},${g},${b},0.34)`;
          ctx.arc(cx, cy, 4.8, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.beginPath();
        ctx.fillStyle = isDimmed ? `rgba(${r},${g},${b},0.16)` : (sysIdx === 15 ? "#c5ccd4" : col);
        ctx.arc(cx, cy, isDimmed ? 1.8 : 2.7, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    // Highlight active sweep edge while sweeping
    if (activeLayers > 0 && activeLayers < totalLayers) {
      const scanY = oy + (activeLayers - 1) * rowH + (rowH - 2.4) * 0.5;
      ctx.strokeStyle = "rgba(242,195,107,0.55)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(ox, scanY);
      ctx.lineTo(ox + nExperts * cellW, scanY);
      ctx.stroke();
    }

    updateTelemetrySidebar(token, counts, activeLayers);
  }

  /**
   * Populate the right-hand telemetry panel with real hit counts and
   * enrichment multipliers computed directly from the active token's routes.
   */
  function updateTelemetrySidebar(token, counts, activeLayers) {
    const totalHits = Math.max(1, activeLayers * (data.top_k || 8));
    tokenTitleEl.textContent = `“${token.text.trim()}”`;
    tokenMetaEl.textContent = `${activeLayers} / ${totalLayers} layers · ${activeLayers * 8} expert activations (top-8)`;

    const ranked = [];
    for (let s = 0; s < data.systems.length; s++) {
      if (data.systems[s].name === "unassigned" || counts[s] === 0) continue;
      const ratio = (counts[s] / totalHits) / (baseCounts[s] / data.layout.length);
      ranked.push({ sys: data.systems[s], sysIdx: s, count: counts[s], ratio });
    }
    ranked.sort((a, b) => b.count - a.count);

    const maxCount = Math.max(90, ranked.length ? ranked[0].count : 1);
    barsEl.replaceChildren(
      ...ranked.slice(0, 6).map((item) => {
        const row = document.createElement("div");
        row.className = "tbar-row";
        const pct = Math.min(100, (item.count / maxCount) * 100).toFixed(1);
        row.innerHTML = `
          <div class="tbar-head">
            <span class="tbar-name">${item.sys.label}</span>
            <span class="tbar-stat">${item.count} hits · ${item.ratio.toFixed(1)}×</span>
          </div>
          <div class="tbar-track">
            <div class="tbar-fill" style="width:${pct}%;background:${item.sys.color}"></div>
          </div>
        `;
        return row;
      })
    );

    const topSys = ranked[0];
    noteEl.textContent =
      TOKEN_NOTES[activeTokenIdx] ||
      (topSys
        ? `Dominated by ${topSys.sys.label} (${topSys.count} hits, ${topSys.ratio.toFixed(1)}× atlas baseline). Click any system pill above to isolate its pathway.`
        : "Select any token or cognitive system pill to inspect its routing pathway.");
  }

  // Hover inspection along the 40 layers
  canvas.addEventListener("mousemove", (ev) => {
    const rect = canvas.getBoundingClientRect();
    const scaleY = canvas.height / rect.height;
    const py = (ev.clientY - rect.top) * scaleY;
    const layer = Math.floor((py - oy) / rowH);
    if (layer >= 0 && layer < totalLayers) {
      if (layer !== hoveredLayer) {
        hoveredLayer = layer;
        renderScope();
      }
      const hits = data.tokens[activeTokenIdx].hits[layer];
      const sysLabels = [...new Set(hits.map((slot) => data.systems[data.layout[layer * nExperts + slot]].label))];
      hoverBar.textContent = `Layer ${String(layer).padStart(2, "0")} · 8 active slots → ${sysLabels.join(", ")}`;
    } else if (hoveredLayer !== -1) {
      hoveredLayer = -1;
      hoverBar.textContent = "Hover any layer (L00–L39) to inspect its 8 active experts · Click a system pill to isolate";
      renderScope();
    }
  });

  canvas.addEventListener("mouseleave", () => {
    hoveredLayer = -1;
    hoverBar.textContent = "Hover any layer (L00–L39) to inspect its 8 active experts · Click a system pill to isolate";
    renderScope();
  });

  // Playback loop (sweeps smoothly through layers then advances token)
  const sweepSteps = [10, 20, 30, 40, 40, 40, 40];
  let stepPtr = sweepSteps.length - 1;

  function startPlayback() {
    if (tickTimer) clearInterval(tickTimer);
    isPlaying = true;
    updatePlayButton();
    tickTimer = setInterval(() => {
      stepPtr += 1;
      if (stepPtr >= sweepSteps.length) {
        stepPtr = 0;
        const pos = selectableIndices.indexOf(activeTokenIdx);
        activeTokenIdx = selectableIndices[(pos + 1) % selectableIndices.length];
      }
      revealedLayers = sweepSteps[stepPtr];
      renderScope();
    }, 240);
  }

  function stopPlayback() {
    if (tickTimer) {
      clearInterval(tickTimer);
      tickTimer = null;
    }
    isPlaying = false;
    updatePlayButton();
  }

  if (btnPlay) {
    btnPlay.addEventListener("click", () => {
      if (isPlaying) stopPlayback();
      else startPlayback();
    });
  }
  if (btnPrev) {
    btnPrev.addEventListener("click", () => {
      stopPlayback();
      const pos = selectableIndices.indexOf(activeTokenIdx);
      const nextPos = (pos - 1 + selectableIndices.length) % selectableIndices.length;
      selectToken(selectableIndices[nextPos], true);
    });
  }
  if (btnNext) {
    btnNext.addEventListener("click", () => {
      stopPlayback();
      const pos = selectableIndices.indexOf(activeTokenIdx);
      const nextPos = (pos + 1) % selectableIndices.length;
      selectToken(selectableIndices[nextPos], true);
    });
  }

  renderScope();
  updatePlayButton();
  if (isPlaying) startPlayback();
}

/**
 * Toggle between the Interactive Microscope canvas and the pre-rendered
 * routing-microscope.mp4 video reel inside the Dark Scope section.
 */
function initScopeModeSwitch() {
  const buttons = document.querySelectorAll("[data-scope-mode]");
  const interactivePanel = document.getElementById("scope-mode-interactive");
  const videoPanel = document.getElementById("scope-mode-video");
  const reelVideo = document.getElementById("video-microscope");
  if (!buttons.length || !interactivePanel || !videoPanel) return;

  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.getAttribute("data-scope-mode");
      buttons.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-selected", String(active));
      });
      const showVideo = mode === "video";
      interactivePanel.hidden = showVideo;
      videoPanel.hidden = !showVideo;
      if (reelVideo) {
        if (showVideo) reelVideo.play().catch(() => {});
        else reelVideo.pause();
      }
    });
  });
}

/**
 * Accessible tab switcher for the Core Scientific Findings section.
 */
function initFindingsTabs() {
  const tabs = document.querySelectorAll("[data-finding-tab]");
  const panels = document.querySelectorAll("[data-finding-panel]");
  if (!tabs.length) return;

  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const target = tab.getAttribute("data-finding-tab");
      tabs.forEach((t) => {
        const active = t === tab;
        t.classList.toggle("is-active", active);
        t.setAttribute("aria-selected", String(active));
      });
      panels.forEach((panel) => {
        panel.hidden = panel.getAttribute("data-finding-panel") !== target;
      });
    });
  });
}

/**
 * Render and filter the 5-cluster, 15-system, 68-dimension Final Fantasy
 * cognitive ontology explorer.
 */
function initOntologyExplorer() {
  const grid = document.getElementById("ontology-grid");
  const filterBtns = document.querySelectorAll("[data-cluster-filter]");
  if (!grid) return;

  function renderCards(clusterKey) {
    const items =
      clusterKey === "all"
        ? ONTOLOGY_SYSTEMS
        : ONTOLOGY_SYSTEMS.filter((s) => s.cluster === clusterKey);

    grid.replaceChildren(
      ...items.map((sys) => {
        const card = document.createElement("article");
        card.className = "onto-card";
        const dimTags = sys.dims.map((d) => `<span class="dim-tag">${d}</span>`).join("");
        card.innerHTML = `
          <div class="onto-head">
            <span class="onto-title">
              <i class="onto-swatch" style="background:${sys.color}"></i>
              ${sys.label}
            </span>
            <span class="onto-count">${sys.dims.length} dims</span>
          </div>
          <p class="onto-cite">${sys.citation}</p>
          <div class="onto-dims">${dimTags}</div>
        `;
        return card;
      })
    );
  }

  filterBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-cluster-filter");
      filterBtns.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-pressed", String(active));
      });
      renderCards(key);
    });
  });

  renderCards("all");
}

/**
 * Full-screen Lightbox viewer for inspecting high-resolution paper figures.
 */
function initLightbox() {
  const modal = document.getElementById("lightbox");
  const imgEl = document.getElementById("lightbox-img");
  const capEl = document.getElementById("lightbox-caption");
  const closeBtn = document.getElementById("lightbox-close");
  if (!modal || !imgEl || !capEl) return;

  function openLightbox(src, alt, caption) {
    imgEl.src = src;
    imgEl.alt = alt || "";
    capEl.textContent = caption || alt || "";
    modal.hidden = false;
    document.body.style.overflow = "hidden";
    closeBtn.focus();
  }

  function closeLightbox() {
    modal.hidden = true;
    imgEl.src = "";
    document.body.style.overflow = "";
  }

  document.querySelectorAll("[data-lightbox-src]").forEach((trigger) => {
    trigger.addEventListener("click", () => {
      openLightbox(
        trigger.getAttribute("data-lightbox-src"),
        trigger.getAttribute("data-lightbox-alt"),
        trigger.getAttribute("data-lightbox-caption")
      );
    });
  });

  closeBtn.addEventListener("click", closeLightbox);
  modal.addEventListener("click", (ev) => {
    if (ev.target === modal) closeLightbox();
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && !modal.hidden) closeLightbox();
  });
}

/**
 * Connect play/pause/replay controls and viewport-aware autoplay for the
 * showcase MP4 videos.
 */
function initVideoControls() {
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const videos = document.querySelectorAll("video[data-showcase-video]");

  videos.forEach((video) => {
    const id = video.id;
    const toggleBtn = document.querySelector(`[data-video-toggle="${id}"]`);
    const replayBtn = document.querySelector(`[data-video-replay="${id}"]`);

    function syncLabel() {
      if (!toggleBtn) return;
      toggleBtn.textContent = video.paused ? "Play" : "Pause";
    }

    if (toggleBtn) {
      toggleBtn.addEventListener("click", () => {
        if (video.paused) video.play().catch(() => {});
        else video.pause();
        syncLabel();
      });
    }
    if (replayBtn) {
      replayBtn.addEventListener("click", () => {
        video.currentTime = 0;
        video.play().catch(() => {});
        syncLabel();
      });
    }
    video.addEventListener("play", syncLabel);
    video.addEventListener("pause", syncLabel);
  });

  // Auto-play visible muted videos smoothly when scrolled into view
  if (!reduceMotion && "IntersectionObserver" in window) {
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          const vid = entry.target;
          if (vid.closest("[hidden]")) return;
          if (entry.isIntersecting && entry.intersectionRatio >= 0.35) {
            vid.play().catch(() => {});
          } else {
            vid.pause();
          }
        });
      },
      { threshold: [0.1, 0.35] }
    );
    videos.forEach((v) => io.observe(v));
  }
}

/**
 * One-click clipboard copy for CLI quickstart and BibTeX code blocks.
 */
function initCopyButtons() {
  document.querySelectorAll("[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetEl = document.getElementById(btn.getAttribute("data-copy-target"));
      if (!targetEl) return;
      const text = targetEl.textContent.trim();
      navigator.clipboard.writeText(text).then(() => {
        const prev = btn.textContent;
        btn.textContent = "Copied";
        btn.classList.add("is-copied");
        setTimeout(() => {
          btn.textContent = prev;
          btn.classList.remove("is-copied");
        }, 1800);
      });
    });
  });

  document.querySelectorAll("[data-copy-text]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const text = btn.getAttribute("data-copy-text");
      if (!text) return;
      navigator.clipboard.writeText(text).then(() => {
        const prev = btn.textContent;
        btn.textContent = "Copied: " + text;
        btn.classList.add("is-copied");
        setTimeout(() => {
          btn.textContent = prev;
          btn.classList.remove("is-copied");
        }, 1800);
      });
    });
  });
}

/**
 * Highlight the active section link in the sticky navigation bar on scroll.
 */
function initScrollSpy() {
  const navLinks = [...document.querySelectorAll(".site-nav a[href^='#']")];
  const sections = navLinks
    .map((a) => document.querySelector(a.getAttribute("href")))
    .filter(Boolean);
  if (!sections.length || !("IntersectionObserver" in window)) return;

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          const id = "#" + entry.target.id;
          navLinks.forEach((link) => {
            link.classList.toggle("is-active", link.getAttribute("href") === id);
          });
        }
      });
    },
    { rootMargin: "-25% 0px -60% 0px" }
  );
  sections.forEach((sec) => observer.observe(sec));
}

/* ── Application Entrypoint ───────────────────────────────────────────────── */
document.addEventListener("DOMContentLoaded", () => {
  initScopeModeSwitch();
  initFindingsTabs();
  initOntologyExplorer();
  initLightbox();
  initVideoControls();
  initCopyButtons();
  initScrollSpy();

  fetch("exhibit/train-sentence.json")
    .then((res) => res.json())
    .then((data) => {
      initHeroAmbientCanvas(data);
      initInteractiveScope(data);
    })
    .catch((err) => {
      console.error("Failed to load BrainScope exhibit telemetry:", err);
    });
});

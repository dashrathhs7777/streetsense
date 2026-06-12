import { Fragment, useEffect, useLayoutEffect, useRef, useState } from "react";

import {
  ARCHITECTURE,
  BASELINE_VS_TRAINED,
  CONFUSION_MATRIX,
  DETECTION_CLASSES,
} from "../../data/stats.js";
import { gsap } from "../../lib/gsap.js";
import "./model-analytics.css";

export default function ModelAnalytics() {
  const rootRef = useRef(null);
  const [head, setHead] = useState("dense");
  const firstRender = useRef(true);

  // ── scroll-in animations ─────────────────────────────────────────────
  useLayoutEffect(() => {
    const ctx = gsap.context(() => {
      gsap.from(".ana-head > *", {
        y: 40,
        opacity: 0,
        stagger: 0.12,
        duration: 0.8,
        ease: "power3.out",
        scrollTrigger: { trigger: ".ana-head", start: "top 85%", once: true },
      });

      // pipeline: nodes rise in, connectors draw, then the pulse loops
      gsap.from(".arch-node", {
        y: 26,
        opacity: 0,
        stagger: 0.09,
        duration: 0.6,
        ease: "power3.out",
        scrollTrigger: { trigger: ".arch-flow", start: "top 82%", once: true },
      });
      gsap.from(".arch-link", {
        scaleX: 0,
        transformOrigin: "left center",
        stagger: 0.09,
        duration: 0.5,
        ease: "power2.out",
        scrollTrigger: { trigger: ".arch-flow", start: "top 82%", once: true },
      });
      gsap.fromTo(
        ".arch-pulse",
        { left: "1%", opacity: 0 },
        {
          left: "98%",
          opacity: 1,
          duration: 3.4,
          ease: "none",
          repeat: -1,
          repeatDelay: 0.6,
          delay: 1.2,
          scrollTrigger: { trigger: ".arch-flow", start: "top 85%" },
        },
      );

      // confusion matrix: cells cascade in
      gsap.from(".cm-cell", {
        opacity: 0,
        scale: 0.6,
        stagger: { each: 0.03, grid: [5, 5], from: "start" },
        duration: 0.4,
        ease: "power2.out",
        scrollTrigger: { trigger: ".cm-grid", start: "top 82%", once: true },
      });

      // comparison bars grow to their value
      gsap.utils.toArray(".cmp-fill").forEach((el) => {
        gsap.fromTo(
          el,
          { width: 0 },
          {
            width: `${el.dataset.w}%`,
            duration: 1.1,
            ease: "power3.out",
            scrollTrigger: { trigger: el, start: "top 92%", once: true },
          },
        );
      });
    }, rootRef);
    return () => ctx.revert();
  }, []);

  // ── animate the swapped tail when switching Dense ↔ LSTM ─────────────
  useEffect(() => {
    if (firstRender.current) {
      firstRender.current = false;
      return;
    }
    const ctx = gsap.context(() => {
      gsap.from(".arch-node.is-tail", {
        y: 14,
        opacity: 0,
        stagger: 0.06,
        duration: 0.45,
        ease: "power2.out",
      });
    }, rootRef);
    return () => ctx.revert();
  }, [head]);

  const nodes = [
    ...ARCHITECTURE.shared.map((n) => ({ ...n, tail: false })),
    ...ARCHITECTURE[head].map((n) => ({ ...n, tail: true })),
  ];

  return (
    <section ref={rootRef} id="analytics" className="section">
      <div className="ana-head stats-head" style={{ marginBottom: "1rem" }}>
        <p className="section-kicker">Model Analytics</p>
        <h2 className="section-title gradient-text">Under the Hood.</h2>
        <p>
          The full inference pipeline, the real confusion matrix, and the
          baseline experiment that justifies training a head at all.
        </p>
      </div>

      {/* ── 1. Architecture pipeline ───────────────────────────────── */}
      <div className="ana-block">
        <div className="ana-block-title">
          <h3>Architecture</h3>
          <span>watch one clip flow through</span>
        </div>

        <div className="arch-switch" role="group" aria-label="Classification head">
          {["dense", "lstm"].map((m) => (
            <button
              key={m}
              type="button"
              className={head === m ? "is-active" : ""}
              onClick={() => setHead(m)}
              data-hover
            >
              {m === "dense" ? "Dense Head · 296k" : "LSTM Head · 599k"}
            </button>
          ))}
        </div>

        <div className="arch-flow glass glow-edge">
          <div className="arch-pulse" />
          {nodes.map((n, i) => (
            <Fragment key={`${head}-${n.label}`}>
              {i > 0 && <div className="arch-link" />}
              <div
                className={[
                  "arch-node",
                  n.frozen ? "is-frozen" : "",
                  n.out ? "is-out" : "",
                  n.tail ? "is-tail" : "",
                  n.tail && i === 3 ? "is-trained-zone" : "",
                ].join(" ")}
              >
                {n.frozen && <span className="node-tag">Frozen</span>}
                {n.tail && i === 3 && <span className="node-tag">Trained</span>}
                <div className="node-label">{n.label}</div>
                <div className="node-sub">{n.sub}</div>
                <span className="node-shape">{n.shape}</span>
              </div>
            </Fragment>
          ))}
        </div>
        <p className="arch-note">
          YAMNet never updates — only the head learns. That's why training
          takes minutes on a laptop CPU instead of weeks on a TPU cluster.
        </p>
      </div>

      {/* ── 2 + 3. Accuracy diagrams side by side ──────────────────── */}
      <div className="ana-block ana-duo">
        <div className="cm-wrap glass glow-edge">
          <div className="ana-block-title" style={{ marginBottom: 0 }}>
            <h3>Confusion Matrix</h3>
            <span>test set · n = 300</span>
          </div>

          <div className="cm-grid">
            <div className="cm-corner">true ↓</div>
            {DETECTION_CLASSES.map((c) => (
              <div key={c.id} className="cm-collabel">
                {c.short}
              </div>
            ))}
            {CONFUSION_MATRIX.map((row, r) => {
              const total = row.reduce((a, b) => a + b, 0);
              return (
                <Fragment key={DETECTION_CLASSES[r].id}>
                  <div className="cm-rowlabel">{DETECTION_CLASSES[r].short}</div>
                  {row.map((v, c) => {
                    const diag = r === c;
                    const alpha = total ? v / total : 0;
                    return (
                      <div
                        key={c}
                        className={[
                          "cm-cell",
                          diag && v > 0 ? "is-diag" : "",
                          !diag && v > 0 ? "is-err" : "",
                        ].join(" ")}
                        style={
                          diag && v > 0
                            ? { background: `rgba(245,245,244,${0.25 + 0.75 * alpha})` }
                            : undefined
                        }
                        data-tip={`${DETECTION_CLASSES[r].label} → ${DETECTION_CLASSES[c].label} · ${v} clip${v === 1 ? "" : "s"} (${total ? Math.round((v / total) * 100) : 0}%)`}
                      >
                        {v > 0 ? v : "·"}
                      </div>
                    );
                  })}
                </Fragment>
              );
            })}
          </div>

          <p className="cm-caption">
            <span className="err-key" />
            red = misclassification. Only 2 of 300 test clips were wrong — one
            car horn and one clock alarm, both mistaken for ambient.
          </p>
        </div>

        <div className="cmp-wrap glass glow-edge">
          <div className="ana-block-title" style={{ marginBottom: 0 }}>
            <h3>Do we even need training?</h3>
            <span>rules vs trained · same test split</span>
          </div>

          <div className="cmp-legend">
            <span>
              <i style={{ background: "var(--border-strong)" }} />
              YAMNet rules (no training)
            </span>
            <span>
              <i style={{ background: "var(--text)" }} />
              Trained Dense head
            </span>
          </div>

          {BASELINE_VS_TRAINED.map((row) => (
            <div key={row.label} className={`cmp-row ${row.overall ? "is-overall" : ""}`}>
              <div className="cmp-label">
                <span>{row.label}</span>
                {row.gap && <span className="cmp-gap">{row.gap}</span>}
              </div>
              <div className="cmp-track">
                <span className="cmp-fill is-rules" data-w={row.rules} />
              </div>
              <div className="cmp-track">
                <span className="cmp-fill is-trained" data-w={row.trained} />
              </div>
              <div className="cmp-vals">
                <span>rules {row.rules}%</span>
                <span className="v-trained">trained {row.trained}%</span>
              </div>
            </div>
          ))}

          <p className="cm-caption" style={{ marginTop: "1.2rem" }}>
            Identical on every emergency class — the whole 10-point gap is the
            ambient class. The head's real contribution is suppressing false
            alarms on 1,840 everyday sounds.
          </p>
        </div>
      </div>
    </section>
  );
}

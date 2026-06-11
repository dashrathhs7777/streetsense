import { useLayoutEffect, useRef } from "react";

import { HEADLINE_STATS, MODELS } from "../../data/stats.js";
import { gsap } from "../../lib/gsap.js";
import "./model-stats.css";

/** GSAP count-up: animates every [data-count] from 0 when it scrolls in. */
function attachCountUps(scope) {
  scope.querySelectorAll("[data-count]").forEach((el) => {
    const target = parseFloat(el.dataset.count);
    const decimals = parseInt(el.dataset.decimals ?? "0", 10);
    const suffix = el.dataset.suffix ?? "";
    const state = { val: 0 };

    gsap.to(state, {
      val: target,
      duration: 1.6,
      ease: "power2.out",
      scrollTrigger: { trigger: el, start: "top 88%", once: true },
      onUpdate() {
        el.textContent = state.val.toFixed(decimals) + suffix;
      },
    });
  });
}

export default function ModelStats() {
  const rootRef = useRef(null);

  useLayoutEffect(() => {
    const ctx = gsap.context(() => {
      // section heading slides up
      gsap.from(".stats-head > *", {
        y: 40,
        opacity: 0,
        stagger: 0.12,
        duration: 0.8,
        ease: "power3.out",
        scrollTrigger: { trigger: ".stats-head", start: "top 85%", once: true },
      });

      // ribbon items pop in
      gsap.from(".ribbon-item", {
        y: 50,
        opacity: 0,
        stagger: 0.1,
        duration: 0.7,
        ease: "power3.out",
        scrollTrigger: { trigger: ".stats-ribbon", start: "top 85%", once: true },
      });

      // model cards fly in from alternating edges with a motion-blur skew
      gsap.utils.toArray(".model-card").forEach((card, i) => {
        const fromLeft = i % 2 === 0;
        gsap.from(card, {
          x: fromLeft ? -160 : 160,
          opacity: 0,
          skewX: fromLeft ? 6 : -6,
          duration: 1,
          ease: "power3.out",
          scrollTrigger: { trigger: card, start: "top 82%", once: true },
        });
      });

      // slow parallax drift between the two cards while scrolling through
      gsap.to(".stats-vs", {
        rotate: 180,
        scrollTrigger: {
          trigger: ".stats-grid",
          start: "top bottom",
          end: "bottom top",
          scrub: 1,
        },
      });

      attachCountUps(rootRef.current);
    }, rootRef);

    return () => ctx.revert();
  }, []);

  return (
    <section ref={rootRef} id="models" className="section stats">
      <div className="stats-head">
        <p className="section-kicker">Model Architecture</p>
        <h2 className="section-title gradient-text">Two Heads. One Backbone.</h2>
        <p>
          A frozen YAMNet extracts 1024-dim acoustic embeddings. Two trained
          classification heads compete on top of it.
        </p>
      </div>

      <div className="stats-ribbon">
        {HEADLINE_STATS.map((s) => (
          <div key={s.label} className="ribbon-item glass glow-edge">
            <div
              className="num"
              data-count={s.value}
              data-decimals={s.decimals}
              data-suffix={s.suffix}
            >
              0
            </div>
            <div className="label">{s.label}</div>
            <div className="note">{s.note}</div>
          </div>
        ))}
      </div>

      <div className="stats-grid" style={{ position: "relative" }}>
        {MODELS.map((m) => (
          <article
            key={m.id}
            className={`model-card glass glow-edge ${m.id === "lstm" ? "is-lstm" : ""}`}
            data-hover
          >
            <h3 className="model-name">{m.name}</h3>
            <p className="model-tagline">{m.tagline}</p>
            <code className="model-arch">{m.architecture}</code>

            <div className="metric-grid">
              {m.metrics.map((metric) => (
                <div key={metric.label} className="metric">
                  <div
                    className="metric-value"
                    data-count={metric.value}
                    data-decimals={metric.decimals}
                    data-suffix={metric.suffix}
                  >
                    0
                  </div>
                  <div className="metric-label">{metric.label}</div>
                </div>
              ))}
            </div>
          </article>
        ))}
        <div className="stats-vs" aria-hidden="true">
          VS
        </div>
      </div>
    </section>
  );
}

import { useLayoutEffect, useRef } from "react";

import { DETECTION_CLASSES } from "../../data/stats.js";
import { gsap } from "../../lib/gsap.js";

/**
 * Placeholder for the 3D embedding constellation (Section 4).
 * Next iteration: Three.js point cloud of the real PCA-projected
 * embeddings (data/X_embeddings.npy → JSON), drag-to-rotate, with a
 * scroll-scrubbed camera fly-through.
 */
export default function DataGalaxy() {
  const rootRef = useRef(null);

  useLayoutEffect(() => {
    const ctx = gsap.context(() => {
      gsap.from(".galaxy-chip", {
        scale: 0.6,
        opacity: 0,
        stagger: 0.08,
        duration: 0.6,
        ease: "back.out(1.7)",
        scrollTrigger: { trigger: rootRef.current, start: "top 75%", once: true },
      });
    }, rootRef);
    return () => ctx.revert();
  }, []);

  return (
    <section ref={rootRef} id="galaxy" className="section" style={{ textAlign: "center" }}>
      <p className="section-kicker">The Data Galaxy</p>
      <h2 className="section-title gradient-text">2000 Sounds. One Space.</h2>
      <p style={{ color: "var(--muted)", maxWidth: 560, margin: "0 auto 2.5rem" }}>
        Every clip becomes a glowing node in YAMNet's 1024-dimensional embedding
        space — emergency classes cluster away from the ambient cloud.
        Interactive 3D constellation coming in the next build.
      </p>
      <div style={{ display: "flex", gap: "0.8rem", justifyContent: "center", flexWrap: "wrap" }}>
        {DETECTION_CLASSES.map((c) => (
          <span
            key={c.id}
            className="galaxy-chip glass"
            data-hover
            style={{
              padding: "0.55rem 1.2rem",
              fontSize: "0.78rem",
              letterSpacing: "0.12em",
              textTransform: "uppercase",
              color: c.emergency ? "var(--text)" : "var(--muted)",
            }}
          >
            {c.label}
          </span>
        ))}
      </div>
    </section>
  );
}

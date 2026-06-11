import { useLayoutEffect, useRef } from "react";

import { gsap } from "../../lib/gsap.js";
import WaveformCanvas from "./WaveformCanvas.jsx";
import "./hero.css";

const TITLE = "AUDIO AURA";

export default function Hero() {
  const rootRef = useRef(null);

  useLayoutEffect(() => {
    const ctx = gsap.context(() => {
      // ── entrance: letters rise out of the dark, then UI fades in ────
      gsap
        .timeline({ defaults: { ease: "power3.out" } })
        .from(".hero-title .char", {
          y: 90,
          opacity: 0,
          rotateX: -55,
          stagger: 0.05,
          duration: 1.1,
        })
        .from(
          [".hero-kicker", ".hero-subtitle", ".hero-cta"],
          { y: 28, opacity: 0, stagger: 0.15, duration: 0.8 },
          "-=0.5",
        )
        .from(".hero-scroll", { opacity: 0, duration: 0.6 }, "-=0.2");

      // ── parallax: background recedes slowly, content exits faster ───
      const scrub = {
        scrollTrigger: {
          trigger: rootRef.current,
          start: "top top",
          end: "bottom top",
          scrub: true,
        },
      };
      gsap.to(".hero-canvas", { yPercent: 28, scale: 1.12, opacity: 0.4, ...scrub });
      gsap.to(".hero-halo", { yPercent: 45, opacity: 0, ...scrub });
      gsap.to(".hero-content", { yPercent: -38, opacity: 0, ...scrub });
    }, rootRef);

    return () => ctx.revert();
  }, []);

  return (
    <header ref={rootRef} className="hero">
      <WaveformCanvas />
      <div className="hero-halo" />

      <div className="hero-content">
        <p className="hero-kicker section-kicker">Streetsense · On-Device ML</p>

        <h1 className="hero-title neon-text" aria-label={TITLE}>
          {TITLE.split("").map((ch, i) =>
            ch === " " ? (
              <span key={i} className="char space" />
            ) : (
              <span key={i} className="char" aria-hidden="true">
                {ch}
              </span>
            ),
          )}
        </h1>

        <p className="hero-subtitle">
          Smart Ambient <strong>Emergency Sound</strong> Detection
        </p>

        <div className="hero-cta">
          <a href="#live" className="neon-btn" data-hover>
            Initiate Detection
          </a>
        </div>
      </div>

      <div className="hero-scroll">Scroll</div>
    </header>
  );
}

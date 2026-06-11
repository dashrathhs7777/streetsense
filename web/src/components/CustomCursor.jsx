import { useEffect, useRef } from "react";

import { gsap } from "../lib/gsap.js";

/**
 * Glowing purple ring cursor. The dot snaps to the pointer; the ring
 * trails it with a softer easing for the "lag" feel. Anything matching
 * INTERACTIVE (or carrying data-hover) expands the ring on hover.
 */
const INTERACTIVE = "a, button, [data-hover]";

export default function CustomCursor() {
  const dotRef = useRef(null);
  const ringRef = useRef(null);

  useEffect(() => {
    // touch devices keep the native cursor
    if (window.matchMedia("(pointer: coarse)").matches) return undefined;

    document.body.classList.add("has-custom-cursor");
    const dot = dotRef.current;
    const ring = ringRef.current;

    const dotX = gsap.quickTo(dot, "x", { duration: 0.08, ease: "power2.out" });
    const dotY = gsap.quickTo(dot, "y", { duration: 0.08, ease: "power2.out" });
    const ringX = gsap.quickTo(ring, "x", { duration: 0.45, ease: "power3.out" });
    const ringY = gsap.quickTo(ring, "y", { duration: 0.45, ease: "power3.out" });

    const onMove = (e) => {
      dotX(e.clientX);
      dotY(e.clientY);
      ringX(e.clientX);
      ringY(e.clientY);
    };

    const onOver = (e) => {
      if (e.target.closest(INTERACTIVE)) ring.classList.add("is-hovering");
    };
    const onOut = (e) => {
      if (e.target.closest(INTERACTIVE)) ring.classList.remove("is-hovering");
    };

    window.addEventListener("mousemove", onMove);
    document.addEventListener("mouseover", onOver);
    document.addEventListener("mouseout", onOut);
    return () => {
      document.body.classList.remove("has-custom-cursor");
      window.removeEventListener("mousemove", onMove);
      document.removeEventListener("mouseover", onOver);
      document.removeEventListener("mouseout", onOut);
    };
  }, []);

  return (
    <>
      <div ref={ringRef} className="cursor-ring" />
      <div ref={dotRef} className="cursor-dot" />
    </>
  );
}

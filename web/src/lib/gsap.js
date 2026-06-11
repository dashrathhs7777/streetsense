// Single place where GSAP plugins get registered — import gsap from here
// everywhere so ScrollTrigger is always available.
import { gsap } from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";

gsap.registerPlugin(ScrollTrigger);

export { gsap, ScrollTrigger };

import { useEffect, useRef } from "react";
import * as THREE from "three";

/**
 * The hero background: an endless neon-purple topographic waveform.
 * A wireframe plane whose vertices ride layered sine waves, tilted
 * away from the camera and faded into black with fog so it reads as
 * a landscape rather than a chart.
 */
export default function WaveformCanvas() {
  const mountRef = useRef(null);

  useEffect(() => {
    const mount = mountRef.current;
    const scene = new THREE.Scene();
    scene.fog = new THREE.Fog(0x0a0a0a, 6, 30);

    const camera = new THREE.PerspectiveCamera(
      60,
      mount.clientWidth / mount.clientHeight,
      0.1,
      100,
    );
    camera.position.set(0, 2.2, 7.5);
    camera.lookAt(0, 0.4, 0);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(mount.clientWidth, mount.clientHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    mount.appendChild(renderer.domElement);

    // ── the grid ──────────────────────────────────────────────────────
    const COLS = 120;
    const ROWS = 80;
    const geometry = new THREE.PlaneGeometry(34, 22, COLS, ROWS);
    geometry.rotateX(-Math.PI / 2.15);

    const material = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      wireframe: true,
      transparent: true,
      opacity: 0.1,
    });
    const grid = new THREE.Mesh(geometry, material);
    scene.add(grid);

    // bright points riding the grid peaks
    const pointsMat = new THREE.PointsMaterial({
      color: 0xffffff,
      size: 0.04,
      transparent: true,
      opacity: 0.55,
    });
    const points = new THREE.Points(geometry, pointsMat);
    scene.add(points);

    const basePos = geometry.attributes.position.array.slice();

    let raf;
    let t = 0;
    const animate = () => {
      raf = requestAnimationFrame(animate);
      t += 0.012;
      const pos = geometry.attributes.position.array;
      for (let i = 0; i < pos.length; i += 3) {
        const x = basePos[i];
        const z = basePos[i + 2];
        // layered travelling waves — slow swell + fast ripple
        pos[i + 1] =
          Math.sin(x * 0.55 + t) * 0.45 +
          Math.sin(z * 0.85 + t * 1.6) * 0.35 +
          Math.sin((x + z) * 0.3 + t * 0.6) * 0.55;
      }
      geometry.attributes.position.needsUpdate = true;
      renderer.render(scene, camera);
    };
    animate();

    const onResize = () => {
      camera.aspect = mount.clientWidth / mount.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(mount.clientWidth, mount.clientHeight);
    };
    window.addEventListener("resize", onResize);

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", onResize);
      geometry.dispose();
      material.dispose();
      pointsMat.dispose();
      renderer.dispose();
      mount.removeChild(renderer.domElement);
    };
  }, []);

  return <div ref={mountRef} className="hero-canvas" aria-hidden="true" />;
}

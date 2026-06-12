import CustomCursor from "./components/CustomCursor.jsx";
import DataGalaxy from "./components/sections/DataGalaxy.jsx";
import Hero from "./components/sections/Hero.jsx";
import LiveDetection from "./components/sections/LiveDetection.jsx";
import ModelAnalytics from "./components/sections/ModelAnalytics.jsx";
import ModelStats from "./components/sections/ModelStats.jsx";

export default function App() {
  return (
    <>
      <CustomCursor />
      <main>
        <Hero />
        <LiveDetection />
        <ModelStats />
        <ModelAnalytics />
        <DataGalaxy />
      </main>
      <footer className="section" style={{ textAlign: "center", paddingBlock: "3rem" }}>
        <p className="section-kicker">Audio Aura · StreetSense</p>
        <p style={{ color: "var(--muted)", fontSize: "0.85rem", marginTop: "0.6rem" }}>
          YAMNet transfer learning · ESC-50 · on-device TFLite
        </p>
      </footer>
    </>
  );
}

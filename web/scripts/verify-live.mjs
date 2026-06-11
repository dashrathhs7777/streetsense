// E2E check of the live detection loop using Chrome's fake mic device.
//   node scripts/verify-live.mjs   (preview server + API must be running)
import puppeteer from "puppeteer-core";

const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";

const browser = await puppeteer.launch({
  executablePath: CHROME,
  headless: "new",
  args: [
    "--use-fake-ui-for-media-stream", // auto-grant mic permission
    "--use-fake-device-for-media-stream", // fake mic emits a test tone
    "--autoplay-policy=no-user-gesture-required",
  ],
  defaultViewport: { width: 1366, height: 950 },
});

const page = await browser.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));

await page.goto("http://localhost:4173", { waitUntil: "domcontentloaded" });
await new Promise((r) => setTimeout(r, 3500));
await page.screenshot({ path: "shot-hero.png" });

await page.evaluate(() =>
  document.getElementById("live").scrollIntoView({ behavior: "instant" }),
);
await new Promise((r) => setTimeout(r, 1500));
await page.screenshot({ path: "shot-live-idle.png" });

// click Start Detection
await page.evaluate(() => {
  const btn = [...document.querySelectorAll("button")].find((b) =>
    b.textContent.includes("Start Detection"),
  );
  btn?.click();
});

// wait for model warm-up + a few ticks
await new Promise((r) => setTimeout(r, 16000));
await page.screenshot({ path: "shot-live-running.png" });

const status = await page.evaluate(
  () => document.querySelector(".live-status-text")?.textContent,
);
const verdict = await page.evaluate(
  () => document.querySelector(".verdict-value")?.textContent,
);
const cards = await page.evaluate(
  () => document.querySelectorAll(".tick-card:not(.is-empty)").length,
);

console.log("status:", status);
console.log("verdict:", verdict);
console.log("history cards filled:", cards);
console.log("page errors:", errors.length ? errors : "none");
await browser.close();

// Dev utility: screenshot each section of the running preview server.
//   node scripts/shot.mjs
import puppeteer from "puppeteer-core";

const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const BASE = "http://localhost:4173";

const browser = await puppeteer.launch({
  executablePath: CHROME,
  headless: "new",
  args: ["--window-size=1366,900"],
  defaultViewport: { width: 1366, height: 900 },
});

const page = await browser.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));
page.on("console", (m) => {
  if (m.type() === "error") errors.push(m.text());
});

await page.goto(BASE, { waitUntil: "domcontentloaded" });
await new Promise((r) => setTimeout(r, 4000)); // fonts + three.js + entrance
await page.screenshot({ path: "shot-hero.png" });

for (const id of ["operator", "models", "galaxy"]) {
  await page.evaluate((sel) => {
    document.getElementById(sel).scrollIntoView({ behavior: "instant", block: "start" });
  }, id);
  await new Promise((r) => setTimeout(r, 2600)); // let entrances + count-ups finish
  await page.screenshot({ path: `shot-${id}.png` });
}

console.log("page errors:", errors.length ? errors : "none");
await browser.close();

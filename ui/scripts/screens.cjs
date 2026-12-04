// Walks the app's guided flow in a real browser and screenshots every step (the M8 check).
//
//   node ui/scripts/screens.cjs <images folder> --size "40 cm tall" [--url http://127.0.0.1:8723]
//        [--out ui/screens] [--generator placeholder] [--name vase] [--kind organic] [--preset ceramic]
//        [--type png|jpeg] [--gl gpu|swiftshader]   (default: the GPU on Windows, software elsewhere)
//
// Needs the app running (`i23d app --no-browser`) and Playwright (`npm i -g playwright`, or the cloud image's).
// It makes a new project through the UI, so it also tests upload, settings, the live run and saving.
const path = require("path");
const fs = require("fs");
const { chromium } = require("playwright");

function args() {
  const a = process.argv.slice(2), o = { url: "http://127.0.0.1:8723", out: "ui/screens", size: "40 cm tall" };
  for (let i = 0; i < a.length; i++) {
    if (a[i].startsWith("--")) o[a[i].slice(2)] = a[++i];
    else o.images = a[i];
  }
  if (!o.images) throw new Error("give a folder of 1-4 images");
  return o;
}

(async () => {
  const o = args();
  fs.mkdirSync(o.out, { recursive: true });
  const files = fs.readdirSync(o.images).filter((f) => /\.(png|jpe?g|webp)$/i.test(f)).sort().map((f) => path.join(o.images, f));
  const gl = o.gl ?? (process.platform === "win32" ? "gpu" : "swiftshader");
  const browser = await chromium.launch({
    args: gl === "gpu" ? ["--ignore-gpu-blocklist", "--enable-gpu"] : ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
  });
  const type = o.type === "jpeg" ? "jpeg" : "png";
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: Number(o.scale ?? 1) });
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  let n = 0;
  const shot = async (name) => {
    const f = path.join(o.out, `${String(++n).padStart(2, "0")}_${name}.${type === "jpeg" ? "jpg" : "png"}`);
    await page.waitForTimeout(400);
    await page.screenshot({ path: f, type, ...(type === "jpeg" ? { quality: 88 } : {}) });
    console.log("saved", f);
  };

  await page.goto(o.url);
  await page.getByRole("button", { name: "New object" }).waitFor();
  await shot("home");

  await page.getByRole("button", { name: "New object" }).click();
  await page.locator('input[type="file"][multiple]').setInputFiles(files);
  await page.getByText(/the shape comes from/).waitFor();
  await shot("images");

  await page.getByRole("button", { name: /Next: size/ }).click();
  await page.locator("#size").waitFor();
  if (o.name) await page.locator("#name").fill(o.name);
  await page.locator("#size").fill(o.size);
  await page.locator(".badge.ok").waitFor();
  if (o.kind === "organic") await page.getByRole("button", { name: /Organic/ }).click();
  if (o.preset) await page.locator(".chip", { hasText: o.preset }).click();
  if (o.generator) {
    await page.getByText("Advanced").click();
    await page.locator("select").first().selectOption(o.generator);
  }
  await shot("size_and_target");

  await page.getByRole("button", { name: /^Generate/ }).click();
  await page.locator(".stage-row").first().waitFor();
  // A screenshot mid-run, once a few stages are done.
  await page.locator(".stage-row.done").nth(3).waitFor({ timeout: 30 * 60e3 });
  await shot("generate_running");

  await page.waitForURL(/\/review$/, { timeout: 60 * 60e3 });
  await page.waitForFunction(() => document.body.dataset.viewerReady === "1", null, { timeout: 120e3 });
  await page.waitForTimeout(800);
  await shot("review_textured");
  for (const [mode, name] of [["Clay", "clay"], ["Wireframe", "wireframe"], ["UV checker", "uv_checker"]]) {
    await page.locator(".tool", { hasText: mode }).click();
    await shot(`review_${name}`);
  }
  await page.locator(".seg button", { hasText: "LOD2" }).click();
  await shot("review_wireframe_lod2");
  await page.locator(".seg button", { hasText: "LOD0" }).click();
  await page.locator(".tool", { hasText: "Textured" }).click();
  await page.locator(".seg button", { hasText: "Collision" }).click();
  await shot("review_collision");
  await page.locator(".seg button", { hasText: "Collision" }).click();
  await page.locator(".map").first().click();
  await shot("review_map_zoom");
  await page.locator(".lightbox").click();

  await page.getByRole("button", { name: /^Export/ }).click();
  await page.getByText("Save to folder").waitFor();
  await shot("export");
  await page.getByRole("button", { name: /Save files/ }).click();
  await page.getByText(/^Saved \d+ files to/).waitFor();
  await shot("export_saved");

  await page.goto(o.url);
  await page.locator(".recent-card").first().waitFor();
  await shot("home_with_project");

  console.log(errors.length ? "browser errors:\n" + errors.join("\n") : "no browser errors");
  await browser.close();
})().catch((e) => {
  console.error(e);
  process.exit(1);
});

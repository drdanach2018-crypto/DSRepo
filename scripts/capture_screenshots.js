// Drives the running app in a real browser and saves the user guide's screenshots.
//   streamlit run app.py --server.port 8599 &
//   node scripts/capture_screenshots.js http://localhost:8599 docs/screenshots
const path = require("path");
const fs = require("fs");
const { chromium } = require("playwright");

const [base = "http://localhost:8501", out = "docs/screenshots"] = process.argv.slice(2);
const samples = path.join(__dirname, "..", "sample_data");
fs.mkdirSync(out, { recursive: true });

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1360, height: 850 }, deviceScaleFactor: 2 });
  const problems = [];
  page.on("pageerror", (e) => problems.push(`page error: ${e.message}`));

  const settle = async () => {
    await page.waitForTimeout(700);
    await page.waitForFunction(() => !document.querySelector('[data-testid="stStatusWidget"]'), null, { timeout: 180000 });
    await page.waitForTimeout(700);
    const errors = await page.locator('[data-testid="stException"]').count();
    if (errors) throw new Error(await page.locator('[data-testid="stException"]').first().innerText());
  };
  const go = async (name) => {
    await page.locator('[data-testid="stSidebarNav"]').getByRole("link", { name, exact: true }).click();
    await settle();
  };
  const press = async (name) => {
    await page.getByRole("button", { name }).first().click();
    await settle();
  };
  const tab = async (name) => {
    await page.getByRole("tab", { name }).click();
    await settle();
  };
  // Scrolls so that `anchor` is near the top, then captures the window.
  const shot = async (name, anchor) => {
    if (anchor) await page.getByText(anchor, { exact: false }).first().evaluate((e) => e.scrollIntoView({ block: "start" }));
    else await page.evaluate(() => document.querySelector('[data-testid="stMain"]').scrollTo(0, 0));
    await page.waitForTimeout(500);
    await page.screenshot({ path: path.join(out, `${name}.png`) });
    console.log("saved", name);
  };
  const upload = async (file) => {
    await page.locator('input[type="file"]').first().setInputFiles(path.join(samples, file));
    await settle();
  };

  await page.goto(base);
  await settle();
  await upload("customer_churn.csv");
  await shot("01-upload");
  await press(/Analyse this file/);
  await shot("02-preview", "customer_churn.csv");
  await go("Profile");
  await shot("03-profile");
  await go("Explore");
  await shot("04-explore");
  await tab("Distributions");
  await shot("05-distribution", "Statistics");
  await tab("Correlation");
  await shot("06-correlation", "Statistics");
  await go("Prepare");
  await shot("07-prepare");
  await shot("08-before-after", "Before and after");
  await go("Task");
  await shot("09-task");
  await go("Train");
  await shot("10-train-setup");
  await press(/Train models/);
  await page.getByText("is the best model for").waitFor({ timeout: 300000 });
  await settle();
  await shot("11-train-result", "is the best model for");
  await go("Evaluate");
  await shot("12-evaluate");
  await go("Explain");
  await shot("13-importance");
  await tab("How features act");
  await shot("14-beeswarm");
  await tab("One prediction");
  await shot("15-single");
  await go("Saved models");
  await press(/Save to library/);
  await page.waitForTimeout(500);
  await shot("16-models");
  await go("Predict");
  await upload("customer_churn_new.csv");
  await press(/Generate predictions/);
  await shot("17-predict");
  await shot("18-predictions", "Column check");
  await go("Drift");
  await upload("customer_churn_drifted.csv");
  await shot("19-drift");
  await go("Report");
  await press(/Create report files/);
  await page.getByText("PDF report").waitFor({ timeout: 60000 });
  await shot("20-report");
  for (const label of ["HTML report", "PDF report", "Excel workbook", "CSV tables", "Charts"]) {
    const [download] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: new RegExp(label) }).click()]);
    const size = fs.statSync(await download.path()).size;
    console.log("downloaded", download.suggestedFilename(), size);
    if (size < 1000) throw new Error(`${label} is empty`);
    await settle();
  }

  for (const [label, target, button, name] of [
    [/Shoppers/, "Segments", /Find segments/, "21-segments"],
    [/Monthly sales/, "Forecast", /^.*Forecast$/, "22-forecast"],
  ]) {
    await go("Data");
    await tab("Try a sample");
    await page.locator('[data-testid="stSelectbox"]').filter({ hasText: "Sample dataset" }).locator('[data-baseweb="select"], input').first().click();
    await page.getByRole("option", { name: label }).click();
    await settle();
    await press(/Analyse this sample/);
    await go(target);
    await page.locator('[data-testid="stMain"]').getByRole("button", { name: button }).first().click();
    await page.getByText(name.startsWith("21") ? "Silhouette" : "Best method").first().waitFor({ timeout: 120000 });
    await settle();
    await shot(name, name.startsWith("21") ? "The groups are well separated" : "Best method");
  }
  await browser.close();
  if (problems.length) throw new Error(problems.join("\n"));
})().catch((e) => { console.error("FAILED", e.message); process.exit(1); });

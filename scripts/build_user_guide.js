// Builds docs/AutoDS_User_Guide.pptx from the screenshots and docs/guide_facts.json.
//   npm install pptxgenjs sharp jszip && node scripts/build_user_guide.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const sharp = require("sharp");

const DOCS = path.join(__dirname, "..", "docs");
const OUT = path.join(DOCS, "AutoDS_User_Guide.pptx");
const F = JSON.parse(fs.readFileSync(path.join(DOCS, "guide_facts.json"), "utf8"));
const n3 = (v) => v.toFixed(3);
const pct = (v) => `${Math.round(v * 100)}%`;

const THEME = {
  name: "AutoDS",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "191919", lt1: "FFFFFF", dk2: "0E3D7E", lt2: "EEF3FA",
    accent1: "257DE0", accent2: "F47230", accent3: "00B894", accent4: "F2A600", accent5: "6A4CE2", accent6: "5B6675",
    hlink: "1757AC", folHlink: "6A4CE2",
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 inches
pres.title = "AutoDS User Guide";
pres.author = "AutoDS";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const INK = C.text1, NAVY = C.text2, WHITE = C.background1, PALE = C.background2, BLUE = C.accent1, ORANGE = C.accent2, GREY = C.accent6;

pres.defineSlideMaster({
  title: "Cover",
  background: { color: THEME.colors.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.25, w: 5.3, h: 1.0, fontSize: 60, bold: true, color: WHITE, align: "left", margin: 0, valign: "top" }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: 0.7, y: 2.3, w: 5.2, h: 1.1, fontSize: 20, color: WHITE, margin: 0, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "Guide",
  background: { color: THEME.colors.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.4, w: 12.1, h: 0.75, fontSize: 36, bold: true, color: NAVY, align: "left", margin: 0, valign: "middle" }, text: "" } },
    { placeholder: { options: { name: "where", type: "body", x: 0.6, y: 1.15, w: 12.1, h: 0.4, fontSize: 16, color: GREY, margin: 0, valign: "middle" }, text: "" } },
    { text: { text: "AutoDS user guide", options: { x: 0.6, y: 7.02, w: 5, h: 0.3, fontSize: 10, color: GREY, margin: 0 } } },
  ],
  slideNumber: { x: 12.1, y: 7.02, w: 0.6, h: 0.3, fontSize: 10, color: GREY, align: "right" },
});

let section = "";
const startSection = (title) => { section = title; pres.addSection({ title }); };
const guide = (title, where, notes) => {
  const s = pres.addSlide({ masterName: "Guide", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  s.addText(where, { placeholder: "where" });
  s.addNotes(notes);
  return s;
};
const text = (s, value, o) => s.addText(value, { isTextBox: true, margin: 0, fontSize: 14, color: INK, valign: "top", ...o });
const rich = (parts) => parts.map((p) => (typeof p === "string" ? { text: p, options: {} } : { text: p.b, options: { bold: true } }));

// Numbered steps: a filled circle, a bold action, and one line of help.
const steps = (s, items, { x = 0.6, y = 1.85, w = 4.1, gap = 1.0 } = {}) =>
  items.forEach(([head, body], i) => {
    s.addText(String(i + 1), { shape: pres.ShapeType.ellipse, x, y: y + i * gap, w: 0.42, h: 0.42, fill: { color: BLUE }, color: WHITE, bold: true, fontSize: 14, align: "center", valign: "middle", margin: 0, objectName: `Step ${i + 1}` });
    text(s, [{ text: head, options: { bold: true, fontSize: 16, color: NAVY, breakLine: true } }, { text: body, options: { fontSize: 14 } }], { x: x + 0.58, y: y + i * gap - 0.02, w: w - 0.58, h: gap - 0.08 });
  });

// Crops a screenshot (in its own pixels) and fits it, top-aligned, in a box with a hairline frame.
const MAIN = { left: 700, top: 0, width: 1940, height: 1700 };
const shot = async (s, name, alt, box, crop = {}) => {
  const area = { ...MAIN, ...crop };
  const data = await sharp(path.join(DOCS, "screenshots", `${name}.png`)).extract(area).png({ palette: true, quality: 90 }).toBuffer();
  const scale = Math.min(box.w / area.width, box.h / area.height);
  const w = area.width * scale, h = area.height * scale;
  const x = box.right ? box.x + box.w - w : box.x;
  s.addShape(pres.ShapeType.rect, { x: x - 0.06, y: box.y - 0.06, w: w + 0.12, h: h + 0.12, fill: { color: WHITE }, line: { color: PALE, width: 1 }, shadow: { type: "outer", color: THEME.colors.dk2, opacity: 0.18, blur: 8, offset: 2, angle: 90 }, objectName: `${alt} frame` });
  s.addImage({ data: "image/png;base64," + data.toString("base64"), x, y: box.y, w, h, altText: alt, objectName: alt });
  return { x, y: box.y, w, h };
};
const card = (s, x, y, w, h, head, body) => {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.08, fill: { color: PALE }, objectName: `${head} card` });
  text(s, [{ text: head, options: { bold: true, fontSize: 16, color: NAVY, breakLine: true } }, { text: body, options: { fontSize: 14 } }], { x: x + 0.2, y: y + 0.13, w: w - 0.4, h: h - 0.22 });
};
const tableOf = (s, rows, o) => {
  const head = rows[0].map((t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY } } }));
  const body = rows.slice(1).map((r) => r.map((t, i) => ({ text: t, options: { bold: i === 0, color: INK } })));
  s.addTable([head, ...body], { fontSize: 14, valign: "middle", border: { type: "solid", pt: 0.75, color: THEME.colors.lt2 }, margin: [0.05, 0.1, 0.05, 0.1], ...o });
};

(async () => {
  startSection("Overview");
  {
    const s = pres.addSlide({ masterName: "Cover", sectionTitle: section });
    s.addText("AutoDS", { placeholder: "title" });
    s.addText("Intelligent Automated Data Science Platform. A user guide, from your first upload to predictions on new data.", { placeholder: "subtitle" });
    const points = ["Understands tables it has never seen", "Chooses, trains and explains suitable models", "Says so when a model is not justified", "Scores new files and watches for drift", "Exports PDF, HTML, Excel and CSV"];
    text(s, points.map((t, i) => ({ text: t, options: { bullet: { indent: 16 }, breakLine: i < points.length - 1, paraSpaceAfter: 9 } })), { x: 0.7, y: 3.85, w: 5.2, h: 2.4, fontSize: 18, color: WHITE });
    await shot(s, "11-train-result", "AutoDS comparing six models on the churn data", { x: 6.4, y: 1.3, w: 6.3, h: 5 }, { left: 0, width: 2720, height: 1700 });
    s.addNotes("AutoDS is a web app that runs in your browser. You give it a table and it does the steps a data scientist would: understand, clean, explore, model, test, explain and reuse. Every screenshot and number in this guide comes from running the finished app on the sample file customer_churn.csv, which is synthetic data.");
  }
  {
    const s = guide("How the parts work together", "The sidebar follows the same order: Understand, Model, Use", "The web app and the command line call the same workflow code, so they give the same results. The preprocessing is saved inside the model, which is why new data is treated exactly like the training data. The task detector can stop the flow before modelling when the data does not support it.");
    const lanes = [
      ["Understand", BLUE, [["Load", "Files into a table"], ["Profile", "Types and quality"], ["Clean", "Logged fixes"], ["Explore", "Statistics, charts"]]],
      ["Model", ORANGE, [["Detect task", "Or advise against"], ["AutoML", "Select and tune"], ["Evaluate", "Held-out rows"], ["Explain", "SHAP, importance"]]],
      ["Use", C.accent5, [["Save", "Model + preparation"], ["Predict", "Check, then score"], ["Drift", "Old against new"], ["Report", "PDF, HTML, Excel"]]],
    ];
    lanes.forEach(([name, colour, boxes], row) => {
      const y = 1.9 + row * 1.45;
      s.addText(name, { shape: pres.ShapeType.roundRect, rectRadius: 0.08, x: 0.6, y, w: 1.75, h: 1.0, fill: { color: colour }, color: WHITE, bold: true, fontSize: 18, align: "center", valign: "middle", margin: 0 });
      boxes.forEach(([head, body], i) => {
        const x = 2.75 + i * 2.55;
        s.addText([{ text: head, options: { bold: true, fontSize: 16, color: NAVY, breakLine: true } }, { text: body, options: { fontSize: 14, color: INK } }], { shape: pres.ShapeType.roundRect, rectRadius: 0.08, x, y, w: 2.15, h: 1.0, fill: { color: PALE }, align: "center", valign: "middle", margin: 0.04 });
        if (i < 3) s.addShape(pres.ShapeType.line, { x: x + 2.19, y: y + 0.5, w: 0.32, h: 0, line: { color: GREY, width: 1.75, endArrowType: "triangle" } });
      });
      if (row < 2) s.addShape(pres.ShapeType.line, { x: 1.475, y: y + 1.05, w: 0, h: 0.35, line: { color: GREY, width: 1.75, endArrowType: "triangle" } });
    });
    text(s, rich([{ b: "Clustering and forecasting " }, "replace AutoML when there is no target, or when the data is a regular timeline. ", { b: "One engine " }, "serves both the web app and the command line."]), { x: 0.6, y: 6.25, w: 12.1, h: 0.6, fontSize: 15 });
  }

  startSection("Understand your data");
  {
    const s = guide("Upload a dataset", "Sidebar: Understand > Data", "Delimiters, text encodings and decimal commas are detected. If an Excel workbook has several sheets, a list appears so you can choose one. The first 100 rows are shown exactly as read, so check them before going on. The Run the full analysis button further down the page does every recommended step in one go.");
    steps(s, [["Drop in your file", "Or open Try a sample to practise."], ["Press Analyse this file", "Types, quality and the likely task are worked out."], ["Check the preview", "Look at the first rows and the column names."], ["Press Run the full analysis", "Or go through the pages one at a time."]]);
    await shot(s, "02-preview", "The Data page after loading customer_churn.csv", { right: true, x: 5.1, y: 1.85, w: 7.6, h: 4.4 }, { top: 0, height: 1700, width: 1940 });
    text(s, rich([{ b: "Formats: " }, "CSV, TSV, TXT, XLSX, XLSM, JSON, JSON Lines, Parquet. Up to 200 MB."]), { x: 0.6, y: 6.1, w: 4.1, h: 0.7 });
  }
  {
    const s = guide("Check what AutoDS understood", "Sidebar: Understand > Profile", "Types come from the values and the column names. In the sample file, total_charges is stored as text such as $1,645.39 and is recognised as a number. customer_id is recognised as an identifier, so it is never used as a predictor. The notes column tells you when spellings were merged.");
    await shot(s, "03-profile", "The Profile page with detected column types", { x: 0.65, y: 1.85, w: 7.3, h: 4.95 }, { top: 60, height: 1330 });
    card(s, 8.35, 1.85, 4.35, 1.35, "Size and quality", `${F.rows.toLocaleString("en")} rows, ${F.columns} columns, plus missing cells and duplicate rows.`);
    card(s, 8.35, 3.4, 4.35, 1.35, "Variable types", "Numeric, categorical, boolean, date, text, identifier, constant or empty.");
    card(s, 8.35, 4.95, 4.35, 1.6, "Wrong type?", "At least 95% of a column's values must parse. Fix or rename the column in your file, then upload it again.");
  }
  {
    const s = guide("Explore patterns and relationships", "Sidebar: Understand > Explore", "The Statistics tab holds the summary tables. In Distributions you can split a chart by a category, for example age split by churn. Correlation uses Spearman for two numbers, the correlation ratio for a number and a category, and Cramer's V for two categories. The p-values are corrected for the number of pairs tested. Hover over any chart for exact values; the camera icon saves it as an image.");
    await shot(s, "05-distribution", "Distribution of age", { x: 0.65, y: 1.85, w: 5.8, h: 3.3 }, { top: 330, height: 1060 });
    await shot(s, "06-correlation", "Correlation heatmap", { x: 6.9, y: 1.85, w: 5.8, h: 3.3 }, { top: 90, height: 1060 });
    const y = 5.4, w = 3.85;
    card(s, 0.6, y, w, 1.2, "Statistics", "Centre, spread, skew and a normality check for every column.");
    card(s, 0.6 + w + 0.275, y, w, 1.2, "Distributions", "Histograms, bars and boxes, split by any category.");
    card(s, 0.6 + 2 * (w + 0.275), y, w, 1.2, "Correlation", "Strongest pairs across mixed types. Not proof of cause.");
  }
  {
    const s = guide("See how the data is prepared", "Sidebar: Understand > Prepare", "Cleaning happens once and is logged. The preprocessing plan is different: it is fitted on training rows only and saved with the model, so the test rows cannot influence it. Turn off Clip extreme outliers if the extremes matter to you, then train again. Scaling and power transforms apply to linear, nearest-neighbour and support vector models; tree models do not need them.");
    tableOf(s, [
      ["Problem", "What AutoDS does"],
      ["Missing values", "Median plus a \"was missing\" flag; a Missing category for text"],
      ["Outliers", "Clips values beyond 3 × IQR; a switch turns this off"],
      ["Skew and scale", "Yeo-Johnson transform, then standardisation"],
      ["Categories", "One-hot up to 12 levels, target encoding above"],
      ["Dates and text", "Calendar parts, days elapsed; word weights (TF-IDF)"],
    ], { x: 0.6, y: 1.85, w: 5.9, colW: [1.65, 4.25], rowH: 0.62 });
    text(s, rich([{ b: "Try it: " }, "pick a column under Before and after to see the effect. Here a long-tailed charge becomes symmetric. The spike is the filled gaps."]), { x: 0.6, y: 5.95, w: 5.9, h: 0.85 });
    await shot(s, "08-before-after", "total_charges before and after preparation", { x: 6.95, y: 1.85, w: 5.75, h: 4.9 }, { top: 90, height: 1200 });
  }

  startSection("Model");
  {
    const s = guide("Let AutoDS suggest the analysis", "Sidebar: Model > Task", "A target scores points for its name, for being the last column, for having two outcomes, and for how well a quick model can predict it. You can always choose another target on the Train page. With fewer than 50 rows AutoDS offers exploration only. It also warns about rare classes, about features that seem to leak the answer, and about identifiers that repeat.");
    await shot(s, "09-task", "The Task page recommending classification of churn", { x: 0.65, y: 1.85, w: 6.3, h: 4.95 }, { top: 60, height: 1500 });
    tableOf(s, [
      ["Suggested when", "Task"],
      ["Target has categories or few whole numbers", "Classification"],
      ["Target is a continuous number", "Regression"],
      ["No column looks like an outcome", "Clustering"],
      ["One row per regular date, 24 or more", "Forecasting"],
      ["Under 50 rows, or nothing usable", "Exploration only"],
    ], { x: 7.35, y: 1.85, w: 5.35, colW: [3.55, 1.8], rowH: 0.6 });
    text(s, rich([{ b: "Clustering " }, "runs on the Segments page and ", { b: "forecasting " }, "on the Forecast page. Both can be used whatever is suggested, if the data allows."]), { x: 7.35, y: 5.85, w: 5.35, h: 0.95 });
  }
  {
    const s = guide("Train and tune models automatically", "Sidebar: Model > Train", "Algorithms are chosen by the number of rows and features, and the page lists why each was used or skipped. Each candidate is cross-validated, and the leaders are tuned with a random search. Fast uses 3 folds and tunes 2 models, Balanced uses 5 folds and tunes 3, Thorough uses 5 folds and tunes 4. Open Features and validation to remove features, keep groups together, or test on the most recent dates.");
    steps(s, [["Confirm the target and task", "Both are filled in for you."], ["Choose the effort", "Fast, Balanced or Thorough."], ["Review features (optional)", "Suspected leaks start unselected."], ["Press Train models", "About 25 seconds for this example."]], { gap: 0.95 });
    await shot(s, "11-train-result", "Training result: logistic regression is best", { right: true, x: 5.1, y: 1.85, w: 7.6, h: 3.6 }, { top: 110, height: 1220 });
    const names = [["1. Select", "3 to 7 suitable algorithms"], ["2. Cross-validate", "3 or 5 folds"], ["3. Tune", "Random search on leaders"], ["4. Test once", "On 20% held-out rows"]];
    names.forEach(([head, body], i) => {
      const x = 0.6 + i * 3.09;
      s.addText([{ text: head, options: { bold: true, fontSize: 15, color: NAVY, breakLine: true } }, { text: body, options: { fontSize: 14, color: INK } }], { shape: pres.ShapeType.homePlate, x, y: 5.85, w: 3.0, h: 0.95, fill: { color: PALE }, valign: "middle", margin: 10 });
    });
  }
  {
    const s = guide("Judge the model before you trust it", "Sidebar: Model > Evaluate", `The held-out rows are scored once, for the winning model only. Here ROC AUC is ${n3(F.test)} with a 95% interval from ${n3(F.interval[0])} to ${n3(F.interval[1])}, against ${n3(F.baseline)} for guessing. Accuracy alone would flatter this model: at a threshold of 0.50 it finds only ${pct(F.metrics.recall)} of customers who churn. Lower the threshold slider on the page to catch more of them, at the cost of more false alarms. For regression the page shows R squared, RMSE, MAE, predicted against actual values, and residuals.`);
    s.addChart(pres.charts.BAR, [
      { name: "Cross-validation", labels: F.leaderboard.map((m) => m.model), values: F.leaderboard.map((m) => +n3(m.cv_score)) },
      { name: "Training rows", labels: F.leaderboard.map((m) => m.model), values: F.leaderboard.map((m) => +n3(m.train_score)) },
    ], {
      x: 0.6, y: 1.75, w: 6.6, h: 3.75, barDir: "bar", barGrouping: "clustered", barGapWidthPct: 45, chartColors: [BLUE, ORANGE],
      showTitle: true, title: "ROC AUC by model: a wide gap means overfitting", titleFontSize: 14, titleColor: INK, titleFontFace: "+mn-lt",
      showLegend: true, legendPos: "b", legendFontSize: 12, legendColor: INK, legendFontFace: "+mn-lt",
      catAxisOrientation: "maxMin", catAxisLabelColor: INK, catAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt", catGridLine: { style: "none" },
      valAxisMinVal: 0.5, valAxisMaxVal: 1, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", valAxisLabelColor: GREY, valAxisLabelFontSize: 12, valAxisLabelFontFace: "+mn-lt", valGridLine: { color: "E7E7E7", size: 0.75 },
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 11, dataLabelColor: INK, dataLabelFontFace: "+mn-lt",
      altText: "Cross-validation and training ROC AUC for six models",
    });
    await shot(s, "12-evaluate", "The Evaluate page", { x: 7.6, y: 1.85, w: 5.1, h: 3.6 }, { top: 60, height: 1360 });
    const w = 3.85, y = 5.75, h = 0.95;
    card(s, 0.6, y, w, h, "Classification", "ROC AUC, precision, recall, F1");
    card(s, 0.6 + w + 0.275, y, w, h, "Regression", "R², RMSE, MAE, residuals");
    card(s, 0.6 + 2 * (w + 0.275), y, w, h, "Overfitting", "Green, amber or red verdict");
  }
  {
    const s = guide("Understand why the model decides", "Sidebar: Model > Explain", `Permutation importance asks how much worse the model gets when a column is shuffled. SHAP values share out each prediction among the columns. In the example the model relies most on ${F.importance.join(", ")}. These describe the model, not the cause of churn, and columns that carry the same information share the credit.`);
    await shot(s, "14-beeswarm", "SHAP values for every feature", { x: 0.65, y: 1.85, w: 5.8, h: 3.4 }, { top: 510, height: 1090 });
    await shot(s, "15-single", "Explanation of one prediction", { x: 6.9, y: 1.85, w: 5.8, h: 3.4 }, { top: 510, height: 1090 });
    card(s, 0.6, 5.45, 5.9, 1.2, "How features act", "Each dot is a customer. Dots to the right raise the predicted risk. Dark dots are high values.");
    card(s, 6.85, 5.45, 5.85, 1.2, "One prediction", "Pick a row. Blue bars push its prediction up and red bars push it down, from the average.");
  }

  startSection("Use the model");
  {
    const s = guide("Predict on new data", "Sidebar: Use > Predict", `The sample file customer_churn_new.csv has ${F.new_rows} customers the model never saw and no churn column. The app checks every expected column first. Names that differ only in capitals or punctuation are matched. If the missing columns carry more than half of the model's importance, prediction is blocked. If your file does contain the true answers, the page also reports accuracy.`);
    steps(s, [["Choose a model", "The current one, or one from your library."], ["Upload the new file", "Same columns; the target is not needed."], ["Read the column check", "Missing, unreadable and new values are listed."], ["Generate and download", "A CSV with predictions and probabilities."]], { gap: 0.95 });
    await shot(s, "17-predict", "The Predict page with 400 scored rows", { right: true, x: 5.1, y: 1.85, w: 7.6, h: 3.95 }, { top: 60, height: 1640 });
    text(s, rich([{ b: `Example: ${F.new_rows} new customers scored, ${F.new_yes} flagged as likely to churn. ` }, "The saved preprocessing is applied automatically, so do not clean the new file by hand."]), { x: 0.6, y: 6.05, w: 12.1, h: 0.7, fontSize: 15 });
  }
  {
    const s = guide("Save models and watch for drift", "Sidebar: Use > Saved models, and Use > Drift", `A model file contains the preprocessing, the expected columns, the test results and up to 5,000 training rows for drift checks, so treat it as confidential if your data is. Files are signed, and files signed by another installation are refused unless both use the same AUTODS_SIGNING_KEY. The drift example uses customer_churn_drifted.csv: monthly_charges has a PSI of ${F.drift_top[0].psi.toFixed(2)} and contract ${F.drift_top[1].psi.toFixed(2)}. Forecasts are recalculated each time and are not saved as models.`);
    await shot(s, "16-models", "The Saved models page", { x: 0.65, y: 1.85, w: 5.8, h: 3.35 }, { top: 60, height: 1120 });
    await shot(s, "19-drift", "The Drift page flagging two features", { x: 6.9, y: 1.85, w: 5.8, h: 3.35 }, { top: 740, height: 960 });
    card(s, 0.6, 5.45, 5.9, 1.2, "Save, then reuse", "Save to library or download the file. Later, pick it on the Predict page. No retraining is needed.");
    card(s, 6.85, 5.45, 5.85, 1.2, "Read the drift score (PSI)", "Under 0.10 is stable, from 0.10 moderate, from 0.25 major. When it is major, retrain on recent data.");
  }
  {
    const s = guide("Export a report", "Sidebar: Use > Report", "The report covers whatever you have run so far; the badges show what is included. The HTML report is one self-contained file that opens offline. The Excel workbook has one sheet per result. To save a single chart, use the camera icon that appears when you hover over it. Predictions are downloaded on the Predict page and also appear in the workbook.");
    await shot(s, "20-report", "The Report page with download buttons", { x: 0.65, y: 1.85, w: 6.5, h: 4.4 }, { top: 60, height: 1240 });
    tableOf(s, [
      ["File", "Best for"],
      ["PDF", "Printing and sending"],
      ["HTML", "Reading on screen, offline"],
      ["Excel", "Every table, one sheet each"],
      ["CSV (ZIP)", "Loading into other tools"],
      ["Charts (ZIP)", "PNG images for slides"],
    ], { x: 7.55, y: 1.85, w: 5.15, colW: [1.65, 3.5], rowH: 0.52 });
    text(s, [
      { text: "How to read it", options: { bold: true, fontSize: 16, color: NAVY, breakLine: true } },
      { text: "Start with the Summary. Compare the score with the naive guess, then read the limits at the end.", options: {} },
    ], { x: 7.55, y: 5.25, w: 5.15, h: 1.2 });
  }

  startSection("Practice and setup");
  {
    const s = guide("Worked example: who will leave?", "Files: sample_data/customer_churn.csv, then customer_churn_new.csv", `Follow these steps yourself with the sample files and the Balanced effort. The numbers should match. As an extra check, customer_churn_new_labelled.csv is a separate file that includes the true answers: on it the model scores ROC AUC ${n3(F.labelled_auc)} and accuracy ${pct(F.labelled_accuracy)}, at the low end of the interval that was estimated during training. The data is synthetic.`);
    const items = [
      ["Upload", `${F.rows.toLocaleString("en")} customers`, "Types found, 3 spellings merged, prices read as numbers"],
      ["Detect", "Classification", "churn chosen as the target, with reasons"],
      ["Train", F.best, "Won against five other algorithms"],
      ["Evaluate", `ROC AUC ${n3(F.test)}`, `Guessing scores ${n3(F.baseline)}; ${F.test_rows} held-out rows`],
      ["Explain", "Contract matters most", "Then support calls and sign-up date"],
      ["Predict", `${F.new_yes} of ${F.new_rows} flagged`, "On customers the model never saw"],
    ];
    items.forEach(([step, big, small], i) => {
      const x = 0.6 + (i % 3) * 4.125, y = 1.85 + Math.floor(i / 3) * 2.2;
      s.addShape(pres.ShapeType.roundRect, { x, y, w: 3.85, h: 1.95, rectRadius: 0.08, fill: { color: PALE }, objectName: `${step} card` });
      s.addText(String(i + 1), { shape: pres.ShapeType.ellipse, x: x + 0.2, y: y + 0.2, w: 0.42, h: 0.42, fill: { color: BLUE }, color: WHITE, bold: true, fontSize: 14, align: "center", valign: "middle", margin: 0 });
      text(s, step, { x: x + 0.75, y: y + 0.2, w: 2.9, h: 0.42, fontSize: 16, color: GREY, valign: "middle" });
      text(s, big, { x: x + 0.2, y: y + 0.72, w: 3.5, h: 0.48, fontSize: 22, bold: true, color: NAVY, valign: "middle" });
      text(s, small, { x: x + 0.2, y: y + 1.22, w: 3.5, h: 0.6 });
    });
    text(s, rich([{ b: "Does it hold up? " }, `On a second unseen file that includes the answers, the model scores ROC AUC ${n3(F.labelled_auc)}, at the low end of the expected ${n3(F.interval[0])} to ${n3(F.interval[1])}.`]), { x: 0.6, y: 6.3, w: 12.1, h: 0.5, fontSize: 15 });
  }
  {
    const s = guide("Install and run AutoDS", "You need Python 3.12 or 3.13, and Git", "On Windows, replace the activate line with .venv\\Scripts\\activate. The README also covers Docker and Streamlit Community Cloud. The app has no login, so put it behind your own sign-in before using confidential data on a shared server.");
    const code = ["git clone https://github.com/drdanach2018-crypto/DSRepo.git", "cd DSRepo", "python -m venv .venv", "source .venv/bin/activate", "pip install -r requirements.txt", "streamlit run app.py"];
    s.addShape(pres.ShapeType.roundRect, { x: 0.6, y: 1.85, w: 6.4, h: 2.65, rectRadius: 0.06, fill: { color: NAVY }, objectName: "Code panel" });
    text(s, code.map((line, i) => ({ text: line, options: { breakLine: i < code.length - 1 } })), { x: 0.85, y: 2.0, w: 6.0, h: 2.35, fontFace: "Courier New", fontSize: 12, color: WHITE, valign: "middle", paraSpaceAfter: 5 });
    text(s, [
      { text: "Then open ", options: {} }, { text: "http://localhost:8501", options: { bold: true, breakLine: true } },
      { text: "Main dependencies: ", options: { bold: true } }, { text: "Streamlit, pandas, scikit-learn, SHAP, statsmodels, Plotly, ReportLab.", options: { breakLine: true } },
      { text: "Without the browser: ", options: { bold: true } }, { text: "python -m autods run data.csv --out results", options: { fontFace: "Courier New", fontSize: 12 } },
    ], { x: 0.6, y: 4.75, w: 6.4, h: 1.5, paraSpaceAfter: 7 });
    tableOf(s, [
      ["If this happens", "Do this"],
      ["No matching distribution", "Use Python 3.12 or 3.13"],
      ["Port 8501 is in use", "Add --server.port 8502"],
      ["Training is slow", "Choose the Fast effort"],
      ["Model file is refused", "Set the same AUTODS_SIGNING_KEY"],
      ["Wrong column type", "Fix the values and upload again"],
    ], { x: 7.4, y: 1.85, w: 5.3, colW: [2.35, 2.95], rowH: 0.6 });
    text(s, [{ text: "Code, README and sample data: ", options: { bold: true } }, { text: "github.com/drdanach2018-crypto/DSRepo", options: { hyperlink: { url: "https://github.com/drdanach2018-crypto/DSRepo" } } }], { x: 0.6, y: 6.35, w: 12.1, h: 0.4, fontSize: 15 });
  }

  await pres.writeFile({ fileName: OUT });
  await applyColours();
  console.log("wrote", OUT);
})().catch((e) => { console.error(e); process.exit(1); });

// pptxgenjs cannot write theme colours, so they are put into the finished file here.
async function applyColours() {
  const JSZip = require(require.resolve("jszip", { paths: [path.dirname(require.resolve("pptxgenjs"))] }));
  const zip = await JSZip.loadAsync(fs.readFileSync(OUT));
  for (const name of Object.keys(zip.files).filter((f) => /ppt\/theme\/theme\d+\.xml$/.test(f))) {
    let xml = await zip.file(name).async("string");
    for (const [slot, hex] of Object.entries(THEME.colors)) {
      xml = xml.replace(new RegExp(`<a:${slot}>.*?</a:${slot}>`, "s"), `<a:${slot}><a:srgbClr val="${hex}"/></a:${slot}>`);
    }
    zip.file(name, xml.replace(/<a:clrScheme name="[^"]*"/, `<a:clrScheme name="${THEME.name}"`));
  }
  // Copy files only: folder entries make some cloud services refuse the presentation.
  const clean = new JSZip();
  for (const [name, entry] of Object.entries(zip.files)) if (!entry.dir) clean.file(name, await entry.async("nodebuffer"), { createFolders: false });
  fs.writeFileSync(OUT, await clean.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

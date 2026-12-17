const trainBox = document.getElementById("train");
const testBox = document.getElementById("test");
const result = document.getElementById("result");

function parseLines(value) {
  return value.split("\n").map((line) => line.trim()).filter(Boolean).map((line) => {
    const pipe = line.indexOf("|");
    if (pipe > 0 && pipe < 40) {
      return { label: line.slice(0, pipe).trim(), text: line.slice(pipe + 1).trim() };
    }
    return { text: line };
  });
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));
}

function leakTable(title, items, showSimilarity) {
  if (!items.length) return `<h2>${title}</h2><p>None found.</p>`;
  const rows = items.map((item) => `<tr><td>${item.train_index}</td><td>${item.test_index}</td>` +
    (showSimilarity ? `<td>${item.similarity}</td>` : "") +
    `<td>${escapeHtml(item.text)}</td></tr>`).join("");
  return `<h2>${title}</h2><table><tr><th>Train row</th><th>Test row</th>` +
    (showSimilarity ? "<th>Similarity</th>" : "") +
    `<th>Test text</th></tr>${rows}</table>`;
}

function render(report) {
  const exact = report.exact_leaks.count;
  const near = report.near_leaks.count;
  const personal = report.personal_data.test_rows;
  result.innerHTML = `
    <section class="cards">
      <div class="card ${report.score >= 75 ? "good" : "bad"}">
        <strong>${report.score} / 100</strong>Grade ${report.grade}, verdict ${escapeHtml(report.verdict)}
      </div>
      <div class="card ${exact ? "bad" : "good"}"><strong>${exact}</strong>Exact leaks in ${report.test.rows} test rows</div>
      <div class="card ${near ? "bad" : "good"}"><strong>${near}</strong>Near leaks at threshold ${report.threshold}</div>
      <div class="card ${personal ? "bad" : "good"}"><strong>${personal}</strong>Test rows with personal data</div>
      <div class="card"><strong>${report.label_shift.total_variation}</strong>Label shift, total variation</div>
    </section>
    ${leakTable("Exact leaks", report.exact_leaks.examples, false)}
    ${leakTable("Near leaks", report.near_leaks.examples, true)}`;
}

async function loadDemo() {
  const response = await fetch("/api/demo");
  const data = await response.json();
  const format = (rows) => rows.map((row) => `${row.label} | ${row.text}`).join("\n");
  trainBox.value = format(data.train);
  testBox.value = format(data.test);
  render(data.report);
}

document.getElementById("demo").addEventListener("click", loadDemo);
document.getElementById("run").addEventListener("click", async () => {
  const response = await fetch("/api/check", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      train: parseLines(trainBox.value),
      test: parseLines(testBox.value),
      threshold: Number(document.getElementById("threshold").value),
    }),
  });
  render(await response.json());
});

loadDemo();

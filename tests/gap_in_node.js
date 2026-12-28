// Runs gap/engine.js on real files, for tests/gap.py:  node gap_in_node.js CASES.json
const fs = require("fs"), path = require("path"), e = require(path.join(__dirname, "..", "gap", "engine.js"));
(async () => {
  const out = [];
  for (const c of JSON.parse(fs.readFileSync(process.argv[2], "utf8"))) try {
    const bytes = f => new Uint8Array(fs.readFileSync(f)), table = e.sqlite(bytes(c.db), c.wal ? bytes(c.wal) : null);
    if (c.rows) { out.push(table(c.rows)); continue; }
    if (c.tests) { const live = e.fromLive(table), exam = require(path.join(__dirname, "..", "luck", "engine.js")); out.push({ name: e.pick(live, c.tests.map(t => ({ ...t, json: JSON.stringify(t.json) }))).name, command: e.command(live), text: e.summary(e.compare(e.fromBacktest(JSON.stringify(c.tests[0].json)), live)), exam: exam.exam(exam.read(e.forExam(live)), 1, true) }); continue; }
    const live = e.fromLive(table);
    let json;
    if (c.back.endsWith(".zip")) json = await e.backtestIn(await e.unzip(bytes(c.back))); else json = fs.readFileSync(c.back, "utf8");
    const r = e.compare(e.fromBacktest(json, e.command(live).name), live);
    out.push({ ...r, advice: e.advice(r), words: e.words(r), command: e.command(live).text });
  } catch (x) { if (!(x instanceof e.CantRead)) throw x; out.push({ error: x.message }); }
  console.log(JSON.stringify(out));
})();

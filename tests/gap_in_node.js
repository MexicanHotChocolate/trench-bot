// Runs gap/engine.js on real files, for tests/gap.py:  node gap_in_node.js CASES.json
const fs = require("fs"), path = require("path"), e = require(path.join(__dirname, "..", "gap", "engine.js"));
(async () => {
  const out = [];
  for (const c of JSON.parse(fs.readFileSync(process.argv[2], "utf8"))) try {
    const bytes = f => new Uint8Array(fs.readFileSync(f)), table = e.sqlite(bytes(c.db), c.wal ? bytes(c.wal) : null);
    if (c.rows) { out.push(table(c.rows)); continue; }
    if (c.cmd) { out.push(e.command(e.fromLive(table))); continue; }
    if (c.tests) {
      const live = e.fromLive(table), exam = require(path.join(__dirname, "..", "luck", "engine.js"));
      const picked = e.pick(live, c.tests.map(t => ({ ...t, json: JSON.stringify(t.json) })));
      const cmp = e.compare(picked.back, live);
      out.push({ name: picked.name, command: e.command(live), compare: cmp, words: e.words(cmp), advice: e.advice(cmp), adviceVol: e.advice(cmp, true), text: e.summary(cmp), exam: exam.exam(exam.read(e.forExam(live)), 1, true) });
      continue;
    }
    const t0 = performance.now();
    const live = e.fromLive(table);
    let json;
    if (c.back.endsWith(".zip")) json = await e.backtestIn(await e.unzip(bytes(c.back))); else json = fs.readFileSync(c.back, "utf8");
    const back = c.tests ? null : e.pick(live, [{ name: c.back, at: 0, json }]).back;
    const r = e.compare(back, live);
    const outItem = { ...r, advice: e.advice(r), adviceVol: e.advice(r, true), words: e.words(r), command: e.command(live) };
    if (c.bench) {
      const exam = require(path.join(__dirname, "..", "luck", "engine.js"));
      exam.exam(exam.read(e.forExam(live)), 1, true);
      outItem.seconds = (performance.now() - t0) / 1000;
    }
    out.push(outItem);
  } catch (x) { if (!(x instanceof e.CantRead)) throw x; out.push({ error: x.message }); }
  console.log(JSON.stringify(out));
})();

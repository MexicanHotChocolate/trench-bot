// Runs the browser version of the crash radar on the coins that tests/offline_checks.py sends, to compare its answers with Python's.
const Radar = require('../radar/radar.js'), { model, raw } = JSON.parse(require('fs').readFileSync(0, 'utf8')), ready = Radar.load(model), began = Date.now();
console.log(JSON.stringify({ chance: raw.map(trades => Radar.chance(ready, trades).chance), ms: (Date.now() - began) / raw.length }));

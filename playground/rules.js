// The example rules of playground/rules, for the browser
const RULES = {
  "Take profit": `// In after 20 trades, out at +30%, at -20% or after a minute
function rule(coin) {
  if (coin.trades === 20) return "buy";
  if (coin.holding && (coin.profit > 30 || coin.profit < -20 || coin.held > 60)) return "sell";
}`,
  "Follow the crowd": `// Buy when a lot of money comes in within 10 seconds, leave when more goes out than in
function rule(coin) {
  const now = coin.recent(10);
  if (!coin.holding && now.sol > 5 && now.buys > 10) return "buy";
  if (coin.holding && now.sol < 0) return "sell";
}`,
  "Listen to the radar": `// Only buy coins the crash radar trusts, and leave when it gets nervous
function rule(coin) {
  if (coin.trades === 30 && coin.highest < 0.05) return "buy";
  if (coin.holding && (coin.chance > 0.276 || coin.held > 120)) return "sell";
}`,
  "Real crowds only": `// In a real crowd people come back. Wait until three wallets bought a second time
function rule(coin) {
  if (!coin.holding && coin.cameBack >= 3 && coin.sellers < coin.wallets / 3) return "buy";
  if (coin.holding && (coin.profit < -25 || coin.held > 90)) return "sell";
}`,
  "Ride the scammer": `// Buy when the radar is sure it's one person, and hope to leave first
function rule(coin) {
  if (!coin.holding && coin.chance > 0.6 && coin.age < 20) return "buy";
  if (coin.holding && coin.held > 5) return "sell";
}`,
  "Late and strong": `// Wait until the curve is 60% full, hold until it graduates
function rule(coin) {
  if (!coin.holding && coin.progress > 60 && !coin.creatorSold) return "buy";
  if (coin.holding && (coin.progress > 98 || coin.profit < -30)) return "sell";
}`,
  "Buy everything": `// Every coin at trade 10, sold after 15 seconds
function rule(coin) {
  if (coin.trades === 10) return "buy";
  if (coin.holding && coin.held > 15) return "sell";
}`,
};
if (typeof module !== "undefined") module.exports = { RULES };

// 標準入力の JSON [[式, ブロックか], ..] -> HTML の JSON。node katex.js KATEX_DIR
const k = require(process.argv[2] + '/katex.js');
const x = JSON.parse(require('fs').readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify(x.map(([s, d]) => k.renderToString(s, { displayMode: d, throwOnError: true, strict: false }))));

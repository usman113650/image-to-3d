// Validate .glb files with the Khronos glTF Validator (vendored next to this file, Apache-2.0, see LICENSE).
// usage: node validate.js out.json file.glb [file.glb ...]
// Writes {file: {errors, warnings, infos, hints, messages: [first 50 issues]}} to out.json.
const fs = require('fs');
const path = require('path');
const validator = require('./index.js');

async function main() {
  const [out, ...files] = process.argv.slice(2);
  const res = {};
  for (const f of files) {
    const bytes = new Uint8Array(fs.readFileSync(f));
    const r = await validator.validateBytes(bytes, {uri: path.basename(f), maxIssues: 0, format: 'glb'});
    res[f] = {errors: r.issues.numErrors, warnings: r.issues.numWarnings, infos: r.issues.numInfos,
              hints: r.issues.numHints, version: r.validatorVersion,
              messages: r.issues.messages.slice(0, 50).map(m => ({code: m.code, severity: m.severity,
                                                                  message: m.message, pointer: m.pointer}))};
  }
  fs.writeFileSync(out, JSON.stringify(res, null, 1));
}
main().catch(e => { console.error(e && e.stack || e); process.exit(1); });

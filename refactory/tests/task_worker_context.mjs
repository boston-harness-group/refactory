/** The composed DSH profile a worker patch yields (`test_task_worker_context.py`).
 *
 * Composes DSH's base and headless profiles with refactory's generated worker patch, as
 * a worker boots, and prints the entries that decide what a session is told about itself:
 * the system prompt's persona and the workspace-instructions plugin.
 */
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, join } from 'node:path'
import { pathToFileURL } from 'node:url'

const [root, patchPath] = process.argv.slice(2)
const project = createRequire(join(root, 'package.json'))
const installed = createRequire(project.resolve('@deepseek-ai/dsh/package.json'))
const boot = await import(pathToFileURL(installed.resolve('@deepseek-ai/dsh-app-boot')).href)
const base = join(dirname(installed.resolve('@deepseek-ai/dsh-base/package.json')), 'cordis.patch.yml')
const headless = join(dirname(installed.resolve('@deepseek-ai/dsh-headless/package.json')), 'cordis.patch.yml')
const patch = JSON.parse(readFileSync(patchPath, 'utf8'))
const entries = boot.composeEntries([boot.loadOverlayPatches('test-base', base),
  boot.loadOverlayPatches('test-headless', headless), patch])
const pick = id => {
  const row = entries.find(entry => entry.id === id)
  return row ? { disabled: Boolean(row.disabled), config: row.config ?? null } : null
}
console.log(JSON.stringify({ systemPrompt: pick('system-prompt'),
  agentInstructions: pick('agent-instructions') }))

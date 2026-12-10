/**
 * Compose DSH's installed headless profile (dsh-base + dsh-headless) the way DSH does, with
 * and without the `--patch` overlays a node's command line names, and print which
 * goal plugins each composition mounts. `node node_goal_tools_test.mjs <repo> <patch>...`
 */
import { createRequire } from 'node:module'
import { dirname, join } from 'node:path'
import { pathToFileURL } from 'node:url'

const [root, ...patches] = process.argv.slice(2)
const project = createRequire(join(root, 'package.json'))
const installed = createRequire(project.resolve('@deepseek-ai/dsh/package.json'))
const boot = await import(pathToFileURL(installed.resolve('@deepseek-ai/dsh-app-boot')).href)
const base = join(dirname(installed.resolve('@deepseek-ai/dsh-base/package.json')), 'cordis.patch.yml')
const headless = join(dirname(installed.resolve('@deepseek-ai/dsh-headless/package.json')), 'cordis.patch.yml')
const profile = [boot.loadOverlayPatches('test-base', base), boot.loadOverlayPatches('test-headless', headless)]
const GOAL_PLUGINS = ['@deepseek-ai/dsh-tool-goal', '@deepseek-ai/dsh-command-goal', '@deepseek-ai/dsh-goal-round-driver']
const mounted = layers => boot.composeEntries(layers)
  .filter(entry => GOAL_PLUGINS.includes(entry.name) && !entry.disabled)
  .map(entry => entry.name)
  .sort()
console.log(JSON.stringify({
  profile: mounted(profile),
  node: mounted([...profile, ...patches.map((path, index) => boot.loadOverlayPatches(`test-patch-${index}`, path))]),
}))

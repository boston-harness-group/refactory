/**
 * Drive DSH's real one-shot runner (`@deepseek-ai/dsh-headless`: its `run`, `summarize`
 * and `--json` projection) over a session that replays the event order the lab recorded
 * when a goal round raced the runner's wrap-up (c1/d1/d2_rc4_1210_0550, `emit`): turn 1
 * ends `completed`, then a next turn starts after the runner's idle check and before its
 * summary, and is disposed when the process exits. Only the Agent, the Session store and
 * the launcher's exit are stand-ins; every line on stdout is written by DSH's own code.
 *
 * `node headless_late_turn_test.mjs <repo> <scenario> [answer]` prints the `--json` stream
 * and exits with the runner's exit code; turn 1 answers `answer`. Scenarios:
 * - `late-round`: the next turn starts and runs no step before the summary (the lab case);
 * - `late-step`: the next turn starts and runs a step before the summary;
 * - `failed`: turn 1 ends with an error, then the next turn starts;
 * - `clean`: turn 1 completes and nothing follows it.
 */
import { createRequire } from 'node:module'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'

const [root, scenario, answer = 'turn one answer'] = process.argv.slice(2)
const project = createRequire(join(root, 'package.json'))
const installed = createRequire(project.resolve('@deepseek-ai/dsh/package.json'))
const runner = await import(pathToFileURL(installed.resolve('@deepseek-ai/dsh-headless')).href)

const listeners = new Map()
const on = (name, fn) => {
  const set = listeners.get(name) ?? new Set()
  set.add(fn)
  listeners.set(name, set)
  return () => set.delete(fn)
}
const log = []
const session = {
  id: 'session-late-turn',
  header: { cwd: process.cwd() },
  get seq() { return log.length },
  eventAt(seq) { return log[seq] },
}
/** Commit one durable event and publish it to `session/event` observers, as DSH's Session does. */
const append = (type, data) => {
  const event = { type, seq: log.length, time: Date.now(), data }
  log.push(event)
  for (const fn of listeners.get('session/event') ?? []) fn(session, event)
}
const usage = { inputTokens: 1, outputTokens: 1 }
const say = text => append('assistant/message', {
  message: { role: 'assistant', content: [{ type: 'text', text }] }, usage })
const agent = {
  id: session.id,
  session,
  status: 'idle',
  async whenIdle() {},
  followup() {
    append('turn/start', { turn: 1 })
    append('step/start', { turn: 1, step: 1 })
    say(answer)
    append('step/end', { turn: 1, step: 1 })
    append('turn/end', { turn: 1, reason: scenario === 'failed'
      ? { kind: 'error', error: { code: 'provider', message: 'scripted failure' } }
      : { kind: 'completed' } })
  },
}
const late = () => {
  // What the goal-round driver did: splice a round into the next turn and start it.
  if (scenario === 'clean') return
  append('agent/inbox/spliced', { target: 'next-turn', start: 0, inserted: [] })
  append('turn/start', { turn: 2 })
  if (scenario === 'late-step') {
    append('step/start', { turn: 2, step: 1 })
    say('turn two text')
    append('step/end', { turn: 2, step: 1 })
  }
}
const services = {
  agents: { async create() { return { agent } } },
  agentDefaultModel: { currentSelection: () => ({ provider: 'scripted', model: 'scripted-model' }) },
  // The round starts while the runner flushes, after its idle check: the recorded race.
  sessions: { async flush() { late() } },
}
let exited
const ctx = {
  get: name => name === 'appExit' ? code => { exited = code } : services[name],
  on,
}
runner.apply(ctx, { task: 'the task', json: true })
const deadline = Date.now() + 5000
while (exited === undefined && Date.now() < deadline) await new Promise(resolve => setTimeout(resolve, 5))
// The process exits and disposes the Agent: its open turn ends, after the projection stopped.
if (scenario !== 'clean') append('turn/end', { turn: 2, reason: { kind: 'aborted', reason: { kind: 'disposed' } } })
process.exitCode = exited ?? 99

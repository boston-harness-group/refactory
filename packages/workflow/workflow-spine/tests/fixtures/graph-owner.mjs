/**
 * The graph profile's spine, mounted headless with a scripted person: the owner a
 * `refactory run` run gets, without the CEO model.
 *
 *   node graph-owner.mjs --script FILE -- <graph-startup arguments>
 *
 * The real `graph-startup` row parses the arguments `refactory run` passes to
 * `dsh --profile graph run` and publishes the run's graph, work directory, command
 * environment and bridges; the spine row is then mounted with the config
 * `packages/bundle/graph/cordis.patch.yml` gives it. So every node runs as on a real
 * run: commands and agent workers (`worker_node`) dispatched by the spine, a user gate
 * put to the person through the user-questions channel and recorded by the gate bridge.
 * What stands in for the CEO is the loop at the end, which only advances the cursor and
 * routes user gates, as a CEO following the spine's driving contract does.
 *
 * FILE holds `answers`: what the person answers at user gates, in the order the run
 * asks them, across every owner of the run. Each is a verdict, `{ selected, custom }`
 * for a verdict with a note, `{ text }` for an answer in their own words (a "yes" or
 * "no" to the question that confirms one is the next answer), or `{ wait: true }` for a
 * question left open until the person answers it elsewhere (the panel, `steer`). With
 * `hold_on_pause`, the owner stays while the run is paused and goes on when it is
 * resumed, as a driven owner does. A gate asked with no answer left cannot be asked here, as a
 * headless owner's cannot: the question is refused, the spine records the run `refused`
 * with the commands that answer it elsewhere, and the owner exits. Each question is
 * appended to `questions.log` beside FILE, and what it showed (its question and detail) to
 * `asked.jsonl`.
 *
 * Commands run asynchronously, as the shell service runs them, so a fork's branches are
 * dispatched at once and their workers write the run's facts concurrently.
 */
import { spawn } from 'node:child_process'
import { appendFileSync, existsSync, readFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import ToolRuntime from '@deepseek-ai/dsh-tools'
import UserQuestionService from '@deepseek-ai/dsh-user-questions'
import * as spinePlugin from '../../src/index.ts'
import { apply as graphStartup, GRAPH_STARTUP_SERVICE } from '../../../../bundle/graph/src/startup.ts'

const argv = process.argv.slice(2)
const at = argv.indexOf('--script')
const split = argv.indexOf('--')
if (at < 0 || argv[at + 1] === undefined || split < 0) {
  throw new Error('usage: graph-owner.mjs --script FILE -- <graph-startup arguments>')
}
const scriptFile = resolve(argv[at + 1])
const ownerScript = JSON.parse(readFileSync(scriptFile, 'utf8'))
const answers = ownerScript.answers ?? []
// A driven owner stays while the run is paused, as a CEO's session does, and goes on when
// the person's resume arrives; a headless one ends on the pause.
const holdOnPause = ownerScript.hold_on_pause === true
const questions = join(dirname(scriptFile), 'questions.log')

const ctx = new Context()
// What the launcher provides before the tree mounts (`provideCmdline`).
const args = Object.freeze(argv.slice(split + 1))
ctx.provide('cmdlineArgs', { get: () => args })
ctx.provide('appExit', code => { throw new Error(`graph-startup refused its arguments (exit ${code})`) })
await ctx.plugin(SystemPrompt)
await ctx.plugin(ToolRuntime)
await ctx.plugin(UserQuestionService)
await ctx.plugin({ name: 'graph-startup', inject: ['cmdlineArgs'], apply: graphStartup })
const startup = ctx.get(GRAPH_STARTUP_SERVICE)
if (startup === undefined) throw new Error('graph-startup published no run')
const workdir = startup.workdir

ctx.on('user-questions/request', request => {
  // The n-th question the run asks gets the n-th answer, whichever owner asks it.
  const asked = existsSync(questions) ? readFileSync(questions, 'utf8').split('\n').filter(Boolean).length : 0
  for (const question of request.questions) {
    appendFileSync(questions, `${question.id}\n`)
    // What the person was shown, for a test to read what a re-asked question carried.
    appendFileSync(join(dirname(scriptFile), 'asked.jsonl'), `${JSON.stringify({
      id: question.id, question: question.question, detail: question.detail ?? '' })}\n`)
  }
  const answer = answers[asked]
  if (answer === undefined) return Promise.reject(new Error('nobody is at this run to answer'))
  // `{ wait: true }`: the question stays open, as one in the panel does, until the person
  // answers it elsewhere (the spine's poll of the gate bridge takes that answer).
  if (answer.wait === true) return new Promise(() => {})
  // `{ text }` is an answer in the person's own words, typed instead of choosing an option.
  const { selected, custom } = typeof answer === 'string' ? { selected: answer, custom: '' }
    : answer.text !== undefined ? { selected: undefined, custom: answer.text } : answer
  return Promise.resolve({
    answers: request.questions.map(question => ({
      id: question.id, selected: selected === undefined ? [] : [selected], custom: custom ?? '' })),
  })
})
/** One command, without blocking the event loop, so concurrent dispatches run at once. */
function run(spec) {
  return new Promise(done => {
    // No startup files: a shell that read the person's profile would rewrite PATH.
    // Each command in a process group of its own, as DSH's local subprocess runner
    // spawns it (`detached` off Windows), so nothing reaches it through this owner's.
    const child = spawn('bash', ['--norc', '--noprofile', '-c', spec.command], {
      cwd: spec.workdir, env: { ...process.env, ...spec.env }, stdio: ['ignore', 'pipe', 'pipe'],
      detached: process.platform !== 'win32',
    })
    const out = []
    const err = []
    child.stdout.on('data', chunk => out.push(chunk))
    child.stderr.on('data', chunk => err.push(chunk))
    let timedOut = false
    let aborted = false
    const timer = setTimeout(() => { timedOut = true; child.kill('SIGKILL') }, spec.timeoutMs)
    // An abort (the person's "pause now") kills the command's whole process group, as
    // DSH's runner kills what it spawned.
    const abort = () => {
      aborted = true
      try { process.kill(-child.pid, 'SIGTERM') } catch { child.kill('SIGTERM') }
    }
    if (spec.signal?.aborted) abort()
    else spec.signal?.addEventListener('abort', abort, { once: true })
    child.on('close', (code, signal) => {
      clearTimeout(timer)
      spec.signal?.removeEventListener('abort', abort)
      done({
        exitCode: code ?? 1, signal, timedOut, aborted, timeoutMs: spec.timeoutMs,
        stdout: { text: Buffer.concat(out).toString('utf8'), truncated: false },
        stderr: { text: Buffer.concat(err).toString('utf8'), truncated: false },
      })
    })
  })
}

ctx.provide('shell', {
  resolve: spec => ({
    command: spec.command, workdir: spec.workdir ?? workdir, timeoutMs: spec.timeoutMs ?? 600_000,
    onExpiry: 'kill', stdoutMaxBytes: 10_000_000, env: spec.env, sandboxPolicy: spec.sandboxPolicy,
  }),
  execute: async spec => ({ result: () => run(spec) }),
})
// The spine row as the graph profile's patch configures it.
await ctx.plugin(spinePlugin, {
  graph: startup.graph, toolPrefix: 'wf', maxIterations: 500, executeCommands: true,
  workdir: startup.workdir, commandEnv: startup.commandEnv, dataCommand: startup.dataCommand,
  agentCommand: startup.agentCommand, personAttached: startup.chat, gateCommand: startup.gateCommand,
  steerCommand: startup.steerCommand ?? '', steerArgs: startup.steerArgs ?? [], commandTimeoutMs: 3_600_000,
  ceoDeny: ['bash', 'pwsh', 'write', 'edit', 'str_replace_editor', 'web_search', 'web_fetch', 'skill',
    'ralph', 'workflow', 'read_image'],
})

async function call(name, input = {}) {
  const tool = ctx.tools.get(name)
  if (tool === undefined) throw new Error(`tool ${name} not registered`)
  return tool.execute(input, {})
}

for (;;) {
  const next = await call('wf_next')
  if (next.status === 'paused' && holdOnPause) {
    await new Promise(resume => setTimeout(resume, 500))
    continue
  }
  if (next.status !== 'ready') break
  const gate = (next.nodes ?? []).find(node => node._type === 'GateNode' && node.evaluator_type === 'user')
  if (gate === undefined) {
    throw new Error(`graph owner has no worker for ${(next.nodes ?? []).map(node => node.id).join(', ')}: ${JSON.stringify(next).slice(0, 2000)}`)
  }
  try {
    await call('wf_verdict', { gate: gate.id })
  } catch (error) {
    // As the graph runner ends a run that did not finish: the reason, and a failure exit.
    process.stderr.write(`the graph did not finish: ${error instanceof Error ? error.message : String(error)}\n`)
    process.exit(1)
  }
}
process.exit(0)

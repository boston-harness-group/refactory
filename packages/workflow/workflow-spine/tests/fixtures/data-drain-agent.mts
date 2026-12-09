/**
 * Spine driver for the both-runtimes record equivalence test.
 *
 * Usage: node --import tsx/esm data-drain-agent.mts <graph.json> <workdir> <python-bin> <timeoutMs> <responses.json>
 *
 * Like data-drain.mts but handles agent nodes: reads scripted responses from
 * <responses.json> (a map from node-id to response text, or to a list of texts the
 * node answers in turn, starting over after the last) and calls wf_done
 * with the scripted response.  The agent delivery bridge (agentCommand)
 * records the exchange in the sidecar, just as the real spine path does.
 * An agent node that declares outputs gets the response written to each, in
 * the item's pass directory when one is running, as a worker would write them.
 *
 * With DRAIN_RECORD set to a file path, each agent delivery appends one JSON line
 * {node, prompt, system_prompt, keys}: the prompt the spine rendered for the worker,
 * the system prompt it handed over and the node view's field names, so a test can check
 * what reached the worker, plus `feedback` and `iterations`: the reloop feedback the
 * live state holds for the node and the gates' iteration counts (`wf_state`, the run's
 * and the running pass's), which a worker would be handed; and each step the runtime ran
 * for the drain (`ran`) appends {node: <its id>, ran: <the step as wf_next reported it>}.
 */
import { spawn } from 'node:child_process'
import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import ToolRuntime from '@deepseek-ai/dsh-tools'
import * as spinePlugin from '../../src/index.ts'

const [graphFile, workdir, pythonBin, timeoutArg, responsesFile] = process.argv.slice(2)
if (!graphFile || !workdir) {
  process.stderr.write('usage: data-drain-agent.mts <graph.json> <workdir> <python-bin> <timeoutMs> [responses.json]\n')
  process.exit(2)
}
const commandTimeoutMs = Number(timeoutArg ?? 10_000)
const graph = JSON.parse(readFileSync(graphFile!, 'utf8'))
const responses: Record<string, string | string[]> = responsesFile
  ? JSON.parse(readFileSync(responsesFile, 'utf8'))
  : {}
const turns: Record<string, number> = {}

function readJson(path: string): Record<string, unknown> {
  try {
    const loaded: unknown = JSON.parse(readFileSync(path, 'utf8'))
    return loaded !== null && typeof loaded === 'object' ? loaded as Record<string, unknown> : {}
  } catch {
    return {}
  }
}

function responseFor(id: string): string {
  const scripted = responses[id]
  if (!Array.isArray(scripted)) return scripted ?? `scripted response for ${id}`
  const turn = turns[id] ?? 0
  turns[id] = turn + 1
  return scripted[turn % scripted.length] ?? `scripted response for ${id}`
}

function runCommand(spec: { command: string; workdir?: string; env?: Record<string, string>; timeoutMs: number }) {
  return new Promise<{
    exitCode: number | null; signal: string | null; timedOut: boolean; aborted: boolean; timeoutMs: number
    stdout: { text: string; truncated: boolean }; stderr: { text: string; truncated: boolean }
  }>(done => {
    const child = spawn('bash', ['--norc', '--noprofile', '-c', spec.command], {
      cwd: spec.workdir, env: { ...process.env, ...spec.env }, stdio: ['ignore', 'pipe', 'pipe'],
    })
    const out: Buffer[] = []
    const err: Buffer[] = []
    child.stdout.on('data', (chunk: Buffer) => out.push(chunk))
    child.stderr.on('data', (chunk: Buffer) => err.push(chunk))
    let timedOut = false
    const timer = setTimeout(() => { timedOut = true; child.kill('SIGKILL') }, spec.timeoutMs)
    child.on('close', (code, signal) => {
      clearTimeout(timer)
      done({
        exitCode: code, signal, timedOut, aborted: false, timeoutMs: spec.timeoutMs,
        stdout: { text: Buffer.concat(out).toString('utf8'), truncated: false },
        stderr: { text: Buffer.concat(err).toString('utf8'), truncated: false },
      })
    })
  })
}

const ctx = new Context()
await ctx.plugin(SystemPrompt)
await ctx.plugin(ToolRuntime)
ctx.provide('shell', {
  resolve: (spec: { command: string; workdir?: string; env?: Record<string, string>; timeoutMs?: number }) => ({
    command: spec.command,
    workdir: spec.workdir ?? workdir,
    timeoutMs: spec.timeoutMs ?? commandTimeoutMs,
    onExpiry: 'kill',
    stdoutMaxBytes: 10_000_000,
    env: spec.env,
  }),
  execute: async (spec: { command: string; workdir?: string; env?: Record<string, string>; timeoutMs: number }) => ({
    result: () => runCommand(spec),
  }),
})

await ctx.plugin(spinePlugin, {
  graph,
  toolPrefix: 'wf',
  maxIterations: 500,
  executeCommands: true,
  workdir,
  commandEnv: { REFACTORY_WORKDIR: workdir! },
  dataCommand: `${pythonBin ?? 'python'} -m refactory_dsh.items`,
  agentCommand: `${pythonBin ?? 'python'} -m refactory_dsh.agent_delivery`,
  commandTimeoutMs,
  commandSandboxMode: 'danger-full-access',
  interactiveOpen: false,
  openCommand: '',
  openArgs: [],
  steerCommand: '',
  steerArgs: [],
  ceoDeny: [], subagentAllow: [],
})

async function call(name: string, input: unknown = {}) {
  const tool = ctx.tools.get(name)
  if (!tool) throw new Error(`tool ${name} not registered`)
  return tool.execute(input, {} as never)
}

/** The live state's feedback for one node and its gates' iteration counts, from the
 * run's state and the running pass's (whatever level holds them). */
function liveFor(raw: unknown, id: string): { feedback?: string; iterations?: Record<string, number> } {
  const live = typeof raw === 'string' ? JSON.parse(raw) : raw
  const levels: Array<Record<string, unknown>> = []
  const visit = (value: unknown) => {
    if (value === null || typeof value !== 'object') return
    const record = value as Record<string, unknown>
    if ('feedback' in record || 'iterations' in record) levels.push(record)
    for (const child of Object.values(record)) visit(child)
  }
  visit(live)
  const out: { feedback?: string; iterations?: Record<string, number> } = {}
  for (const level of levels) {
    const feedback = (level.feedback as Record<string, string> | undefined)?.[id]
    if (typeof feedback === 'string' && feedback !== '') out.feedback = feedback
    const iterations = level.iterations as Record<string, number> | undefined
    if (iterations && typeof iterations === 'object') out.iterations = { ...(out.iterations ?? {}), ...iterations }
  }
  return out
}

let status = 'unknown'
let lastFailure: string | undefined
for (let step = 0; step < 1000; step += 1) {
  const next = await call('wf_next') as {
    status?: string; error?: string
    nodes?: Array<{ id: string; _type: string; writes?: string[]; prompt_template?: string; system_prompt?: string }>
    item?: { pass_dir?: unknown }
  }
  status = next.status ?? 'unknown'
  if (process.env.DRAIN_RECORD) {
    for (const ran of ((next as { ran?: Array<{ id?: string }> }).ran ?? [])) {
      appendFileSync(process.env.DRAIN_RECORD, JSON.stringify({ node: ran?.id ?? '', ran }) + '\n')
    }
  }
  if (status === 'done') break
  if (status === 'failed') {
    // A node failure inside a data-node pass is expected for error items.
    // The drain continues so the remaining items can be processed. The same failure
    // twice in a row is the run's own ending (a required node failed outside a pass):
    // the spine answers it at once and would answer it again for every call, so the
    // drain stops instead of polling it until its step limit.
    const failure = next.error ?? ''
    if (failure === lastFailure) break
    lastFailure = failure
    continue
  }
  lastFailure = undefined
  if (status !== 'ready') break

  for (const node of (next.nodes ?? [])) {
    if (node._type === 'AgentNode' || node._type === 'LLMNode') {
      // Provide the scripted response for agent nodes.
      const response = responseFor(node.id)
      if (process.env.DRAIN_RECORD) {
        appendFileSync(process.env.DRAIN_RECORD, JSON.stringify({
          node: node.id, prompt: node.prompt_template ?? '', system_prompt: node.system_prompt ?? '',
          keys: Object.keys(node).sort(),
          ...liveFor(await call('wf_state'), node.id),
          ...((node as { feedback?: unknown }).feedback !== undefined ? { feedback: (node as { feedback?: unknown }).feedback } : {}),
        }) + '\n')
      }
      const base = typeof next.item?.pass_dir === 'string' ? next.item.pass_dir : workdir!
      for (const name of node.writes ?? []) {
        mkdirSync(dirname(join(base, name)), { recursive: true })
        writeFileSync(join(base, name), response)
      }
      // A produced fact, as the real worker records it (`worker_node.execute`): the
      // node's first declared fact holds its first write's text (here, the reply).
      const declared = readJson(join(workdir!, '.refactory', 'declarations.json'))[node.id] as
        { produces?: string[] } | undefined
      const fact = declared?.produces?.[0]
      if (fact !== undefined) {
        const factsFile = join(base, 'facts.json')
        writeFileSync(factsFile, JSON.stringify({ ...readJson(factsFile), [fact]: response }))
      }
      // The agent's conversational reply, as `worker_node.execute` records it.
      if (node._type === 'AgentNode') {
        const factsFile = join(base, 'facts.json')
        writeFileSync(factsFile, JSON.stringify({ ...readJson(factsFile), [`${node.id}_reply`]: response }))
      }
      await call('wf_done', { node: node.id, output: response })
    } else {
      await call('wf_done', { node: node.id })
    }
  }
}

console.log(JSON.stringify({ status }))
process.exit(status === 'done' ? 0 : 1)

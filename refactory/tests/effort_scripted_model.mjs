/**
 * A scripted model route for `test_effort_real_dsh.py`: it answers every request with
 * one short text and records the effort the request carried.
 *
 * One plugin row registering the `scripted` provider route, added to a throwaway graph
 * profile's own patch layer, so the rest of the composition is the one that ships. The
 * model declares the reasoning levels DSH validates a selection against, and each
 * request's `reasoningEffort` -- what DSH actually sent after step preparation -- is
 * appended to the `log` file as one `{ effort, tools }` JSON line.
 */
import { appendFileSync } from 'node:fs'

export const name = 'effort-scripted-model'
export const inject = ['llm']

const REASONING = {
  efforts: [{ id: 'low', name: 'low' }, { id: 'medium', name: 'medium' }, { id: 'high', name: 'high' }],
}

class ScriptedModel {
  constructor(config) {
    this.config = config
  }

  providerInfo(provider) {
    return { id: provider, name: provider }
  }

  providerRetryPolicy() {}

  imageRequestPricing() {}

  listModels(provider) {
    return Promise.resolve([{ provider, id: 'scripted', name: 'scripted', reasoning: REASONING }])
  }

  resolveModel(provider, model) {
    return Promise.resolve({ provider, id: model, name: model, reasoning: REASONING })
  }

  async prepareCall(provider, model, signal) {
    return { model: await this.resolveModel(provider, model, signal), stream: options => this.stream(options) }
  }

  async *stream(options) {
    appendFileSync(this.config.log, `${JSON.stringify({
      effort: options.reasoningEffort ?? null, tools: (options.tools ?? []).length,
    })}\n`)
    const block = { type: 'text', text: 'ready' }
    yield { type: 'block-start', index: 0, blockType: 'text' }
    yield { type: 'text-delta', index: 0, text: block.text }
    yield { type: 'block-end', index: 0, block }
    yield { type: 'finish', reason: { kind: 'stop' } }
  }
}

/**
 * Register the scripted route.
 * @param ctx - the host context that owns the `llm` registry.
 * @param config - `log`, the file each request's effort is appended to.
 */
export function apply(ctx, config) {
  ctx.llm.registerAdapter(['scripted'], new ScriptedModel(config))
}

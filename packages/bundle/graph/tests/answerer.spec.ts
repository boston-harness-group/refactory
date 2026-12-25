/**
 * The terminal answerer for a `user` gate: ask, or delegate.
 *
 * These hold the transport's own contract. The spine scopes a recorded verdict to
 * one reviewed visit and replays it through its own ledger bridge, so this transport
 * never replays history: each request is a fresh question. A non-terminal input
 * asks nobody and delegates so the spine refuses, and at a terminal the person's
 * choice is what is routed back for the spine to record.
 */
import { PassThrough } from 'node:stream'
import { Context } from '@deepseek-ai/cordis'
import UserQuestionService from '@deepseek-ai/dsh-user-questions'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { GRAPH_STARTUP_SERVICE, type GraphStartupValues } from '../src/startup.ts'
import { apply as applyAnswerer } from '../src/answerer.ts'

/** A Context with the user-questions service, a startup value, and the answerer. */
async function bench(chat = true): Promise<{ ctx: Context; dispose: () => Promise<void> }> {
  const ctx = new Context()
  await ctx.plugin(UserQuestionService)
  ctx.provide(GRAPH_STARTUP_SERVICE, { workdir: '/run', pythonBin: '/venv/bin', chat } as GraphStartupValues)
  applyAnswerer(ctx)
  return { ctx, dispose: async () => { await ctx.fiber.dispose() } }
}

const QUESTION = {
  id: 'approve',
  question: 'the person approves the draft',
  options: [{ label: 'proceed' }, { label: 'halt' }],
}

/** Replace process stdio for one test and restore it after. */
function fakeTerminal(): { stdin: PassThrough & { isTTY?: boolean }; written: string[]; restore: () => void } {
  const stdin = new PassThrough() as PassThrough & { isTTY?: boolean }
  stdin.isTTY = true
  const written: string[] = []
  const savedIn = process.stdin
  const savedOut = process.stdout
  Object.defineProperty(process, 'stdin', { value: stdin, configurable: true })
  Object.defineProperty(process, 'stdout', {
    value: { write: (chunk: string) => { written.push(chunk); return true } },
    configurable: true,
  })
  return {
    stdin,
    written,
    restore: () => {
      Object.defineProperty(process, 'stdin', { value: savedIn, configurable: true })
      Object.defineProperty(process, 'stdout', { value: savedOut, configurable: true })
    },
  }
}

afterEach(() => { vi.restoreAllMocks() })

describe('graph terminal answerer', () => {
  it('asks a fresh question each time instead of replaying an earlier answer', async () => {
    // The spine replays a recorded verdict for one reviewed visit through its own
    // ledger bridge; this transport keeps no history, so asking again prompts the
    // person again rather than answering from the previous choice.
    const terminal = fakeTerminal()
    try {
      const { ctx, dispose } = await bench()
      const first = ctx.userQuestions.ask({ questions: [QUESTION] })
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('1\n')
      // Skip note
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('\n')
      expect((await first).answers).toEqual([{ id: 'approve', selected: ['proceed'] }])
      const second = ctx.userQuestions.ask({ questions: [QUESTION] })
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('2\n')
      // Skip note
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('\n')
      expect((await second).answers).toEqual([{ id: 'approve', selected: ['halt'] }])
      expect(terminal.written.join('')).toContain('the person approves the draft')
      await dispose()
    } finally {
      terminal.restore()
    }
  })

  it('prints the question\'s detail, paragraphs kept, before the gate line and its options', async () => {
    // The spine sends design mode's card and the CEO's observations as the detail, and
    // keeps the question to the one-line ask (dm-163).
    const terminal = fakeTerminal()
    try {
      const { ctx, dispose } = await bench()
      const detail = 'Design: The tool prints the name.\n\nPitfalls: 1\n- PIT-001 (high): addressed\n\n'
        + '--- CEO observations (not requirements) ---\nthe brief asks for a flag'
      const asking = ctx.userQuestions.ask({ questions: [{ ...QUESTION, detail }] })
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('1\n')
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('\n')
      expect((await asking).answers).toEqual([{ id: 'approve', selected: ['proceed'] }])
      const shown = terminal.written.join('')
      expect(shown).toContain(detail)
      expect(shown.indexOf(detail)).toBeLessThan(shown.indexOf('[gate approve] the person approves the draft'))
      expect(shown.indexOf('[gate approve]')).toBeLessThan(shown.indexOf('1. proceed'))
      await dispose()
    } finally {
      terminal.restore()
    }
  })

  it('delegates when stdin is not a terminal, so the spine refuses', async () => {
    const { ctx, dispose } = await bench()
    await expect(ctx.userQuestions.ask({ questions: [QUESTION] }))
      .rejects.toThrow(/no user-questions answerer/)
    await dispose()
  })

  it('asks the terminal and routes the chosen option', async () => {
    const terminal = fakeTerminal()
    try {
      const { ctx, dispose } = await bench()
      const asking = ctx.userQuestions.ask({ questions: [QUESTION] })
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('2\n')
      // Skip note
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('\n')
      const answer = await asking
      expect(answer.answers).toEqual([{ id: 'approve', selected: ['halt'] }])
      expect(terminal.written.join('')).toContain('the person approves the draft')
      await dispose()
    } finally {
      terminal.restore()
    }
  })

  it('accepts a label, skipping blank lines', async () => {
    const terminal = fakeTerminal()
    try {
      const { ctx, dispose } = await bench()
      const asking = ctx.userQuestions.ask({ questions: [QUESTION] })
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('\n')
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('proceed\n')
      // Skip note
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('\n')
      const answer = await asking
      expect(answer.answers).toEqual([{ id: 'approve', selected: ['proceed'] }])
      await dispose()
    } finally {
      terminal.restore()
    }
  })

  it('passes anything that is neither an index nor a label on as the person\'s own words', async () => {
    const terminal = fakeTerminal()
    try {
      const { ctx, dispose } = await bench()
      const asking = ctx.userQuestions.ask({ questions: [QUESTION] })
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('looks good, but use Decimal\n')
      const answer = await asking
      // No option chosen and no note asked for: the runtime reads the words (`reply`).
      expect(answer.answers).toEqual([{ id: 'approve', selected: [], custom: 'looks good, but use Decimal' }])
      expect(terminal.written.join('')).not.toContain('choose 1-2')
      expect(terminal.written.join('')).not.toContain('Add a note')
      await dispose()
    } finally {
      terminal.restore()
    }
  })

  it('asks no note after a yes or no to what the runtime understood', async () => {
    const terminal = fakeTerminal()
    try {
      const { ctx, dispose } = await bench()
      const asking = ctx.userQuestions.ask({ questions: [{ id: 'approve.confirm', header: 'Confirm',
        question: 'Understood: send it back. Do that? (yes/no)', options: [{ label: 'yes' }, { label: 'no' }] }] })
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('yes\n')
      const answer = await asking
      expect(answer.answers).toEqual([{ id: 'approve.confirm', selected: ['yes'] }])
      expect(terminal.written.join('')).not.toContain('Add a note')
      await dispose()
    } finally {
      terminal.restore()
    }
  })

  it('delegates when the composition published no startup value', async () => {
    const ctx = new Context()
    await ctx.plugin(UserQuestionService)
    applyAnswerer(ctx)
    await expect(ctx.userQuestions.ask({ questions: [QUESTION] }))
      .rejects.toThrow(/no user-questions answerer/)
    await ctx.fiber.dispose()
  })

  it('takes a typed answer for a gate that offers no options, skipping blank lines', async () => {
    const terminal = fakeTerminal()
    try {
      const { ctx, dispose } = await bench()
      const asking = ctx.userQuestions.ask({
        questions: [{ id: 'note', question: 'anything to add?' }],
      })
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('\n')
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('looks good\n')
      // Skip note
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('\n')
      const answer = await asking
      expect(answer.answers).toEqual([{ id: 'note', selected: ['looks good'] }])
      await dispose()
    } finally {
      terminal.restore()
    }
  })

  it('delegates when startup.chat is false even if stdin.isTTY is true (headless-at-TTY)', async () => {
    // Correction C3: headless never asks at a terminal.
    const terminal = fakeTerminal()
    try {
      const { ctx, dispose } = await bench(false)
      await expect(ctx.userQuestions.ask({ questions: [QUESTION] }))
        .rejects.toThrow(/no user-questions answerer/)
      await dispose()
    } finally {
      terminal.restore()
    }
  })

  it('accepts a multi-line note terminated by a lone dot, preserving blank lines', async () => {
    const terminal = fakeTerminal()
    try {
      const { ctx, dispose } = await bench()
      const asking = ctx.userQuestions.ask({ questions: [QUESTION] })
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('1\n')
      // Write multi-line note with a blank line in it
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('first paragraph\n')
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('\n')
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('second paragraph\n')
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('.\n')
      const answer = await asking
      expect(answer.answers).toEqual([{
        id: 'approve',
        selected: ['proceed'],
        custom: 'first paragraph\n\nsecond paragraph',
      }])
      await dispose()
    } finally {
      terminal.restore()
    }
  })

  it('skips the note when the person presses Enter immediately', async () => {
    const terminal = fakeTerminal()
    try {
      const { ctx, dispose } = await bench()
      const asking = ctx.userQuestions.ask({ questions: [QUESTION] })
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('proceed\n')
      // Press Enter immediately to skip the note
      await new Promise(resolve => setTimeout(resolve, 20))
      terminal.stdin.write('\n')
      const answer = await asking
      expect(answer.answers).toEqual([{ id: 'approve', selected: ['proceed'] }])
      await dispose()
    } finally {
      terminal.restore()
    }
  })

  it('closes its prompt when the question is withdrawn, so it takes no later line', async () => {
    // The spine races this prompt against `refactory steer --verdict` and the panel, and
    // aborts the request when either answers first. Left open, the prompt took the next
    // line the person typed -- the chat's, or the next gate's -- as this gate's answer.
    const terminal = fakeTerminal()
    try {
      const { ctx, dispose } = await bench()
      const withdrawn = new AbortController()
      const settled = ctx.userQuestions.ask({ questions: [QUESTION], signal: withdrawn.signal })
        .then(() => 'answered', () => 'withdrawn')
      await new Promise(resolve => setTimeout(resolve, 20))
      expect(terminal.written.join('')).toContain('[gate approve]')
      withdrawn.abort()
      expect(await settled).toBe('withdrawn')
      expect(terminal.written.join('')).toContain('[gate approve] answered elsewhere or withdrawn; this prompt is closed.')
      const shown = terminal.written.length
      terminal.stdin.write('1\n')
      await new Promise(resolve => setTimeout(resolve, 20))
      // An open prompt would take `1` as `proceed` and ask for its note.
      expect(terminal.written.slice(shown).join('')).toBe('')
      await dispose()
    } finally {
      terminal.restore()
    }
  })
})

import { Fragment, useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api.js'
import { ErrorBox } from '../components.jsx'

const EXAMPLES = [
  'Where is our candidate pool thin?',
  'Who has Python and SQL with at least 3 years of experience?',
  'Rerank with Python and AWS as must-haves and Docker as nice to have.',
  'Compare the top three candidates.',
  'Draft an interview invite for the best candidate for Monday 10:00 or Tuesday 15:00.',
]

// Turns "C12" in an answer into a link to that candidate.
function Linked({ text, labels }) {
  const parts = text.split(/\b(C\d+)\b/g)
  return parts.map((p, i) => {
    const m = /^C(\d+)$/.exec(p)
    if (!m) return <Fragment key={i}>{p}</Fragment>
    return <Link key={i} to={`/candidates/${m[1]}`} title={labels[m[1]] || ''}>{p}</Link>
  })
}

function Trace({ run }) {
  if (!run.trace.length) return <p className="muted small">No tools were needed.</p>
  return (
    <details className="trace">
      <summary>
        Tool trace · {run.trace.length} call{run.trace.length === 1 ? '' : 's'} in {run.steps} step{run.steps === 1 ? '' : 's'}
      </summary>
      <ol>
        {run.trace.map((t, i) => (
          <li key={i}>
            <code>{t.tool}</code> <span className="muted small">step {t.step}{t.ms != null && ` · ${t.ms} ms`}</span>
            {t.error && <div className="error small">{t.error}</div>}
            <details>
              <summary className="small">input / output</summary>
              <pre className="json">{JSON.stringify(t.input, null, 2)}</pre>
              {t.output && <pre className="json">{JSON.stringify(t.output, null, 2)}</pre>}
            </details>
          </li>
        ))}
      </ol>
    </details>
  )
}

const PROVIDERS = { bedrock: 'Amazon Bedrock', sarvam: 'Sarvam', groq: 'Groq' }

export default function AgentPanel({ jobId, rows, onChange, config }) {
  const [runs, setRuns] = useState([])
  const [question, setQuestion] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const labels = Object.fromEntries((rows || []).map((r) => [r.id, r.label]))

  useEffect(() => {
    api.agentHistory(jobId).then((r) => setRuns(r.reverse())).catch(() => {})
  }, [jobId])

  async function ask(q, fresh = false) {
    if (!q.trim()) return
    setBusy(true)
    setError(null)
    try {
      const run = await api.askAgent(jobId, q, fresh)
      setRuns((prev) => [...prev, run])
      setQuestion('')
      onChange?.()
    } catch (err) {
      setError(err)
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="card">
      <h2>Ask the agent</h2>
      <p className="muted small">
        The agent plans tool calls on {PROVIDERS[config?.llm_provider] || 'the LLM'}{config?.llm_model ? ` (${config.llm_model})` : ''},
        at most {config?.max_agent_steps ?? 5} steps; Python runs every filter, score and
        GitHub check. It sees candidate IDs only, never names or contact details.
      </p>
      <div className="chat">
        {runs.map((r) => (
          <div key={`${r.id}-${r.cached}`} className="turn">
            <div className="q">{r.question}</div>
            <div className="a">
              <Linked text={r.answer} labels={labels} />
              <p className="muted small">
                {r.model} · {r.usage.input_tokens + r.usage.output_tokens} tokens
                {r.cached && ' · served from cache'}
                {r.stopped_reason === 'step_limit' && ' · stopped at the step limit'}
                {' · '}<button className="link" disabled={busy} onClick={() => ask(r.question, true)}>ask again</button>
              </p>
              <Trace run={r} />
            </div>
          </div>
        ))}
      </div>
      <form className="form" onSubmit={(e) => { e.preventDefault(); ask(question) }}>
        <textarea rows={2} value={question} maxLength={2000} placeholder="Ask about this job's candidates…"
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); ask(question) } }} />
        <div className="row">
          <button type="submit" disabled={busy || !question.trim()}>{busy ? 'Thinking…' : 'Ask'}</button>
          {EXAMPLES.map((q) => (
            <button key={q} type="button" className="secondary small" disabled={busy} onClick={() => ask(q)}>{q}</button>
          ))}
        </div>
      </form>
      <ErrorBox error={error} />
    </section>
  )
}

export function DraftActions({ jobId, version, onChange }) {
  const [actions, setActions] = useState([])
  const [error, setError] = useState(null)

  const load = useCallback(() => {
    api.listActions(jobId).then(setActions).catch(setError)
  }, [jobId])
  useEffect(load, [load, version])

  async function act(fn) {
    setError(null)
    try {
      await fn()
      load()
      onChange?.()
    } catch (err) {
      setError(err)
    }
  }

  const drafts = actions.filter((a) => a.status === 'draft')
  const done = actions.filter((a) => a.status !== 'draft')
  if (!actions.length) return null

  return (
    <section className="card">
      <h2>Drafted outreach <span className="muted">({drafts.length} to review)</span></h2>
      <p className="muted small">Drafts are never sent automatically. Confirming marks the candidate invited or rejected; copy the text into your email client.</p>
      {drafts.map((a) => (
        <Draft key={a.id} action={a} onAct={act} />
      ))}
      {done.length > 0 && (
        <details>
          <summary className="small">History ({done.length})</summary>
          <ul className="list">
            {done.map((a) => (
              <li key={a.id} className="small">
                <Link to={`/candidates/${a.candidate_id}`}>{a.ref}</Link> {a.candidate_label} · {a.action_type.replace('_', ' ')} · <strong>{a.status}</strong>
              </li>
            ))}
          </ul>
        </details>
      )}
      <ErrorBox error={error} />
    </section>
  )
}

function Draft({ action, onAct }) {
  const [subject, setSubject] = useState(action.subject)
  const [body, setBody] = useState(action.body)
  const dirty = subject !== action.subject || body !== action.body
  return (
    <div className="draft">
      <div className="row space">
        <strong>
          <Link to={`/candidates/${action.candidate_id}`}>{action.ref}</Link> {action.candidate_label} · {action.action_type === 'interview_invite' ? 'Interview invite' : 'Rejection'}
        </strong>
      </div>
      <div className="form">
        <input value={subject} onChange={(e) => setSubject(e.target.value)} aria-label="Subject" />
        <textarea rows={8} value={body} onChange={(e) => setBody(e.target.value)} aria-label="Body" />
        <div className="row">
          {dirty && <button className="secondary" onClick={() => onAct(() => api.editAction(action.id, { subject, body }))}>Save edits</button>}
          <button disabled={dirty} title={dirty ? 'Save edits first' : ''} onClick={() => onAct(() => api.confirmAction(action.id))}>Confirm</button>
          <button className="secondary" onClick={() => navigator.clipboard?.writeText(`${subject}\n\n${body}`)}>Copy</button>
          <button className="danger" onClick={() => onAct(() => api.discardAction(action.id))}>Discard</button>
        </div>
      </div>
    </div>
  )
}

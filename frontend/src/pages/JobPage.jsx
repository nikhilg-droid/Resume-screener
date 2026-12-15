import { useCallback, useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { api } from '../api.js'
import { COLD_START, Chips, ErrorBox, ScoreBar, StatusBadge, Waiting, displayLabel } from '../components.jsx'
import { SAMPLE_RESUMES } from '../samples.js'
import AgentPanel, { DraftActions } from './AgentPanel.jsx'

export default function JobPage() {
  const { jobId } = useParams()
  const [job, setJob] = useState(null)
  const [rows, setRows] = useState(null)
  const [error, setError] = useState(null)
  const [config, setConfig] = useState(null)
  const [version, setVersion] = useState(0)

  const load = useCallback(() => {
    Promise.all([api.getJob(jobId), api.shortlist(jobId)])
      .then(([j, r]) => { setJob(j); setRows(r) })
      .catch(setError)
  }, [jobId])

  useEffect(load, [load])
  useEffect(() => { api.config().then(setConfig).catch(() => setConfig({})) }, [])
  const refresh = () => { load(); setVersion((v) => v + 1) }

  if (error && !job) return <ErrorBox error={error} />
  if (!job) return <Waiting>Loading the job… {COLD_START}</Waiting>

  return (
    <>
      <Link to="/" className="back">← All jobs</Link>
      <h1>{job.title}</h1>
      <div className="grid-2">
        <section className="card">
          <PoolStats rows={rows} />
          <SkillsEditor job={job} onSaved={load} />
          <h3>Job description</h3>
          <pre className="resume jd">{job.description}</pre>
        </section>
        <AddCandidate jobId={job.id} onAdded={load} s3={!!config?.s3_uploads} />
      </div>

      <section className="card">
        <div className="row space">
          <h2>Shortlist <span className="muted">({rows.length})</span></h2>
          {rows.length > 0 && <button className="secondary small" onClick={() => downloadCsv(job, rows)}>Download CSV</button>}
        </div>
        {rows.length === 0 ? <p className="muted">No candidates yet. Paste a resume or drop PDFs above.</p> : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr><th>#</th><th>ID</th><th>Candidate</th><th>Match</th><th>Has</th><th>Missing</th><th>Exp.</th><th>Degree</th><th>Status</th></tr>
              </thead>
              <tbody>
                {rows.map((c, i) => (
                  <tr key={c.id}>
                    <td className="rank">{i + 1}</td>
                    <td className="muted">{c.ref}</td>
                    <td>
                      <Link to={`/candidates/${c.id}`} className="cand-name">{displayLabel(c.label)}</Link>
                      {c.source === 'pdf' && <span className="badge">PDF</span>}
                      {c.has_fit_report && <span className="badge">report</span>}
                    </td>
                    <td><ScoreBar score={c.match.score} /></td>
                    <td><Chips items={c.match.matched} kind="ok" fromText={c.skills_from_text} /></td>
                    <td><Chips items={c.match.missing} kind="miss" /></td>
                    <td>{c.years_experience != null ? `${c.years_experience} y` : '—'}</td>
                    <td>{c.entity_groups.DEGREE?.join(', ') || '—'}</td>
                    <td><StatusBadge status={c.status} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
            {rows.some((c) => c.skills_from_text?.length) && (
              <p className="muted small">* Found by keyword in the resume text after the NER model missed it.</p>
            )}
          </div>
        )}
      </section>

      <AgentPanel jobId={job.id} rows={rows} onChange={refresh} config={config} />
      <DraftActions jobId={job.id} version={version} onChange={load} />
    </>
  )
}

function PoolStats({ rows }) {
  const n = rows.length
  const avg = n ? Math.round(rows.reduce((t, r) => t + r.match.score, 0) / n) : null
  const top = n ? Math.max(...rows.map((r) => r.match.score)) : null
  const counts = {}
  for (const r of rows) for (const s of r.match.missing) counts[s] = (counts[s] || 0) + 1
  const gap = Object.entries(counts).sort((a, b) => b[1] - a[1])[0]
  return (
    <div className="stats">
      <div className="stat"><div className="stat-value">{n}</div><div className="stat-label">candidates</div></div>
      <div className="stat"><div className="stat-value">{avg == null ? '—' : `${avg}%`}</div><div className="stat-label">average match</div></div>
      <div className="stat"><div className="stat-value">{top == null ? '—' : `${top}%`}</div><div className="stat-label">best match</div></div>
      <div className="stat" title={gap ? `${gap[1]} of ${n} candidates lack it` : ''}>
        <div className="stat-value text">{gap ? gap[0] : '—'}</div>
        <div className="stat-label">biggest gap{gap ? ` (${gap[1]}/${n})` : ''}</div>
      </div>
    </div>
  )
}

function downloadCsv(job, rows) {
  const cell = (v) => `"${String(v ?? '').replace(/"/g, '""')}"`
  const head = ['Rank', 'ID', 'Candidate', 'Match %', 'Has', 'Missing', 'Years', 'Degree', 'Status']
  const lines = rows.map((c, i) => [
    i + 1, c.ref, displayLabel(c.label), c.match.score, c.match.matched.join('; '), c.match.missing.join('; '),
    c.years_experience ?? '', (c.entity_groups.DEGREE || []).join('; '), c.status,
  ].map(cell).join(','))
  const blob = new Blob([[head.join(','), ...lines].join('\r\n')], { type: 'text/csv' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = `${job.title.replace(/[^\w-]+/g, '_')}_shortlist.csv`
  a.click()
  URL.revokeObjectURL(a.href)
}

function SkillsEditor({ job, onSaved }) {
  const [editing, setEditing] = useState(false)
  const [value, setValue] = useState('')
  const [error, setError] = useState(null)

  async function save() {
    try {
      const skills = value.split(',').map((s) => s.trim()).filter(Boolean)
      await api.updateJob(job.id, { required_skills: skills })
      setEditing(false)
      onSaved()
    } catch (err) {
      setError(err)
    }
  }

  return (
    <div>
      <h2>Required skills</h2>
      {editing ? (
        <div className="form">
          <input value={value} onChange={(e) => setValue(e.target.value)} />
          <div className="row">
            <button onClick={save}>Save</button>
            <button className="secondary" onClick={() => setEditing(false)}>Cancel</button>
          </div>
        </div>
      ) : (
        <p>
          <Chips items={job.required_skills} />{' '}
          <button className="link" onClick={() => { setValue(job.required_skills.join(', ')); setEditing(true) }}>edit</button>
        </p>
      )}
      <ErrorBox error={error} />
    </div>
  )
}

function AddCandidate({ jobId, onAdded, s3 }) {
  const [text, setText] = useState('')
  const [label, setLabel] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const [progress, setProgress] = useState(null)
  const [batch, setBatch] = useState(null)
  const [over, setOver] = useState(false)

  async function uploadFiles(files) {
    const pdfs = files.filter((f) => f.type === 'application/pdf' || f.name.toLowerCase().endsWith('.pdf'))
    if (!pdfs.length) { setError(new Error('Only PDF files can be screened.')); return }
    setBusy(true)
    setError(null)
    setBatch(null)
    setProgress({ text: `Starting ${pdfs.length} file${pdfs.length === 1 ? '' : 's'}…`, pct: 0 })
    try {
      const out = await api.uploadBatch(jobId, pdfs, {
        s3,
        onProgress: (msg, done, total) => setProgress({ text: msg, pct: total ? Math.round((100 * done) / total) : 0 }),
      })
      setBatch(out)
      onAdded()
    } catch (err) {
      setError(err)
    } finally {
      setBusy(false)
      setProgress(null)
    }
  }

  async function run(fn) {
    setBusy(true)
    setError(null)
    try {
      await fn()
      setText('')
      setLabel('')
      onAdded()
    } catch (err) {
      setError(err)
    } finally {
      setBusy(false)
    }
  }

  const drop = (e) => {
    e.preventDefault()
    setOver(false)
    if (!busy) uploadFiles([...e.dataTransfer.files])
  }

  return (
    <section className="card">
      <h2>Add candidates</h2>
      <label
        className={`dropzone${over ? ' over' : ''}${busy ? ' busy' : ''}`}
        onDragOver={(e) => { e.preventDefault(); setOver(true) }}
        onDragLeave={() => setOver(false)}
        onDrop={drop}
      >
        <svg className="dz-icon" width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" /><path d="m17 8-5-5-5 5" /><path d="M12 3v12" />
        </svg>
        <strong>Drop PDF resumes here</strong>
        <span className="muted small">or click to choose. Select many at once{s3 ? '; files go straight to secure storage' : ''}.</span>
        <input type="file" accept="application/pdf,.pdf" multiple disabled={busy}
          onChange={(e) => { const fs = [...e.target.files]; e.target.value = ''; if (fs.length) uploadFiles(fs) }} />
        {progress && (
          <div className="progress" aria-live="polite">
            <div className="progress-track"><div className="progress-fill" style={{ width: `${progress.pct}%` }} /></div>
            <div className="progress-text">{progress.text}</div>
          </div>
        )}
      </label>
      {batch && (
        <div className={batch.errors.length ? 'error' : 'notice'}>
          Added {batch.created} candidate{batch.created === 1 ? '' : 's'}.
          {batch.errors.length > 0 && ` ${batch.errors.length} failed: ` + batch.errors.map((e) => `${e.filename} (${e.error})`).join(', ')}
        </div>
      )}

      <h3>Or paste resume text</h3>
      <form className="form" onSubmit={(e) => { e.preventDefault(); run(() => api.addCandidate(jobId, { resume_text: text, label: label || null })) }}>
        <label>Label <span className="muted">(optional, e.g. &ldquo;Resume 12&rdquo;; no real names)</span>
          <input value={label} onChange={(e) => setLabel(e.target.value)} />
        </label>
        <label>Resume text
          <textarea rows={5} value={text} onChange={(e) => setText(e.target.value)} required />
        </label>
        <div className="row">
          <button type="submit" disabled={busy}>{busy && !progress ? 'Reading…' : 'Screen resume'}</button>
          {SAMPLE_RESUMES.map((s) => (
            <button key={s.label} type="button" className="secondary"
              onClick={() => { setText(s.text); setLabel(s.label) }}>{s.label}</button>
          ))}
        </div>
      </form>
      <ErrorBox error={error} />
    </section>
  )
}
